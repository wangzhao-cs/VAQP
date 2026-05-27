"""SQLite-backed disk cache for any ``LLMClient``.

The in-memory ``CachedLLMClient`` is enough for unit tests, but real LLM
experiments are run hundreds of times across days. We need a cache that

* survives process restarts,
* is concurrency-safe across multiple worker processes,
* keys on ``(model, predicate, document)`` so different models share neither
  responses nor cost accounting.

SQLite is ideal: it ships with Python, supports atomic writes via WAL, and
can be shared across processes via filesystem locking. There is no extra
dependency.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

from vaqp.llm.interface import LLMClient, LLMResponse


_SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_cache (
    cache_key  TEXT PRIMARY KEY,
    model      TEXT NOT NULL,
    -- Legacy (M1) column for filter-only label, kept so older caches
    -- written before multi-operator support keep working unchanged.
    label      INTEGER,
    -- M2+ universal payload: JSON-encoded label so the cache is
    -- operator-agnostic (filter / classify / score share one table).
    label_json TEXT,
    raw        TEXT,
    cost_usd   REAL,
    latency_s  REAL,
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_llm_cache_model ON llm_cache(model);
"""


def _ensure_columns(conn: sqlite3.Connection) -> None:
    """Add the ``label_json`` column if an older M1 schema is on disk."""
    cur = conn.execute("PRAGMA table_info(llm_cache);")
    cols = {row[1] for row in cur.fetchall()}
    if "label_json" not in cols:
        conn.execute("ALTER TABLE llm_cache ADD COLUMN label_json TEXT;")
    if "label" not in cols:
        # Brand-new database created with the M2+ schema only.
        conn.execute("ALTER TABLE llm_cache ADD COLUMN label INTEGER;")
    conn.commit()


def _key(model: str, op: str, predicate: str, document: str, extra: str = "") -> str:
    """Stable cache key. Uses SHA-256 to avoid collisions on long documents.

    The ``op`` argument namespaces the key on the operator
    (``"filter"`` / ``"classify"`` / ``"score"``) so the same
    ``(predicate, document)`` pair can be evaluated under different
    operators without collisions. ``extra`` is operator-specific
    metadata (e.g. a serialized class list for ``classify``).

    Backwards-compatibility: when ``op == "filter"`` and ``extra`` is
    empty, the key matches the M1 hash format (``model | predicate |
    document``), preserving every existing filter row in legacy caches.
    """
    h = hashlib.sha256()
    h.update(model.encode("utf-8"))
    h.update(b"\x00")
    is_legacy_filter = op == "filter" and extra == ""
    if not is_legacy_filter:
        h.update(op.encode("utf-8"))
        h.update(b"\x00")
    h.update(predicate.encode("utf-8"))
    h.update(b"\x00")
    h.update(document.encode("utf-8"))
    if extra:
        h.update(b"\x00")
        h.update(extra.encode("utf-8"))
    return h.hexdigest()


@dataclass
class DiskCachedLLMClient:
    """Wraps an ``LLMClient`` with a persistent SQLite cache.

    Parameters
    ----------
    inner
        Underlying client. Must expose a ``model`` attribute (the cache key
        is namespaced by model so swapping ``gpt-4o-mini`` for ``gpt-4o``
        does not collide).
    cache_path
        Filesystem path to the SQLite database. Parent directories are
        created lazily.

    Notes
    -----
    The cache stores only the ``label`` (and a copy of ``raw`` for audit).
    It does **not** retroactively assign cost on cache hits — see
    :attr:`saved_cost_usd` for the accumulated savings.

    Thread-safety
    -------------
    Each thread gets its own ``sqlite3.Connection`` via ``threading.local``;
    the database file itself is shared and safe under WAL mode. This avoids
    the ``InterfaceError`` that arises when many threads share a single
    connection across concurrent ``execute`` calls.
    """

    inner: LLMClient
    cache_path: str | Path = ".vaqp_llm_cache/cache.sqlite3"
    _local: threading.local = field(default_factory=threading.local, init=False, repr=False)
    _write_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    n_hits: int = field(default=0, init=False)
    n_misses: int = field(default=0, init=False)
    saved_cost_usd: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        path = Path(self.cache_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Initialize the schema once (in this thread). ``_ensure_columns``
        # adds ``label_json`` to legacy M1 databases without rewriting them.
        conn = self._connect()
        conn.executescript(_SCHEMA)
        _ensure_columns(conn)
        conn.commit()

    def _connect(self) -> sqlite3.Connection:
        """Return this thread's SQLite connection, creating it lazily."""
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            return conn
        conn = sqlite3.connect(str(self.cache_path), timeout=30.0)
        # WAL allows concurrent readers across processes/threads; each thread
        # holds its own connection so there is no cross-thread cursor sharing.
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        self._local.conn = conn
        return conn

    @property
    def _model(self) -> str:
        model = getattr(self.inner, "model", None)
        if not model:
            raise AttributeError(
                "DiskCachedLLMClient.inner must expose a 'model' attribute"
            )
        return str(model)

    def _lookup(self, key: str) -> Optional[LLMResponse]:
        """Read a cached response. Decodes either the legacy ``label`` integer
        column (M1 filter cache) or the new ``label_json`` payload (M2+).
        """
        conn = self._connect()
        cur = conn.execute(
            "SELECT label, label_json, raw, cost_usd, latency_s "
            "FROM llm_cache WHERE cache_key = ?",
            (key,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        label_int, label_json, raw, cost_usd, latency_s = row
        if label_json is not None:
            label = json.loads(label_json)
        elif label_int is not None:
            # Legacy filter row written by an M1 build.
            label = bool(label_int)
        else:
            return None
        return LLMResponse(
            label=label,
            raw=raw or "",
            cost_usd=float(cost_usd or 0.0),
            latency_s=float(latency_s or 0.0),
        )

    def _store(self, key: str, model: str, resp: LLMResponse) -> None:
        """Write a response. Always populates ``label_json``; for booleans
        the legacy integer column is also filled so older readers keep
        working. Non-boolean labels (strings, floats) write ``0`` to the
        legacy column to satisfy the M1 ``NOT NULL`` constraint without
        misleading older readers — those readers only ever requested
        ``filter`` results, which we identify by inspecting
        ``label_json`` first on lookup.
        """
        conn = self._connect()
        label_json = json.dumps(resp.label)
        legacy_label = (1 if resp.label else 0) if isinstance(resp.label, bool) else 0
        with self._write_lock:
            conn.execute(
                "INSERT OR REPLACE INTO llm_cache "
                "(cache_key, model, label, label_json, raw, cost_usd, latency_s, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    key,
                    model,
                    legacy_label,
                    label_json,
                    resp.raw,
                    float(resp.cost_usd),
                    float(resp.latency_s),
                    time.time(),
                ),
            )
            conn.commit()

    # --------------------- public operator surface ---------------------

    def _hit_or_miss(
        self,
        key: str,
        call_fn,
    ) -> LLMResponse:
        cached = self._lookup(key)
        if cached is not None:
            self.n_hits += 1
            self.saved_cost_usd += float(cached.cost_usd)
            return LLMResponse(
                label=cached.label,
                raw=cached.raw,
                cost_usd=0.0,
                latency_s=0.0,
            )
        resp = call_fn()
        self._store(key, self._model, resp)
        self.n_misses += 1
        return resp

    def filter(self, predicate: str, document: str) -> LLMResponse:
        key = _key(self._model, "filter", predicate, document)
        return self._hit_or_miss(
            key, lambda: self.inner.filter(predicate, document)
        )

    def classify(
        self, predicate: str, document: str, classes: Sequence[str]
    ) -> LLMResponse:
        classes_key = "|".join(classes)
        key = _key(self._model, "classify", predicate, document, classes_key)
        return self._hit_or_miss(
            key, lambda: self.inner.classify(predicate, document, classes)
        )

    def score(self, predicate: str, document: str) -> LLMResponse:
        key = _key(self._model, "score", predicate, document)
        return self._hit_or_miss(
            key, lambda: self.inner.score(predicate, document)
        )

    # ----------------------------- helpers -----------------------------

    @property
    def size(self) -> int:
        cur = self._connect().execute("SELECT COUNT(*) FROM llm_cache;")
        (n,) = cur.fetchone()
        return int(n)

    def size_for_model(self, model: str) -> int:
        cur = self._connect().execute(
            "SELECT COUNT(*) FROM llm_cache WHERE model = ?;", (model,)
        )
        (n,) = cur.fetchone()
        return int(n)

    def close(self) -> None:
        # Only the calling thread's connection is closed; others (if any
        # remain) will be reaped when their threads exit.
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            self._local.conn = None

    def __del__(self) -> None:  # pragma: no cover
        try:
            self.close()
        except Exception:
            pass
