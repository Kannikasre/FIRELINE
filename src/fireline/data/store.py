"""SQLite metadata + on-disk files for datasets, mappings, templates and cleaning runs. Raw data is never modified."""
from __future__ import annotations

import json
import shutil
import sqlite3
import threading
import time
import uuid
from pathlib import Path

import pandas as pd

from fireline.core.config import ROOT

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets(id TEXT PRIMARY KEY, name TEXT, kind TEXT, role TEXT, fmt TEXT, rows INT, cols INT,
  size_bytes INT, quality REAL, status TEXT, tags TEXT, created REAL, parent_id TEXT, meta TEXT);
CREATE TABLE IF NOT EXISTS mappings(dataset_id TEXT PRIMARY KEY, body TEXT);
CREATE TABLE IF NOT EXISTS templates(name TEXT PRIMARY KEY, body TEXT);
CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, dataset_id TEXT, config TEXT, status TEXT, progress REAL, stage TEXT,
  report TEXT, error TEXT, created REAL, finished REAL);
CREATE TABLE IF NOT EXISTS environments(id TEXT PRIMARY KEY, name TEXT, body TEXT, created REAL);
"""


class Store:
    def __init__(self, root: Path | None = None) -> None:
        self.root = root or ROOT / "data" / "store"
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "fireline.sqlite"
        self._lock = threading.RLock()
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.db_path, timeout=30)
        c.row_factory = sqlite3.Row
        return c

    def q(self, sql: str, args: tuple = (), one: bool = False):
        with self._lock, self._conn() as c:
            cur = c.execute(sql, args)
            rows = [dict(r) for r in cur.fetchall()] if cur.description else []
            c.commit()
        return (rows[0] if rows else None) if one else rows

    # ---- datasets
    def dataset_dir(self, ds_id: str) -> Path:
        return self.root / "datasets" / ds_id

    def add_dataset(self, name: str, kind: str, df: pd.DataFrame, fmt: str, size: int, *, role: str | None = None,
                    original: tuple[str, bytes] | None = None, parent_id: str | None = None, tags: list[str] | None = None,
                    meta: dict | None = None, ds_id: str | None = None) -> str:
        ds_id = ds_id or uuid.uuid4().hex[:12]
        d = self.dataset_dir(ds_id)
        d.mkdir(parents=True, exist_ok=True)
        df.to_csv(d / "table.csv.gz", index=False)
        if original:
            (d / "original").mkdir(exist_ok=True)
            (d / "original" / original[0]).write_bytes(original[1])
        self.q("INSERT INTO datasets VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
               (ds_id, name, kind, role, fmt, len(df), len(df.columns), size, None, "new", json.dumps(tags or []),
                time.time(), parent_id, json.dumps(meta or {})))
        return ds_id

    def table(self, ds_id: str) -> pd.DataFrame:
        p = self.dataset_dir(ds_id) / "table.csv.gz"
        if not p.exists():
            raise KeyError(ds_id)
        return pd.read_csv(p, low_memory=False)

    def get(self, ds_id: str) -> dict | None:
        r = self.q("SELECT * FROM datasets WHERE id=?", (ds_id,), one=True)
        if r:
            r["tags"], r["meta"] = json.loads(r["tags"] or "[]"), json.loads(r["meta"] or "{}")
        return r

    def list(self) -> list[dict]:
        out = self.q("SELECT * FROM datasets ORDER BY created DESC")
        for r in out:
            r["tags"], r["meta"] = json.loads(r["tags"] or "[]"), json.loads(r["meta"] or "{}")
        return out

    def update(self, ds_id: str, **kw) -> None:
        for k in ("tags", "meta"):
            if k in kw:
                kw[k] = json.dumps(kw[k])
        cols = list(kw)
        self.q(f"UPDATE datasets SET {', '.join(c + '=?' for c in cols)} WHERE id=?", (*kw.values(), ds_id))

    def delete(self, ds_id: str) -> None:
        self.q("DELETE FROM datasets WHERE id=?", (ds_id,))
        self.q("DELETE FROM mappings WHERE dataset_id=?", (ds_id,))
        self.q("DELETE FROM runs WHERE dataset_id=?", (ds_id,))
        shutil.rmtree(self.dataset_dir(ds_id), ignore_errors=True)

    # ---- mappings / templates
    def set_mapping(self, ds_id: str, body: dict) -> None:
        self.q("INSERT OR REPLACE INTO mappings VALUES(?,?)", (ds_id, json.dumps(body)))

    def get_mapping(self, ds_id: str) -> dict | None:
        r = self.q("SELECT body FROM mappings WHERE dataset_id=?", (ds_id,), one=True)
        return json.loads(r["body"]) if r else None

    def save_template(self, name: str, body: dict) -> None:
        self.q("INSERT OR REPLACE INTO templates VALUES(?,?)", (name, json.dumps(body)))

    def templates(self) -> list[dict]:
        return [{"name": r["name"], **json.loads(r["body"])} for r in self.q("SELECT * FROM templates ORDER BY name")]

    # ---- runs
    def new_run(self, ds_id: str, config: dict) -> str:
        rid = uuid.uuid4().hex[:12]
        self.q("INSERT INTO runs VALUES(?,?,?,?,?,?,?,?,?,?)", (rid, ds_id, json.dumps(config), "queued", 0.0, "queued", None, None, time.time(), None))
        return rid

    def update_run(self, rid: str, **kw) -> None:
        """One atomic UPDATE: a poller must never see status='done' before the report and progress are written."""
        for k in ("report", "config"):
            if k in kw and not isinstance(kw[k], str):
                kw[k] = json.dumps(kw[k])
        cols = list(kw)
        self.q(f"UPDATE runs SET {', '.join(c + '=?' for c in cols)} WHERE id=?", (*kw.values(), rid))

    def get_run(self, rid: str) -> dict | None:
        r = self.q("SELECT * FROM runs WHERE id=?", (rid,), one=True)
        if r:
            r["config"] = json.loads(r["config"])
            r["report"] = json.loads(r["report"]) if r["report"] else None
        return r

    def runs_for(self, ds_id: str) -> list[dict]:
        rows = self.q("SELECT id,status,progress,stage,created,finished,error FROM runs WHERE dataset_id=? ORDER BY created DESC", (ds_id,))
        return rows

    def run_dir(self, rid: str) -> Path:
        d = self.root / "runs" / rid
        d.mkdir(parents=True, exist_ok=True)
        return d
