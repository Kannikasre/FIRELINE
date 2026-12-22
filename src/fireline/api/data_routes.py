"""Data page API: library, upload, mapping, profiling, cleaning jobs, integration, checkpoint view."""
from __future__ import annotations

import asyncio
import os
import threading
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, WebSocket
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from fireline.core.config import ROOT
from fireline.data import ingest, service
from fireline.data.ingest import IngestError
from fireline.data.jobs import JobManager
from fireline.data.profile import profile_table
from fireline.data.store import Store

router = APIRouter(prefix="/api/data", tags=["data"])
_state: dict[str, Any] = {}
_init_lock = threading.Lock()


def state() -> tuple[Store, JobManager]:
    with _init_lock:
        if "store" not in _state:
            root = Path(os.environ["FIRELINE_STORE"]) if "FIRELINE_STORE" in os.environ else ROOT / "data" / "store"
            _state["store"] = Store(root)
            _state["jobs"] = JobManager(_state["store"])
            service.register_builtin(_state["store"])
    return _state["store"], _state["jobs"]


def reset_state() -> None:
    _state.clear()


def _err(e: Exception) -> HTTPException:
    if isinstance(e, KeyError):
        return HTTPException(404, f"Not found: {e.args[0] if e.args else ''}")
    return HTTPException(422, str(e))


class StepIn(BaseModel):
    name: str
    enabled: bool = True
    params: dict[str, Any] = {}


class CleanIn(BaseModel):
    steps: list[StepIn] | None = None
    checkpoint: dict[str, Any] | None = None


class MappingIn(BaseModel):
    role: str
    columns: dict[str, str] = {}
    units: dict[str, str] = {}
    unit_columns: dict[str, str] = {}


class PatchIn(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=120)
    tags: list[str] | None = None
    role: str | None = None


class TemplateIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    mapping: MappingIn


class EnvIn(BaseModel):
    terrain_run: str
    weather_run: str | None = None
    scenario_id: str | None = None
    step: int | None = Field(None, ge=0, le=500)
    window: int = Field(6, ge=1, le=72)


@router.get("/steps")
def steps() -> dict:
    return {k: v[1] for k, v in service.STEPS.items()}


@router.get("/datasets")
def list_datasets(q: str | None = None, tag: str | None = None) -> list[dict]:
    store, _ = state()
    out = store.list()
    if q:
        out = [d for d in out if q.lower() in d["name"].lower()]
    if tag:
        out = [d for d in out if tag in d["tags"]]
    return out


@router.put("/upload", status_code=201)
async def upload(request: Request, filename: str, delimiter: str | None = None) -> dict:
    """Raw-body upload (the browser sends the File directly, which gives real upload progress)."""
    store, _ = state()
    declared = request.headers.get("content-length")
    if declared and int(declared) > ingest.MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"File is {int(declared) / 1e6:.0f} MB; the limit is {ingest.MAX_UPLOAD_BYTES // 2**20} MB.")
    buf = bytearray()
    async for chunk in request.stream():
        buf += chunk
        if len(buf) > ingest.MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"File exceeds the {ingest.MAX_UPLOAD_BYTES // 2**20} MB limit.")
    try:
        created = await asyncio.to_thread(service.ingest_upload, store, filename, bytes(buf), delimiter)
    except IngestError as e:
        raise HTTPException(422, str(e)) from e
    except Exception as e:
        raise HTTPException(422, f"Could not read this file: {type(e).__name__}: {e}") from e
    return {"created": created}


@router.get("/datasets/{ds_id}")
def detail(ds_id: str) -> dict:
    store, _ = state()
    try:
        return service.dataset_detail(store, ds_id)
    except Exception as e:
        raise _err(e) from e


@router.patch("/datasets/{ds_id}")
def patch(ds_id: str, body: PatchIn) -> dict:
    store, _ = state()
    if not store.get(ds_id):
        raise HTTPException(404, "Dataset not found")
    kw = {k: v for k, v in body.model_dump().items() if v is not None}
    if "role" in kw and kw["role"] not in service.ROLES:
        raise HTTPException(422, f"Unknown role {kw['role']!r}")
    store.update(ds_id, **kw)
    return store.get(ds_id)  # type: ignore[return-value]


@router.delete("/datasets/{ds_id}")
def delete(ds_id: str) -> dict:
    store, _ = state()
    ds = store.get(ds_id)
    if not ds:
        raise HTTPException(404, "Dataset not found")
    if ds["kind"] == "builtin":
        raise HTTPException(409, "Built-in datasets cannot be deleted. Duplicate one to get an editable copy.")
    store.delete(ds_id)
    return {"deleted": ds_id}


@router.post("/datasets/{ds_id}/duplicate", status_code=201)
def duplicate(ds_id: str) -> dict:
    store, _ = state()
    ds = store.get(ds_id)
    if not ds:
        raise HTTPException(404, "Dataset not found")
    new = store.add_dataset(f"{ds['name']} (copy)", "uploaded", store.table(ds_id), ds["fmt"], ds["size_bytes"], role=ds["role"],
                            parent_id=ds_id, tags=[t for t in ds["tags"] if t != "REAL-SYNTHETIC-BENCHMARK"] + ["UPLOADED"])
    mp = store.get_mapping(ds_id)
    if mp:
        store.set_mapping(new, mp)
    store.update(new, quality=ds["quality"], status="profiled")
    return store.get(new)  # type: ignore[return-value]


@router.put("/datasets/{ds_id}/mapping")
def put_mapping(ds_id: str, body: MappingIn) -> dict:
    store, _ = state()
    try:
        df = store.table(ds_id)
        m = service.validate_mapping(df, body.model_dump())
    except Exception as e:
        raise _err(e) from e
    store.set_mapping(ds_id, service._mapping_dict(m))
    prof = profile_table(df, m.columns)
    store.update(ds_id, role=m.role, quality=prof["quality_score"], status="profiled")
    return {"mapping": service._mapping_dict(m), "profile": prof}


@router.get("/templates")
def templates() -> list[dict]:
    return state()[0].templates()


@router.post("/templates", status_code=201)
def save_template(body: TemplateIn) -> dict:
    state()[0].save_template(body.name, body.mapping.model_dump())
    return {"saved": body.name}


@router.post("/datasets/{ds_id}/clean", status_code=202)
def clean(ds_id: str, body: CleanIn) -> dict:
    store, jobs = state()
    try:
        rid = service.start_clean(store, jobs, ds_id, [s.model_dump() for s in body.steps] if body.steps else None, body.checkpoint)
    except Exception as e:
        raise _err(e) from e
    return {"run_id": rid}


@router.get("/runs/{rid}")
def get_run(rid: str) -> dict:
    r = state()[0].get_run(rid)
    if not r:
        raise HTTPException(404, "Run not found")
    return r


@router.get("/runs/{rid}/table")
def run_table(rid: str, rows: int = 50) -> dict:
    store, _ = state()
    r = store.get_run(rid)
    if not r or r["status"] != "done":
        raise HTTPException(409, "Run is not finished")
    df = service.run_table(store, rid).head(min(max(rows, 1), 500))
    return {"columns": list(df.columns), "rows": df.where(df.notna(), None).values.tolist()}


@router.get("/runs/{rid}/download")
def download(rid: str) -> FileResponse:
    store, _ = state()
    p = store.run_dir(rid) / "cleaned.csv.gz"
    if not p.exists():
        raise HTTPException(404, "No cleaned table for this run")
    return FileResponse(p, filename=f"cleaned_{rid}.csv.gz")


@router.get("/runs/{rid}/layers")
def layers(rid: str) -> dict:
    store, _ = state()
    if not store.get_run(rid):
        raise HTTPException(404, "Run not found")
    try:
        return service.run_layers(store, rid)
    except FileNotFoundError as e:
        raise HTTPException(409, "Run has no layers yet") from e


@router.post("/environment")
def environment(body: EnvIn) -> dict:
    store, _ = state()
    try:
        return service.build_environment(store, body.terrain_run, body.weather_run, body.scenario_id, body.step, body.window)
    except Exception as e:
        raise _err(e) from e


@router.get("/datasets/{ds_id}/packets")
def packets(ds_id: str, scenario_id: str, cutoff: int) -> dict:
    store, _ = state()
    try:
        return service.packets_view(store, ds_id, scenario_id, cutoff)
    except Exception as e:
        raise _err(e) from e


@router.websocket("/ws/runs/{rid}")
async def ws_run(ws: WebSocket, rid: str) -> None:
    """Pushes {status, progress, stage} whenever it changes, until the run ends."""
    await ws.accept()
    store, _ = state()
    last = None
    while True:
        r = await asyncio.to_thread(store.get_run, rid)
        if not r:
            await ws.send_json({"status": "missing"})
            break
        cur = {"status": r["status"], "progress": r["progress"], "stage": r["stage"], "error": r["error"]}
        if cur != last:
            await ws.send_json(cur)
            last = cur
        if r["status"] in ("done", "failed"):
            break
        await asyncio.sleep(0.15)
    await ws.close()
