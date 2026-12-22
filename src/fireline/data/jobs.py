"""Tiny in-process job queue. Long work runs on worker threads; progress is stored in the Store and polled or streamed."""
from __future__ import annotations

import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from .store import Store


class JobManager:
    def __init__(self, store: Store, workers: int = 2) -> None:
        self.store = store
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="job")

    def submit(self, run_id: str, fn: Callable[[Callable[[float, str], None]], dict]) -> None:
        def progress(frac: float, stage: str) -> None:
            self.store.update_run(run_id, progress=round(frac, 3), stage=stage)

        def work() -> None:
            import time
            try:
                self.store.update_run(run_id, status="running")
                report = fn(progress)
                self.store.update_run(run_id, status="done", progress=1.0, stage="done", report=report, finished=time.time())
            except Exception as e:  # noqa: BLE001  (a bad upload must never crash the server; the user sees a message)
                self.store.update_run(run_id, status="failed", stage="failed", error=f"{type(e).__name__}: {e}", finished=time.time())
                traceback.print_exc()

        self.pool.submit(work)
