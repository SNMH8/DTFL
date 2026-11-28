"""Parallel execution of federated runs (one process per CPU core).

Each worker loads the preprocessed dataset (from the cache) and the detector once, then runs
jobs. PyTorch is limited to one thread per worker so that workers do not compete for cores.
Results are returned to the main process, which writes them to disk.
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed

from .data import load_dataset
from .detector import Detector

_DS = None
_DET = None
_DET_BASE = None
_DET_ADV = None
_CFG = None


def _init_worker(cfg: dict, det_path: str | None):
    global _DS, _DET, _DET_BASE, _DET_ADV, _CFG
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    _CFG = cfg
    _DS = load_dataset(cfg)
    _DET = Detector.load(det_path) if det_path else None
    from .utils import resolve
    bp = cfg["detector"].get("base_path")
    _DET_BASE = Detector.load(resolve(bp)) if det_path and bp and resolve(bp).exists() else None
    ap = cfg["detector"].get("adv_path")
    _DET_ADV = Detector.load(resolve(ap)) if det_path and ap and resolve(ap).exists() else None


def _run_job(job: dict) -> dict:
    from .simulation import run_federated
    res = run_federated(_CFG, _DS, job["method"], job["attack"], job["ratio"], job["seed"],
                        job["distribution"], detector=(_DET_BASE if job["method"] == "fl_dt6" else
                                  _DET_ADV if job["method"] in ("fl_dt_adv", "full_adv") else _DET),
                        ledger_path=job.get("ledger_path"))
    res["job"] = job
    return res


def run_jobs(cfg: dict, jobs: list[dict], det_path: str | None, workers: int, on_result):
    """Runs jobs and calls on_result(result) in the main process as each one finishes."""
    load_dataset(cfg)                       # build the cache once before starting workers
    if workers <= 1:
        _init_worker(cfg, det_path)
        for job in jobs:
            on_result(_run_job(job))
        return
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                             initargs=(cfg, det_path)) as ex:
        futures = [ex.submit(_run_job, j) for j in jobs]
        for fut in as_completed(futures):
            on_result(fut.result())
