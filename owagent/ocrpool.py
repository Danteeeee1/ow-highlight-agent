"""OCR worker pool: parallel RapidOCR with capped ORT threads.

Measured on 32 logical cores (i7, Win11): a single RapidOCR call with
intra_op_num_threads=-1 (all cores) takes ~1.18s/frame, and naive
multi-process pools are SLOWER (0.73x) - the workers fight over cores
that a single call already saturates poorly. ORT's threading scales
badly: capping intra_op to 4 keeps ~96% of full-core per-frame speed,
so 4 workers x 4 threads each = 2.9x throughput (112 frames: 163s -> 57s).

Same engine, same params, same frames - results are identical to the
serial path (verified bit-for-bit on real footage). The pool degrades
to plain serial execution when workers=1 (or the frame batch is tiny,
where spawn + per-worker engine init would cost more than it saves).
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from .util import log

DEFAULT_WORKERS = 4      # 实测 4w x intra4 = 2.9x
DEFAULT_THREADS = 4      # ORT 线程/worker（workers<=4 时；5+ 时降为 2，见 _threads_for）
MIN_BATCH = 12           # 小于此帧数直接串行（spawn + 引擎初始化不划算）
INIT_COST_SEC = 12.0     # 4 worker 冷启动估算（引擎初始化 ~3s/worker）

_ENGINE = None           # per-process engine (set by _worker_init)


def _threads_for(workers: int) -> int:
    """ORT threads per worker, tuned by a measured matrix (32 cores):

    4w x intra4 = 41.8s / 8w x intra4 = 44.3s (worse - core contention)
    8w x intra2 = 41.7s / 12w x intra2 = 38.3s / 16w x intra2 = 38.2s (best)
    So: few workers get the full 4 threads; 5+ workers drop to 2 each.
    """
    return DEFAULT_THREADS if workers <= DEFAULT_WORKERS else 2


def _worker_init(params: dict) -> None:
    global _ENGINE
    from rapidocr import RapidOCR
    import logging
    _ENGINE = RapidOCR(params=params)
    # RapidOCR 初始化会重置 logger：必须在引擎创建之后再压级别（v0.7.1 教训）
    logging.getLogger("RapidOCR").setLevel(logging.WARNING)


def _grab_ocr_worker(args):
    """Worker: grab one frame at time t, OCR it, return raw result data.

    Used by the gated ladder channels (killcard / pov anchor reads) where
    each read is (seek + OCR) and reads are mutually independent - the
    per-read state machines stay in the parent process.
    """
    idx, t, video_str, vf, out_w, out_h = args
    if _ENGINE is None:
        return idx, None
    from .skull import _grab_frame
    img = _grab_frame(video_str, t, vf, out_w, out_h)
    if img is None:
        return idx, None
    res = _ENGINE(img)
    return idx, SimpleNamespace(
        boxes=list(res.boxes) if getattr(res, "boxes", None) is not None else [],
        txts=list(res.txts) if getattr(res, "txts", None) is not None else [],
        scores=list(res.scores) if getattr(res, "scores", None) is not None else [],
    )


class GrabOcrPool:
    """Parallel (frame-grab + OCR) reads at arbitrary timestamps.

    map(times, video, vf, out_w, out_h) -> ordered list of result-like
    objects (or None where the seek failed). Same engine/params/frames as
    the serial path - the parsing state machines stay in the caller.
    """

    def __init__(self, params: dict, workers: int = DEFAULT_WORKERS):
        self.params = dict(params)
        self.workers = max(1, int(workers or 1))
        self._executor = None

    def map(self, times: list[float], video, vf: str,
            out_w: int, out_h: int) -> list:
        times = list(times)
        if not times:
            return []
        if self.workers < 2 or len(times) < MIN_BATCH:
            return self._serial(times, video, vf, out_w, out_h)
        params = {**self.params,
                  "EngineConfig.onnxruntime.intra_op_num_threads": _threads_for(self.workers)}
        from concurrent.futures import ProcessPoolExecutor
        items = [(i, float(t), str(video), vf, out_w, out_h)
                 for i, t in enumerate(times)]
        out: list = [None] * len(times)
        try:
            if self._executor is None:
                self._executor = ProcessPoolExecutor(
                    max_workers=self.workers,
                    initializer=_worker_init, initargs=(params,))
            for idx, res in self._executor.map(_grab_ocr_worker, items, chunksize=4):
                out[idx] = res
        except Exception as exc:  # noqa: BLE001
            log(f"grab+OCR 并发池失败，回退串行: {str(exc)[:120]}", "warn")
            self.close()
            return self._serial(times, video, vf, out_w, out_h)
        return out

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown()
            self._executor = None

    def _serial(self, times, video, vf, out_w, out_h):
        _worker_init(self.params)
        items = [(i, float(t), str(video), vf, out_w, out_h)
                 for i, t in enumerate(times)]
        return [res for _i, res in map(_grab_ocr_worker, items)]


def _worker_ocr(item: tuple[int, object]):
    idx, img = item
    res = _ENGINE(img)
    # 返回纯数据（SimpleNamespace 鸭子类型：_parse_rows/_frame_names 只读
    # .boxes/.txts/.scores 三个字段）；pickle 安全
    return idx, SimpleNamespace(
        boxes=list(res.boxes) if getattr(res, "boxes", None) is not None else [],
        txts=list(res.txts) if getattr(res, "txts", None) is not None else [],
        scores=list(res.scores) if getattr(res, "scores", None) is not None else [],
    )


class OcrPool:
    """Map a list of frames through RapidOCR, serially or in parallel.

    Usage:
        pool = OcrPool({"Global.max_side_len": 320, ...})   # params as RapidOCR's
        results = pool.map(frames)     # ordered list of result-like objects
        pool.close()                   # release workers when done

    The executor (and its per-worker engines) is created lazily on the
    first big batch and REUSED across map() calls - re-creating it per
    call costs ~12s of spawn + engine init on every batch.
    """

    def __init__(self, params: dict, workers: int = DEFAULT_WORKERS):
        self.params = dict(params)
        self.workers = max(1, int(workers or 1))
        self._executor = None

    def map(self, frames: list):
        """OCR every frame; returns results in input order (None-safe)."""
        frames = list(frames)
        if not frames:
            return []
        if self.workers < 2 or len(frames) < MIN_BATCH:
            return self._serial(frames)
        # 限 ORT 线程：多进程并发下避免核争抢（见模块 docstring 实测数据）
        params = {**self.params,
                  "EngineConfig.onnxruntime.intra_op_num_threads": _threads_for(self.workers)}
        from concurrent.futures import ProcessPoolExecutor
        out: list = [None] * len(frames)
        try:
            if self._executor is None:
                self._executor = ProcessPoolExecutor(
                    max_workers=self.workers,
                    initializer=_worker_init, initargs=(params,))
            for idx, res in self._executor.map(_worker_ocr,
                                                list(enumerate(frames)), chunksize=4):
                out[idx] = res
        except Exception as exc:  # noqa: BLE001 - spawn/引擎失败回退串行
            log(f"OCR 并发池失败，回退串行: {str(exc)[:120]}", "warn")
            self.close()
            return self._serial(frames)
        return out

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown()
            self._executor = None

    def _serial(self, frames: list):
        _worker_init(self.params)
        return [res for _idx, res in map(_worker_ocr, enumerate(frames))]
