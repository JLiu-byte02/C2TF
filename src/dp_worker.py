"""Pure-NumPy worker & standalone CLI for ProcessPoolExecutor Nussinov DP decoding.

Sets single-threaded BLAS (`OPENBLAS_NUM_THREADS=1`) BEFORE importing ``numpy`` so
multi-worker ``spawn`` processes do not allocate 24x OpenBLAS thread buffers each.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import concurrent.futures as cf  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import List, Tuple  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.decode import decode, decode_nussinov_dp  # noqa: E402


def dp_decode_worker(task: Tuple[np.ndarray, str, float, int]) -> List[Tuple[int, int]]:
    scores, seq, thr, max_dp_len = task
    if len(seq) > max_dp_len:
        return decode(scores, seq, thr)
    return decode_nussinov_dp(scores, seq, thr)


def main() -> int:
    in_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    workers = int(sys.argv[3])
    with open(in_path, "rb") as fh:
        tasks = pickle.load(fh)
    if workers > 1 and len(tasks) >= 8:
        with cf.ProcessPoolExecutor(max_workers=workers) as ex:
            preds = list(ex.map(dp_decode_worker, tasks, chunksize=8))
    else:
        preds = [dp_decode_worker(t) for t in tasks]
    with open(out_path, "wb") as fh:
        pickle.dump(preds, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
