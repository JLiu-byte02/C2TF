#!/usr/bin/env python
"""CPU helper (0 GPUs) for Milestone 1:
1) Evaluate ViennaRNA (6 variants) and MXfold2 on PDB_test (canonical & all_3d_pairs).
2) Provision isolated .ext_venv on top of rff env and install sincfold==0.16.2 + rna-fm==0.2.2.
3) Probe sincfold and rna-fm APIs / secondary-structure heads / checkpoint download.
"""
from __future__ import annotations

import concurrent.futures as cf
import gzip
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

WORK_ROOT = Path(__file__).resolve().parents[2]
if str(WORK_ROOT) not in sys.path:
    sys.path.insert(0, str(WORK_ROOT))

from src import data as rna_data  # noqa: E402
from src.decode import (  # noqa: E402
    decode,
    decode_nolp,
    decode_nussinov_dp,
    has_pseudoknot,
    split_crossing_pairs,
)
from src.metrics import MetricAccumulator, binary_calibration_metrics  # noqa: E402

DATASETS_DIR = WORK_ROOT / "data" / "datasets"
THERMO_DIR = WORK_ROOT / "data" / "thermo" / "unified"
OUT_DIR = WORK_ROOT / "baseline_cache" / "pdb_eval"

MX_PYTHON = os.environ.get("MX_PYTHON", str(Path.home() / ".conda" / "envs" / "mxfold2" / "bin" / "python"))
MX_ROOT = os.environ.get("MX_ROOT", str(Path.home() / "projects" / "vendor" / "MXfold2"))
MX_PARAM = os.environ.get("MX_PARAM", str(Path(MX_ROOT) / "mxfold2" / "models" / "TrainSetAB.pth"))
MX_CONF = os.environ.get("MX_CONF", str(Path(MX_ROOT) / "mxfold2" / "models" / "TrainSetAB.conf"))


def seq_sha256(seq: str) -> str:
    return hashlib.sha256(seq.strip().upper().replace("T", "U").encode("ascii")).hexdigest()


def load_jsonl(path: Path) -> List[dict]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def dbn_to_pairs(dbn: str) -> List[Tuple[int, int]]:
    stacks: Dict[str, List[int]] = {"(": [], "[": [], "{": [], "<": []}
    close_map = {")": "(", "]": "[", "}": "{", ">": "<"}
    pairs: List[Tuple[int, int]] = []
    for i, ch in enumerate(dbn.strip()):
        if ch in stacks:
            stacks[ch].append(i)
        elif ch in close_map:
            op = close_map[ch]
            if stacks[op]:
                pairs.append((stacks[op].pop(), i))
    return sorted((min(a, b), max(a, b)) for a, b in pairs)


def write_pred_jsonl_and_summary(
    records: Sequence[dict],
    preds_by_id: Dict[str, List[Tuple[int, int]]],
    out_jsonl: Path,
    split_name: str,
) -> dict:
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    acc = MetricAccumulator()
    non_nested = 0
    cross_tp, cross_ref = 0, 0
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for r in records:
            rid = str(r["id"])
            fam = str(r.get("family", "unknown"))
            L = int(r["length"])
            ref = [(min(int(a), int(b)), max(int(a), int(b))) for a, b in r["pairs"]]
            pred = preds_by_id.get(rid, [])
            row_m = acc.add(rid, fam, ref, pred, length=L)
            if has_pseudoknot(pred):
                non_nested += 1
            _, c_ref = split_crossing_pairs(ref)
            if c_ref:
                cross_ref += len(set(c_ref))
                cross_tp += len(set(c_ref) & set(pred))
            fh.write(
                json.dumps(
                    {
                        **row_m,
                        "split": split_name,
                        "predicted_pairs": [list(p) for p in pred],
                        "reference_pairs": [list(p) for p in ref],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    s = acc.summary()
    s["pred_non_nested_rate"] = non_nested / max(len(records), 1)
    s["crossing_pair_recall"] = (cross_tp / cross_ref) if cross_ref else None
    s["crossing_pairs_total"] = cross_ref
    return s


def _vienna_one_record(rec: dict) -> dict:
    rid = str(rec["id"])
    seq = rec["sequence"]
    L = int(rec["length"])
    ref = [(min(int(a), int(b)), max(int(a), int(b))) for a, b in rec["pairs"]]
    npz_p = THERMO_DIR / f"{seq_sha256(seq)}.npz"
    d = np.load(npz_p, allow_pickle=True)
    raw_bpp = np.asarray(d["bpp"], dtype=np.float32)[:L, :L]
    bpp = np.maximum(raw_bpp, raw_bpp.T)
    np.fill_diagonal(bpp, 0.0)
    p_clip = np.clip(bpp.astype(np.float64), 1e-6, 1.0 - 1e-6)
    logits = np.log(p_clip) - np.log1p(-p_clip)

    out_preds = {}
    for dbn_key, m_name in [("mfe_dbn", "mfe"), ("mea_dbn", "mea"), ("centroid_dbn", "centroid")]:
        if dbn_key in d:
            dbn = str(d[dbn_key].item() if hasattr(d[dbn_key], "item") else d[dbn_key])
            out_preds[m_name] = dbn_to_pairs(dbn)
        else:
            out_preds[m_name] = []
    out_preds["bpp_greedy"] = decode(logits, seq, 0.20)
    out_preds["bpp_nolp"] = decode_nolp(logits, seq, 0.20)
    out_preds["bpp_dp"] = decode_nussinov_dp(logits, seq, 0.20)

    triu = np.triu(np.ones((L, L), dtype=bool), k=1)
    cand = triu & rna_data.candidate_mask(seq, min_sep=4)
    tgt = rna_data.pair_matrix(L, ref, dtype=np.float32)
    return {
        "id": rid,
        "preds": out_preds,
        "cand_bpp": bpp[cand].astype(np.float32) if cand.any() else np.zeros(0, dtype=np.float32),
        "cand_tgt": tgt[cand].astype(np.float32) if cand.any() else np.zeros(0, dtype=np.float32),
    }


def export_vienna(split_name: str, records: List[dict]) -> dict:
    with cf.ProcessPoolExecutor(max_workers=24) as ex:
        items = list(ex.map(_vienna_one_record, records, chunksize=8))
    variants = ("mfe", "mea", "centroid", "bpp_greedy", "bpp_nolp", "bpp_dp")
    summaries = {}
    for v in variants:
        p_map = {it["id"]: it["preds"][v] for it in items}
        summaries[v] = write_pred_jsonl_and_summary(
            records,
            p_map,
            OUT_DIR / "vienna" / f"predictions_{split_name}_{v}.jsonl",
            split_name,
        )
    probs = np.concatenate([it["cand_bpp"] for it in items if it["cand_bpp"].size > 0])
    targs = np.concatenate([it["cand_tgt"] for it in items if it["cand_tgt"].size > 0])
    cal = binary_calibration_metrics(probs, targs, n_bins=15)
    print(
        f"[Vienna] {split_name} n={len(records)} MFE={summaries['mfe']['rna_macro_exact_f1']:.4f} "
        f"Cent={summaries['centroid']['rna_macro_exact_f1']:.4f} BPP_Greedy={summaries['bpp_greedy']['rna_macro_exact_f1']:.4f}",
        flush=True,
    )
    return {"n_rna": len(records), "variants": summaries, "bpp_calibration": cal}


def _mx_chunk_worker(chunk: List[Tuple[str, str]]) -> List[Tuple[str, List[Tuple[int, int]]]]:
    with tempfile.TemporaryDirectory(prefix="mx_pdb_") as tmp:
        fasta = Path(tmp) / "chunk.fa"
        with open(fasta, "w", encoding="ascii", newline="\n") as fh:
            for rid, seq in chunk:
                clean = "".join(c if c in "ACGUTacgut" else "N" for c in seq.strip().upper().replace("T", "U"))
                fh.write(f">{rid}\n{clean}\n")
        cmd = [MX_PYTHON, "-m", "mxfold2", "predict", str(fasta), "--param", MX_PARAM, f"@{MX_CONF}", "--model", "MixC", "--gpu", "-1"]
        env = dict(os.environ)
        env["PYTHONPATH"] = MX_ROOT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["OMP_NUM_THREADS"] = "1"
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=420, env=env, check=True)
        lines = [ln.rstrip("\n") for ln in proc.stdout.splitlines() if ln.strip()]
        out = []
        for idx, (rid, _) in enumerate(chunk):
            dbn = lines[3 * idx + 2].split()[0]
            out.append((rid, dbn_to_pairs(dbn)))
        return out


def export_mxfold2(canon_records: List[dict], all_records: List[dict]) -> dict:
    items = [(str(r["id"]), r["sequence"]) for r in canon_records]
    chunks = [items[i : i + 10] for i in range(0, len(items), 10)]
    preds_map: Dict[str, List[Tuple[int, int]]] = {}
    with cf.ProcessPoolExecutor(max_workers=16) as ex:
        for chunk_res in ex.map(_mx_chunk_worker, chunks):
            for rid, prs in chunk_res:
                preds_map[rid] = prs
    s_canon = write_pred_jsonl_and_summary(
        canon_records, preds_map, OUT_DIR / "mxfold2" / "predictions_mxfold2_pdb_canonical.jsonl", "PDB_test"
    )
    s_all = write_pred_jsonl_and_summary(
        all_records, preds_map, OUT_DIR / "mxfold2" / "predictions_mxfold2_pdb_all_pairs.jsonl", "PDB_test_all_pairs"
    )
    print(
        f"[MXfold2] PDB_canonical ExactF1={s_canon['rna_macro_exact_f1']:.4f} FlexF1={s_canon['rna_macro_flexible_f1']:.4f} | "
        f"PDB_all3D ExactF1={s_all['rna_macro_exact_f1']:.4f}",
        flush=True,
    )
    return {"canonical": s_canon, "all_3d_pairs": s_all}


def provision_and_probe_ext_baselines() -> dict:
    venv_dir = WORK_ROOT / ".ext_venv"
    rff_py = os.environ.get("RFF_PYTHON", str(Path.home() / ".conda" / "envs" / "rff" / "bin" / "python"))
    if not (venv_dir / "bin" / "python").exists():
        subprocess.run([rff_py, "-m", "venv", "--system-site-packages", str(venv_dir)], check=True)
    vpy = str(venv_dir / "bin" / "python")
    probe_code = """
import inspect, json
info = {}
try:
    import sincfold
    info['sincfold_version'] = getattr(sincfold, '__version__', 'unknown')
    info['sincfold_dir'] = [a for a in dir(sincfold) if not a.startswith('_')]
    info['sincfold_file'] = sincfold.__file__
except Exception as e:
    info['sincfold_err'] = repr(e)
try:
    import fm
    info['fm_dir'] = [a for a in dir(fm) if not a.startswith('_')]
    info['fm_pretrained'] = [a for a in dir(fm.pretrained) if 'rna' in a.lower() or 'ss' in a.lower() or 'fold' in a.lower() or 'sec' in a.lower()]
except Exception as e:
    info['fm_err'] = repr(e)
print(json.dumps(info, indent=2))
"""
    res = subprocess.run([vpy, "-c", probe_code], capture_output=True, text=True, check=True)
    print("[EXT_PROBE]", res.stdout, flush=True)
    return json.loads(res.stdout)


def main() -> int:
    t0 = time.time()
    canon_records = load_jsonl(DATASETS_DIR / "pdb_test.jsonl.gz")
    all_records = load_jsonl(DATASETS_DIR / "pdb_test_all_pairs.jsonl.gz")

    v_canon = export_vienna("pdb_canonical", canon_records)
    v_all = export_vienna("pdb_all_pairs", all_records)
    mx = export_mxfold2(canon_records, all_records)
    summary = {
        "n_rna": len(canon_records),
        "vienna": {"canonical": v_canon, "all_3d_pairs": v_all},
        "mxfold2": mx,
        "elapsed_s": round(time.time() - t0, 2),
    }
    save_json(OUT_DIR / "pdb_vienna_mxfold2_summary.json", summary)
    ext = provision_and_probe_ext_baselines()
    summary["ext_probe"] = ext
    save_json(OUT_DIR / "pdb_vienna_mxfold2_summary.json", summary)
    print(f"DONE prep_pdb_and_ext_baselines in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
