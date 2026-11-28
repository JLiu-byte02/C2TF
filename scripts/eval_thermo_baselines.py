#!/usr/bin/env python
"""Evaluate physics-only ViennaRNA baselines (MFE, MEA, Centroid, BPP-Greedy, BPP-noLP, BPP-DP).

Reads standard canonical JSONL.gz splits and compact sparse thermo caches
(`thermo_test_summary.jsonl.gz` extracted from ViennaRNA `.npz` files),
optionally supplemented by local `.npz` validation files for threshold tuning,
and outputs exact/flexible metrics + per-RNA predictions for ICML 2027 analyses.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.decode import (  # noqa: E402
    MIN_SEP,
    decode,
    decode_multi,
    decode_nussinov_dp,
    filter_lonely_pairs,
    has_pseudoknot,
    select_threshold,
    threshold_grid,
)
from src.metrics import MetricAccumulator  # noqa: E402


def dbn_to_pairs(dbn: str) -> List[Tuple[int, int]]:
    stack: List[int] = []
    pairs: List[Tuple[int, int]] = []
    for idx, ch in enumerate(str(dbn)):
        if ch == "(":
            stack.append(idx)
        elif ch == ")" and stack:
            i = stack.pop()
            pairs.append((min(i, idx), max(i, idx)))
    return sorted(pairs)


def load_jsonl(path: Path) -> List[dict]:
    opener = gzip.open if str(path).endswith(".gz") else open
    records: List[dict] = []
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                records.append(json.loads(line))
    return records


def load_sparse_thermo(path: Path) -> Dict[str, dict]:
    store: Dict[str, dict] = {}
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                store[rec["sha256"]] = rec
    return store


def sparse_bpp_to_logits(sparse_pairs: Sequence[Sequence[float]], length: int) -> np.ndarray:
    probs = np.full((length, length), 1e-6, dtype=np.float64)
    for i, j, p in sparse_pairs:
        ii, jj, pv = int(i), int(j), float(p)
        pv = min(max(pv, 1e-6), 1.0 - 1e-6)
        probs[ii, jj] = probs[jj, ii] = pv
    np.fill_diagonal(probs, 1e-6)
    return np.log(probs) - np.log1p(-probs)


def seq_sha256(sequence: str) -> str:
    norm = sequence.strip().upper().replace("T", "U")
    return hashlib.sha256(norm.encode("ascii")).hexdigest()


def _get_logits_for_record(
    rec: dict, thermo_store: Dict[str, dict], npz_dir: Path | None
) -> Tuple[np.ndarray | None, dict | None]:
    seq = rec["sequence"].strip().upper().replace("T", "U")
    L = int(rec["length"])
    digest = seq_sha256(seq)
    trec = thermo_store.get(digest)
    if trec is not None:
        sbpp = trec.get("sparse_bpp", trec.get("bpp_sparse", []))
        return sparse_bpp_to_logits(sbpp, L), trec
    if npz_dir is not None:
        npz_path = npz_dir / f"{digest}.npz"
        if npz_path.exists():
            with np.load(npz_path, allow_pickle=False) as d:
                bpp = np.asarray(d["bpp"], dtype=np.float64)
                bpp = np.maximum(bpp, bpp.T)
                np.fill_diagonal(bpp, 1e-6)
                bpp = np.clip(bpp, 1e-6, 1.0 - 1e-6)
                logits = np.log(bpp) - np.log1p(-bpp)
                return logits, None
    return None, None


def evaluate_method(
    records: Sequence[dict],
    thermo_store: Dict[str, dict],
    method: str,
    *,
    threshold: float = 0.25,
    dp_max_len: int = 350,
    out_pred_path: Path | None = None,
) -> dict:
    acc = MetricAccumulator()
    rows_out: List[dict] = []
    for rec in records:
        seq = rec["sequence"].strip().upper().replace("T", "U")
        L = int(rec["length"])
        digest = seq_sha256(seq)
        trec = thermo_store.get(digest)
        if trec is None:
            continue
        if method in ("mfe", "mea", "centroid"):
            if f"{method}_pairs" in trec:
                pairs = [tuple(p) for p in trec[f"{method}_pairs"]]
            else:
                pairs = dbn_to_pairs(trec[f"{method}_dbn"])
        elif method == "bpp_greedy":
            sbpp = trec.get("sparse_bpp", trec.get("bpp_sparse", []))
            logits = sparse_bpp_to_logits(sbpp, L)
            pairs = decode(logits, seq, threshold, min_sep=MIN_SEP)
        elif method == "bpp_greedy_nolp":
            sbpp = trec.get("sparse_bpp", trec.get("bpp_sparse", []))
            logits = sparse_bpp_to_logits(sbpp, L)
            pairs = filter_lonely_pairs(decode(logits, seq, threshold, min_sep=MIN_SEP))
        elif method == "bpp_dp":
            sbpp = trec.get("sparse_bpp", trec.get("bpp_sparse", []))
            logits = sparse_bpp_to_logits(sbpp, L)
            if L <= dp_max_len:
                pairs = decode_nussinov_dp(logits, seq, threshold, min_sep=MIN_SEP)
            else:
                pairs = decode(logits, seq, threshold, min_sep=MIN_SEP)
        else:
            raise ValueError(f"unknown physics method {method!r}")

        row = acc.add(rec["id"], rec.get("family", "unknown"), rec["pairs"], pairs, length=L)
        row["has_pk_ref"] = has_pseudoknot(rec["pairs"])
        row["has_pk_pred"] = has_pseudoknot(pairs)
        pos_ent = trec.get("pos_entropy")
        row["bpp_entropy"] = (
            float(np.mean(pos_ent)) if isinstance(pos_ent, list) and pos_ent else trec.get("bpp_entropy")
        )
        row["mfe_energy"] = trec.get("mfe_energy")
        row["pf_energy"] = trec.get("pf_energy")
        row["predicted_pairs"] = [list(p) for p in pairs]
        row["reference_pairs"] = [list(p) for p in rec["pairs"]]
        rows_out.append(row)

    if out_pred_path is not None:
        out_pred_path.parent.mkdir(parents=True, exist_ok=True)
        with out_pred_path.open("w", encoding="utf-8") as fh:
            for row in rows_out:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = acc.summary()
    summary["method"] = method
    summary["threshold"] = threshold if method.startswith("bpp") else None
    return summary


def tune_bpp_threshold(
    val_records: Sequence[dict],
    thermo_store: Dict[str, dict],
    thresholds: Sequence[float],
    npz_dir: Path | None = None,
    max_records: int = 400,
) -> Tuple[float, float]:
    sub = val_records[:max_records]
    accumulators = {float(t): MetricAccumulator() for t in thresholds}
    matched = 0
    for rec in sub:
        seq = rec["sequence"].strip().upper().replace("T", "U")
        L = int(rec["length"])
        logits, _ = _get_logits_for_record(rec, thermo_store, npz_dir)
        if logits is None:
            continue
        matched += 1
        decoded = decode_multi(logits, seq, thresholds, min_sep=MIN_SEP)
        for t, pairs in decoded.items():
            accumulators[float(t)].add(rec["id"], rec.get("family", "unknown"), rec["pairs"], pairs, length=L)
    if matched == 0:
        return 0.25, 0.0
    metrics_by_t = {t: acc.summary() for t, acc in accumulators.items()}
    return select_threshold(metrics_by_t, metric="rna_macro_official_flexible_f1")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets-dir", required=True)
    ap.add_argument("--sparse-thermo", required=True)
    ap.add_argument("--thermo-npz-dir", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dp-max-len", type=int, default=350)
    args = ap.parse_args()

    t0 = time.time()
    datasets_dir = Path(args.datasets_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_dir = Path(args.thermo_npz_dir) if args.thermo_npz_dir else None

    print("Loading sparse thermo store...", flush=True)
    thermo_store = load_sparse_thermo(Path(args.sparse_thermo))
    print(f"Loaded {len(thermo_store)} unique thermo entries.", flush=True)

    thresholds = threshold_grid("0.05:0.55:0.05")
    results: Dict[str, dict] = {"archiveii": {}, "bprna": {}}

    # 1. bpRNA: tune BPP threshold on VL0 if covered, else 0.25 (standard physical midpoint)
    vl0_path = datasets_dir / "official_bprna_valid.jsonl.gz"
    ts0_path = datasets_dir / "official_bprna_test.jsonl.gz"
    new_path = datasets_dir / "official_bprna_bprna_new.jsonl.gz"
    bpp_thr_bprna, vl0_best = 0.25, None
    if vl0_path.exists():
        vl0_recs = load_jsonl(vl0_path)
        cov = sum(1 for r in vl0_recs[:100] if _get_logits_for_record(r, thermo_store, npz_dir)[0] is not None)
        if cov > 20:
            bpp_thr_bprna, vl0_best = tune_bpp_threshold(vl0_recs, thermo_store, thresholds, npz_dir=npz_dir)

    for split_name, spath in [("TS0", ts0_path), ("bpRNA-new", new_path)]:
        recs = load_jsonl(spath)
        results["bprna"][split_name] = {}
        for method in ("mfe", "mea", "centroid", "bpp_greedy", "bpp_greedy_nolp", "bpp_dp"):
            pred_path = out_dir / "predictions" / f"bprna_{split_name}_{method}.jsonl"
            summary = evaluate_method(
                recs,
                thermo_store,
                method,
                threshold=bpp_thr_bprna,
                dp_max_len=args.dp_max_len,
                out_pred_path=pred_path,
            )
            results["bprna"][split_name][method] = summary
            print(
                f"PHYSICS bpRNA {split_name:10s} {method:15s} "
                f"exact_f1={summary['rna_macro_exact_f1']:.4f} "
                f"flex_f1={summary['rna_macro_flexible_f1']:.4f}",
                flush=True,
            )

    # 2. ArchiveII 9 folds
    arch_root = datasets_dir / "archiveii"
    families = sorted(p.name for p in arch_root.iterdir() if p.is_dir())
    for fam in families:
        val_recs = load_jsonl(arch_root / fam / "valid.jsonl.gz")
        cov = sum(1 for r in val_recs[:50] if _get_logits_for_record(r, thermo_store, npz_dir)[0] is not None)
        if cov > 10:
            bpp_thr_fam, _ = tune_bpp_threshold(val_recs, thermo_store, thresholds, npz_dir=npz_dir)
        else:
            bpp_thr_fam = bpp_thr_bprna
        test_recs = load_jsonl(arch_root / fam / "test.jsonl.gz")
        results["archiveii"][fam] = {}
        for method in ("mfe", "mea", "centroid", "bpp_greedy", "bpp_greedy_nolp", "bpp_dp"):
            pred_path = out_dir / "predictions" / f"archiveii_{fam}_{method}.jsonl"
            summary = evaluate_method(
                test_recs,
                thermo_store,
                method,
                threshold=bpp_thr_fam,
                dp_max_len=args.dp_max_len,
                out_pred_path=pred_path,
            )
            results["archiveii"][fam][method] = summary
        print(
            f"PHYSICS ArchiveII {fam:11s} "
            f"MFE={results['archiveii'][fam]['mfe']['rna_macro_exact_f1']:.4f} "
            f"MEA={results['archiveii'][fam]['mea']['rna_macro_exact_f1']:.4f} "
            f"BPP-G={results['archiveii'][fam]['bpp_greedy']['rna_macro_exact_f1']:.4f} "
            f"BPP-noLP={results['archiveii'][fam]['bpp_greedy_nolp']['rna_macro_exact_f1']:.4f} "
            f"BPP-DP={results['archiveii'][fam]['bpp_dp']['rna_macro_exact_f1']:.4f}",
            flush=True,
        )

    results["archiveii_macro"] = {}
    for method in ("mfe", "mea", "centroid", "bpp_greedy", "bpp_greedy_nolp", "bpp_dp"):
        vals = [results["archiveii"][fam][method]["rna_macro_exact_f1"] for fam in families]
        fvals = [results["archiveii"][fam][method]["rna_macro_flexible_f1"] for fam in families]
        results["archiveii_macro"][method] = {
            "family_macro_exact_f1": float(np.mean(vals)),
            "family_macro_flexible_f1": float(np.mean(fvals)),
        }

    results["bpp_threshold_bprna"] = bpp_thr_bprna
    results["vl0_best_off_flex"] = vl0_best
    results["elapsed_seconds"] = round(time.time() - t0, 2)
    (out_dir / "physics_baselines_summary.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    print(f"DONE physics baselines in {results['elapsed_seconds']}s -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
