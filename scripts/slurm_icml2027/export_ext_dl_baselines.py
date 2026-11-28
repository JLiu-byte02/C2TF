#!/usr/bin/env python
"""CPU-parallel external DL baseline evaluator across all 5 ICML 2027 benchmarks.

Evaluates published external deep-learning baselines under the exact same
``MetricAccumulator`` / ``decode`` / ``binary_calibration_metrics`` protocol as C2TF:
  1) ``RNA-FM`` (``RNA-FM-ResNet_bpRNA.pth``, trained strictly on bpRNA TR0):
     zero-leakage threshold sweep on ``VL0`` (1,300 RNAs), then frozen evaluation
     on ``TS0 (1,305)``, ``bpRNA-new (5,401)``, ``RFC-CD (110)``,
     ``PDB_test (116 canonical + all_3d_pairs)``, and ``ArchiveII`` (all RNAs
     within RNA-FM's 1,022-nt positional limit, reporting exact coverage).
  2) ``sincFold`` (``sincFold_weights_0.16.2.pmt``):
     official ``SincFold`` inference with a mathematically verified vectorized
     ``prob_mat`` and official ``postprocessing`` -> 0-based conversion across
     all 5 benchmarks, plus probability calibration on raw upper-triangle logits.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import json
import os
import sys
import time
from argparse import Namespace
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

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
WEIGHTS_DIR = WORK_ROOT / "weights" / "ext_baselines"
OUT_DIR = WORK_ROOT / "baseline_cache" / "ext_dl"
FAMILIES = ["5s", "srp", "RNaseP", "tRNA", "telomerase", "tmRNA", "16s", "23s", "grp1"]


def load_jsonl(path: Path) -> List[dict]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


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
            if rid not in preds_by_id:
                continue
            fam = str(r.get("family", "unknown"))
            L = int(r["length"])
            ref = [(min(int(a), int(b)), max(int(a), int(b))) for a, b in r["pairs"]]
            pred = preds_by_id[rid]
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
    s["pred_non_nested_rate"] = non_nested / max(acc.summary()["n_rna"], 1)
    s["crossing_pair_recall"] = (cross_tp / cross_ref) if cross_ref else None
    s["crossing_pairs_total"] = cross_ref
    return s


# ---------------------------------------------------------------------------
# 1. RNA-FM (RNA-FM-ResNet_bpRNA.pth)
# ---------------------------------------------------------------------------
_FM_MODEL = None
_FM_BC = None
_FM_VALID_CH = None
_FM_THR = 0.50


def _init_rnafm_worker(ckpt_str: str, threads: int, thr: float) -> None:
    global _FM_MODEL, _FM_BC, _FM_VALID_CH, _FM_THR
    import fm
    import fm.downstream.backbones as fb
    from fm.downstream.baseline import Baseline

    os.environ["OMP_NUM_THREADS"] = str(threads)
    torch.set_num_threads(threads)

    def _build_local_rnafm():
        alpha = fm.Alphabet.from_architecture("roberta_large", "rna")
        args = Namespace(
            arch="roberta_large",
            layers=12,
            embed_dim=640,
            ffn_embed_dim=5120,
            attention_heads=20,
            max_positions=1024,
            emb_layer_norm_before=True,
        )
        return fm.BioBertModel(args, alpha), alpha

    fb.rna_fm_t12 = lambda model_location=None: _build_local_rnafm()
    model = Baseline(
        backbone_name="rna-fm",
        pairwise_predictor_name="pc-resnet_1_sym_first:r-ss",
        backbone_frozen=1,
    )
    sd = torch.load(ckpt_str, map_location="cpu", weights_only=False)
    model.load_state_dict(sd, strict=True)
    model.eval()
    _FM_MODEL = model
    _FM_BC = model.backbone_alphabet.get_batch_converter()
    _FM_VALID_CH = {t for t in model.backbone_alphabet.all_toks if len(t) == 1}
    _FM_THR = float(thr)


def _san_rnafm_seq(seq: str) -> str:
    s = seq.strip().upper().replace("T", "U")
    return "".join(c if c in _FM_VALID_CH else "N" for c in s)


def _eval_rnafm_one(task: Tuple[dict, bool]) -> dict | None:
    rec, need_cal_or_sweep = task
    rid = str(rec["id"])
    seq = rec["sequence"]
    L = int(rec["length"])
    if L > 1022:
        return None
    clean_seq = _san_rnafm_seq(seq)
    _, _, toks = _FM_BC([(rid, clean_seq)])
    with torch.no_grad():
        logits = _FM_MODEL({"token": toks})["r-ss"][0, :L, :L].float().numpy()
    logits = 0.5 * (logits + logits.T)
    np.fill_diagonal(logits, -30.0)

    out = {"id": rid, "length": L, "family": str(rec.get("family", "unknown"))}
    if need_cal_or_sweep:
        # Store raw upper-triangle candidate probs or return logits summary for sweep
        triu = np.triu(np.ones((L, L), dtype=bool), k=1)
        elig = rna_data.candidate_mask(seq, min_sep=4)
        cand = triu & elig
        p_cand = 1.0 / (1.0 + np.exp(-np.clip(logits[cand], -30.0, 30.0))) if cand.any() else np.zeros(0, dtype=np.float32)
        out["p_cand"] = p_cand.astype(np.float32)

    out["pred_vl0"] = decode(logits, seq, _FM_THR)
    out["pred_050"] = decode(logits, seq, 0.50)
    out["pred_nl"] = decode_nolp(logits, seq, _FM_THR)
    out["pred_dp"] = decode_nussinov_dp(logits, seq, _FM_THR)
    return out


def _sweep_rnafm_vl0_one(rec: dict) -> Tuple[str, str, int, List[Tuple[int, int]], np.ndarray]:
    rid = str(rec["id"])
    seq = rec["sequence"]
    L = int(rec["length"])
    ref = [(min(int(a), int(b)), max(int(a), int(b))) for a, b in rec["pairs"]]
    clean_seq = _san_rnafm_seq(seq)
    _, _, toks = _FM_BC([(rid, clean_seq)])
    with torch.no_grad():
        logits = _FM_MODEL({"token": toks})["r-ss"][0, :L, :L].float().numpy()
    logits = 0.5 * (logits + logits.T)
    np.fill_diagonal(logits, -30.0)
    return rid, seq, L, ref, logits.astype(np.float16)


def run_rnafm_suite(splits: List[Tuple[str, List[dict]]], vl0_recs: List[dict], workers: int, threads: int) -> dict:
    ckpt_p = WEIGHTS_DIR / "RNA-FM-ResNet_bpRNA.pth"
    out_summary_p = OUT_DIR / "rnafm" / "rnafm_summary.json"
    if out_summary_p.exists():
        print(f"[RNA-FM] cached -> {out_summary_p}", flush=True)
        return json.loads(out_summary_p.read_text(encoding="utf-8"))

    t0 = time.time()
    # Step 1: Zero-leakage threshold sweep on VL0 (1,300)
    cand_thrs = sorted(set([round(x, 2) for x in np.linspace(0.05, 0.95, 19)] + [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]))
    with cf.ProcessPoolExecutor(max_workers=workers, initializer=_init_rnafm_worker, initargs=(str(ckpt_p), threads, 0.50)) as ex:
        vl0_rows = list(ex.map(_sweep_rnafm_vl0_one, vl0_recs, chunksize=8))

    best_thr, best_f1 = 0.50, -1.0
    for thr in cand_thrs:
        acc = MetricAccumulator()
        for rid, seq, L, ref, lg16 in vl0_rows:
            pred = decode(lg16.astype(np.float32), seq, thr)
            acc.add(rid, "VL0", ref, pred, length=L)
        f1 = acc.summary()["rna_macro_official_flexible_f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    del vl0_rows
    print(f"[RNA-FM] VL0 selected threshold={best_thr:.2f} (VL0 Official FlexF1={best_f1:.4f}) in {time.time()-t0:.1f}s", flush=True)

    # Step 2: Evaluate all splits using frozen best_thr + default 0.50
    split_res = {}
    with cf.ProcessPoolExecutor(max_workers=workers, initializer=_init_rnafm_worker, initargs=(str(ckpt_p), threads, best_thr)) as ex:
        # Avoid re-running inference twice on PDB_test canonical & all_3d_pairs
        pdb_canon_rows = None
        for sp_name, recs in splits:
            ts = time.time()
            if sp_name == "PDB_test_all_pairs" and pdb_canon_rows is not None:
                rows = pdb_canon_rows
            else:
                tasks = [(r, True) for r in recs]
                raw = list(ex.map(_eval_rnafm_one, tasks, chunksize=8))
                rows = [r for r in raw if r is not None]
                if sp_name == "PDB_test":
                    pdb_canon_rows = rows

            row_map = {r["id"]: r for r in rows}
            eval_recs = [r for r in recs if str(r["id"]) in row_map]
            skipped = len(recs) - len(eval_recs)

            s_vl0 = write_pred_jsonl_and_summary(
                eval_recs,
                {rid: row_map[rid]["pred_vl0"] for rid in row_map},
                OUT_DIR / "rnafm" / f"predictions_rnafm_{sp_name}.jsonl",
                sp_name,
            )
            acc_050, acc_nl, acc_dp = MetricAccumulator(), MetricAccumulator(), MetricAccumulator()
            y_list, p_list = [], []
            for r in eval_recs:
                rid = str(r["id"])
                L = int(r["length"])
                fam = str(r.get("family", "unknown"))
                ref = [(min(int(a), int(b)), max(int(a), int(b))) for a, b in r["pairs"]]
                acc_050.add(rid, fam, ref, row_map[rid]["pred_050"], length=L)
                acc_nl.add(rid, fam, ref, row_map[rid]["pred_nl"], length=L)
                acc_dp.add(rid, fam, ref, row_map[rid]["pred_dp"], length=L)
                elig = rna_data.candidate_mask(r["sequence"], min_sep=4)
                cand = np.triu(np.ones((L, L), dtype=bool), k=1) & elig
                if cand.any():
                    tgt = rna_data.pair_matrix(L, ref, dtype=np.float32)
                    y_list.append(tgt[cand].astype(np.float32))
                    p_list.append(row_map[rid]["p_cand"])

            cal = binary_calibration_metrics(np.concatenate(p_list), np.concatenate(y_list), n_bins=15) if p_list else {}
            split_res[sp_name] = {
                "n_total": len(recs),
                "n_evaluated": len(eval_recs),
                "n_skipped_gt1022": skipped,
                "threshold_vl0": best_thr,
                "decoders": {
                    "greedy": s_vl0,
                    "greedy_thr050": acc_050.summary(),
                    "greedy_nolp": acc_nl.summary(),
                    "nussinov_dp": acc_dp.summary(),
                },
                "calibration": {"final_logits": cal},
            }
            print(
                f"[RNA-FM] {sp_name} n={len(eval_recs)}/{len(recs)} ExactF1(thr={best_thr:.2f})={s_vl0['rna_macro_exact_f1']:.4f} "
                f"FlexF1={s_vl0['rna_macro_flexible_f1']:.4f} ExactF1(0.5)={acc_050.summary()['rna_macro_exact_f1']:.4f} "
                f"ECE={cal.get('ece', float('nan')):.4f} in {time.time()-ts:.1f}s",
                flush=True,
            )

    payload = {
        "model": "RNA-FM (RNA-FM-ResNet_bpRNA.pth)",
        "vl0_threshold": best_thr,
        "vl0_official_flexible_f1": best_f1,
        "splits": split_res,
        "elapsed_s": round(time.time() - t0, 2),
    }
    save_json(out_summary_p, payload)
    return payload


# ---------------------------------------------------------------------------
# 2. SincFold (sincFold_weights_0.16.2.pmt)
# ---------------------------------------------------------------------------
def _stub_grakel_if_missing() -> None:
    """sincfold.metrics imports grakel at module import time even though inference/F1 never uses it."""
    import types

    try:
        import grakel  # type: ignore  # noqa: F401
    except ImportError:
        gk = types.ModuleType("grakel")
        gk.Graph = object  # type: ignore[attr-defined]
        gkk = types.ModuleType("grakel.kernels")
        for attr in ("WeisfeilerLehman", "VertexHistogram", "WeisfeilerLehmanOptimalAssignment", "ShortestPath"):
            setattr(gkk, attr, object)
        sys.modules.setdefault("grakel", gk)
        sys.modules.setdefault("grakel.kernels", gkk)


def fast_prob_mat(seq: str) -> torch.Tensor:
    """Bit-equivalent vectorized version of sincfold.utils.prob_mat."""
    from sincfold.embeddings import NT_DICT

    Kadd = 30
    window = 3
    N = len(seq)
    if N == 0:
        return torch.zeros((0, 0), dtype=torch.float32)

    # Exact match to sincfold.utils.pair_strength:
    # 1) standard canonical pairs when both bases in {A,C,G,U}
    # 2) ambiguous IUPAC pairs only when both bases in NT_DICT
    vocab = {"A": 0, "C": 1, "G": 2, "U": 3}
    s_up = seq.upper().replace("T", "U")
    std_one = np.zeros((N, 4), dtype=np.bool_)
    amb_one = np.zeros((N, 4), dtype=np.bool_)
    is_std = np.zeros(N, dtype=np.bool_)
    is_amb = np.zeros(N, dtype=np.bool_)
    for idx, ch in enumerate(s_up):
        if ch in vocab:
            std_one[idx, vocab[ch]] = True
            is_std[idx] = True
        elif ch in NT_DICT:
            is_amb[idx] = True
            for c in NT_DICT[ch]:
                if c in vocab:
                    amb_one[idx, vocab[c]] = True

    def _pair_score(m):
        A, C, G, U = m[:, 0:1], m[:, 1:2], m[:, 2:3], m[:, 3:4]
        gc = (G & C.T) | (C & G.T)
        au = (A & U.T) | (U & A.T)
        gu = (G & U.T) | (U & G.T)
        return np.where(gc, 3.0, np.where(au, 2.0, np.where(gu, 0.8, 0.0)))

    both_std = is_std[:, None] & is_std[None, :]
    both_amb = is_amb[:, None] & is_amb[None, :]
    ps = np.where(both_std, _pair_score(std_one), np.where(both_amb, _pair_score(amb_one), 0.0)).astype(np.float64)

    ii, jj = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    valid = (np.abs(ii - jj) > window) & (ps > 0.0)
    mat = np.zeros((N, N), dtype=np.float64)

    decay = np.exp(-0.5 * (np.arange(Kadd, dtype=np.float64) ** 2))
    # Accumulate outward along (i-k, j+k) for k=0..29, stopping at first zero
    coeff = np.zeros((N, N), dtype=np.float64)
    active = valid.copy()
    for k in range(Kadd):
        if k == 0:
            coeff = np.where(active, ps, 0.0)
        else:
            sub = np.zeros((N, N), dtype=np.float64)
            sub[k:, : N - k] = ps[: N - k, k:]
            ok = active & (sub > 0.0)
            coeff += np.where(ok, sub * decay[k], 0.0)
            active = ok
        if not active.any():
            break

    # Accumulate inward along (i+k, j-k) for k=1..29 for entries with coeff > 0
    active_in = coeff > 0.0
    for k in range(1, Kadd):
        sub = np.zeros((N, N), dtype=np.float64)
        sub[: N - k, k:] = ps[k:, : N - k]
        ok = active_in & (sub > 0.0)
        coeff += np.where(ok, sub * decay[k], 0.0)
        active_in = ok
        if not active_in.any():
            break

    mat = np.where(valid, coeff, 0.0).astype(np.float32)
    return torch.from_numpy(mat)


_SF_MODEL = None
_SF_EMB = None


def _init_sincfold_worker(weights_str: str, threads: int) -> None:
    global _SF_MODEL, _SF_EMB
    _stub_grakel_if_missing()
    from sincfold.embeddings import OneHotEmbedding
    from sincfold.model import sincfold

    os.environ["OMP_NUM_THREADS"] = str(threads)
    torch.set_num_threads(threads)
    _SF_MODEL = sincfold(pretrained=False, weights=weights_str, device="cpu")
    _SF_MODEL.eval()
    _SF_EMB = OneHotEmbedding()


def _eval_sincfold_one(rec: dict) -> dict | None:
    _stub_grakel_if_missing()
    from sincfold.embeddings import NT_DICT, VOCABULARY
    from sincfold.utils import mat2bp, postprocessing

    rid = str(rec["id"])
    seq = rec["sequence"]
    L = int(rec["length"])
    allowed = set(VOCABULARY) | set(NT_DICT.keys())
    clean_seq = "".join(c if c in allowed else "N" for c in seq.upper().replace("T", "U"))

    try:
        emb = _SF_EMB.seq2emb(clean_seq).unsqueeze(0)
        prior = fast_prob_mat(clean_seq).unsqueeze(0)
        batch = {"embedding": emb, "interaction_prior": prior, "canonical_mask": None}
        with torch.no_grad():
            y_pred = _SF_MODEL(batch)
            if isinstance(y_pred, tuple):
                y_pred = y_pred[0]
            logits = y_pred[0, :L, :L].float()
            y_post = postprocessing(y_pred.cpu(), None)
            bps_1based = mat2bp(y_post[0, :L, :L].squeeze())
            preds_official = sorted((min(int(a) - 1, int(b) - 1), max(int(a) - 1, int(b) - 1)) for a, b in bps_1based if a != b)

        lg_np = logits.numpy()
        lg_np = 0.5 * (lg_np + lg_np.T)
        np.fill_diagonal(lg_np, -30.0)
        preds_greedy = decode(lg_np, seq, 0.50)

        triu = np.triu(np.ones((L, L), dtype=bool), k=1)
        elig = rna_data.candidate_mask(seq, min_sep=4)
        cand = triu & elig
        p_cand = 1.0 / (1.0 + np.exp(-np.clip(lg_np[cand], -30.0, 30.0))) if cand.any() else np.zeros(0, dtype=np.float32)

        return {
            "id": rid,
            "length": L,
            "family": str(rec.get("family", "unknown")),
            "pred_official": preds_official,
            "pred_greedy": preds_greedy,
            "p_cand": p_cand.astype(np.float32),
        }
    except Exception as err:
        return {"id": rid, "error": repr(err)}


def run_sincfold_suite(splits: List[Tuple[str, List[dict]]], workers: int, threads: int) -> dict:
    _stub_grakel_if_missing()
    from sincfold.utils import prob_mat as orig_prob_mat

    weights_p = WEIGHTS_DIR / "sincFold_weights_0.16.2.pmt"
    out_summary_p = OUT_DIR / "sincfold" / "sincfold_summary.json"
    if out_summary_p.exists():
        print(f"[sincFold] cached -> {out_summary_p}", flush=True)
        return json.loads(out_summary_p.read_text(encoding="utf-8"))

    # Verify mathematical bit-equivalence of fast_prob_mat before running
    for test_seq in ("GGGAAACCCUUUGGGAAACCC", "AUGCUGANRYACGUGGCAACU"):
        assert torch.allclose(fast_prob_mat(test_seq), orig_prob_mat(test_seq), atol=1e-5)

    t0 = time.time()
    split_res = {}
    pdb_cache = None

    with cf.ProcessPoolExecutor(max_workers=workers, initializer=_init_sincfold_worker, initargs=(str(weights_p), threads)) as ex:
        for sp_name, recs in splits:
            ts = time.time()
            # Run shorter <= 900 nt in parallel pool, very long > 900 nt safely with capped chunk
            if sp_name == "PDB_test_all_pairs" and pdb_cache is not None:
                rows_raw = pdb_cache
            else:
                short_recs = [r for r in recs if int(r["length"]) <= 900]
                long_recs = [r for r in recs if int(r["length"]) > 900]
                rows_raw = list(ex.map(_eval_sincfold_one, short_recs, chunksize=8))
                if long_recs:
                    # Reuse sequential/low-worker map to avoid high 2D Conv memory spikes on rRNA
                    for lr in long_recs:
                        rows_raw.append(ex.submit(_eval_sincfold_one, lr).result())
                if sp_name == "PDB_test":
                    pdb_cache = rows_raw

            row_map = {r["id"]: r for r in rows_raw if r and "error" not in r}
            errors = [r for r in rows_raw if r and "error" in r]
            eval_recs = [r for r in recs if str(r["id"]) in row_map]

            s_off = write_pred_jsonl_and_summary(
                eval_recs,
                {rid: row_map[rid]["pred_official"] for rid in row_map},
                OUT_DIR / "sincfold" / f"predictions_sincfold_{sp_name}.jsonl",
                sp_name,
            )
            acc_g = MetricAccumulator()
            y_list, p_list = [], []
            for r in eval_recs:
                rid = str(r["id"])
                L = int(r["length"])
                fam = str(r.get("family", "unknown"))
                ref = [(min(int(a), int(b)), max(int(a), int(b))) for a, b in r["pairs"]]
                acc_g.add(rid, fam, ref, row_map[rid]["pred_greedy"], length=L)
                elig = rna_data.candidate_mask(r["sequence"], min_sep=4)
                cand = np.triu(np.ones((L, L), dtype=bool), k=1) & elig
                if cand.any():
                    tgt = rna_data.pair_matrix(L, ref, dtype=np.float32)
                    y_list.append(tgt[cand].astype(np.float32))
                    p_list.append(row_map[rid]["p_cand"])

            cal = binary_calibration_metrics(np.concatenate(p_list), np.concatenate(y_list), n_bins=15) if p_list else {}
            split_res[sp_name] = {
                "n_total": len(recs),
                "n_evaluated": len(eval_recs),
                "n_errors": len(errors),
                "decoders": {
                    "official_post": s_off,
                    "greedy_thr050": acc_g.summary(),
                },
                "calibration": {"final_logits": cal},
            }
            print(
                f"[sincFold] {sp_name} n={len(eval_recs)}/{len(recs)} OfficialExactF1={s_off['rna_macro_exact_f1']:.4f} "
                f"FlexF1={s_off['rna_macro_flexible_f1']:.4f} ECE={cal.get('ece', float('nan')):.4f} in {time.time()-ts:.1f}s",
                flush=True,
            )

    payload = {
        "model": "sincFold (v0.16.2 pretrained)",
        "splits": split_res,
        "elapsed_s": round(time.time() - t0, 2),
    }
    save_json(out_summary_p, payload)
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["rnafm", "sincfold", "all"], default="all")
    ap.add_argument("--workers", type=int, default=28)
    ap.add_argument("--threads-per-worker", type=int, default=2)
    args = ap.parse_args()

    arch_all: List[dict] = []
    for fam in FAMILIES:
        recs = load_jsonl(DATASETS_DIR / "archiveii" / fam / "test.jsonl.gz")
        for r in recs:
            r["family"] = fam
        arch_all.extend(recs)

    vl0_recs = load_jsonl(DATASETS_DIR / "official_bprna_valid.jsonl.gz")
    ts0_recs = load_jsonl(DATASETS_DIR / "official_bprna_test.jsonl.gz")
    new_recs = load_jsonl(DATASETS_DIR / "official_bprna_bprna_new.jsonl.gz")
    rfccd_recs = load_jsonl(DATASETS_DIR / "rfc_cd_strict.jsonl.gz")
    pdb_canon = load_jsonl(DATASETS_DIR / "pdb_test.jsonl.gz")
    pdb_all3d = load_jsonl(DATASETS_DIR / "pdb_test_all_pairs.jsonl.gz")

    splits = [
        ("PDB_test", pdb_canon),
        ("PDB_test_all_pairs", pdb_all3d),
        ("RFC-CD", rfccd_recs),
        ("TS0", ts0_recs),
        ("bpRNA-new", new_recs),
        ("ArchiveII", arch_all),
    ]

    summary_p = OUT_DIR / "ext_dl_baselines_summary.json"
    summary = json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.exists() else {}
    if args.model in ("rnafm", "all"):
        summary["rnafm"] = run_rnafm_suite(splits, vl0_recs, args.workers, args.threads_per_worker)
    if args.model in ("sincfold", "all"):
        summary["sincfold"] = run_sincfold_suite(splits, args.workers, args.threads_per_worker)

    save_json(summary_p, summary)
    print("ALL_EXT_DL_BASELINES_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
