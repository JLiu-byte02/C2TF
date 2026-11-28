#!/usr/bin/env python
"""CPU-parallel evaluator of archived 650M checkpoints on PDB_test (canonical + all_3d_pairs)."""
from __future__ import annotations

import concurrent.futures as cf
import copy
import gzip
import hashlib
import json
import os
import sys
import time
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
from src.model import Wide2DHead, build_model  # noqa: E402

DATASETS_DIR = WORK_ROOT / "data" / "datasets"
THERMO_DIR = WORK_ROOT / "data" / "thermo" / "unified"
OUT_DIR = WORK_ROOT / "baseline_cache" / "pdb_eval" / "models_650m"

HOME = Path.home()
V1_RUNS = Path(os.environ.get("V1_RUNS", str(HOME / "projects" / "baseline_v1" / "runs")))
S17_RUNS = Path(os.environ.get("S17_RUNS", str(HOME / "projects" / "icml2027_e2e_650m_s17" / "runs")))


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


_W_MODEL = None
_W_ALPHA = None
_W_THR = 0.2


def _init_worker(ckpt_str: str, threads: int) -> None:
    global _W_MODEL, _W_ALPHA, _W_THR
    for p in (str(WORK_ROOT / "deps"), str(WORK_ROOT / "third_party" / "RiNALMo-main"), str(WORK_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ["OMP_NUM_THREADS"] = str(threads)
    torch.set_num_threads(threads)
    ckpt = torch.load(ckpt_str, map_location="cpu", weights_only=False)
    mcfg = copy.deepcopy(ckpt["cfg"]["model"])
    bb = mcfg.get("backbone") or {}
    bb["pretrained_path"] = None
    bb["allow_random_init"] = True
    bb["flash_attn"] = False
    model = build_model(mcfg)
    model.load_state_dict(ckpt["model"], strict=True)
    if hasattr(model.backbone, "model"):
        model.backbone.model.config.model.transformer.use_flash_attn = False
        for blk in model.backbone.model.transformer.blocks:
            if hasattr(blk, "mh_attn") and hasattr(blk.mh_attn, "use_flash_attn"):
                blk.mh_attn.use_flash_attn = False
    model.eval()
    _W_MODEL = model
    _W_THR = float(ckpt.get("threshold", 0.2))
    _W_ALPHA = rna_data.get_alphabet(prefer_rinalmo=True)


def _eval_one(rec: dict) -> dict:
    rid = str(rec["id"])
    seq = rec["sequence"]
    L = int(rec["length"])
    dch = _W_MODEL.data_channels()
    features = None
    if dch:
        npz_p = THERMO_DIR / f"{seq_sha256(seq)}.npz"
        d = np.load(npz_p, allow_pickle=True)
        raw_bpp = np.asarray(d["bpp"], dtype=np.float32)[:L, :L]
        bpp = np.maximum(raw_bpp, raw_bpp.T)
        np.fill_diagonal(bpp, 0.0)
        features = {}
        for cname in dch:
            if cname == "bpp":
                features["bpp"] = torch.from_numpy(bpp).unsqueeze(0)
            elif cname == "bpp_entropy":
                row_sum = np.clip(bpp.sum(axis=-1), 1e-6, 1.0 - 1e-6)
                pos_ent = -(row_sum * np.log(row_sum) + (1.0 - row_sum) * np.log(1.0 - row_sum)) / np.log(2.0)
                pent = 0.5 * (pos_ent[:, None] + pos_ent[None, :]).astype(np.float32)
                np.fill_diagonal(pent, 0.0)
                features["bpp_entropy"] = torch.from_numpy(pent).unsqueeze(0)

    tokens = torch.tensor([_W_ALPHA.encode(seq)], dtype=torch.long)
    padding_mask = tokens.eq(1)
    lengths = torch.tensor([L], dtype=torch.long)
    elig_np = rna_data.candidate_mask(seq, min_sep=4)
    elig = torch.from_numpy(elig_np).unsqueeze(0)
    pmask = torch.ones((1, L, L), dtype=torch.bool)

    with torch.no_grad():
        rep = _W_MODEL.backbone(tokens, padding_mask=padding_mask)
        emb = _W_MODEL._sequence_embeddings(rep, tokens, lengths, padding_mask)
        if isinstance(_W_MODEL.head, Wide2DHead):
            dg = _W_MODEL.head.forward_with_diagnostics(emb, features=features, pair_mask=pmask, eligible_mask=elig)
            logits = dg["logits"][0, :L, :L].float().numpy()
            s0 = dg["base_logits"][0, :L, :L].float().numpy()
        else:
            logits = _W_MODEL.head(emb)[0, :L, :L].float().numpy()
            s0 = logits

    pred_g = decode(logits, seq, _W_THR)
    pred_nl = decode_nolp(logits, seq, _W_THR)
    pred_dp = decode_nussinov_dp(logits, seq, _W_THR)
    triu = np.triu(np.ones((L, L), dtype=bool), k=1)
    cand = triu & elig_np
    p_fin = 1.0 / (1.0 + np.exp(-np.clip(logits[cand], -30.0, 30.0))) if cand.any() else np.zeros(0, dtype=np.float32)
    p_s0 = 1.0 / (1.0 + np.exp(-np.clip(s0[cand], -30.0, 30.0))) if cand.any() else np.zeros(0, dtype=np.float32)
    return {
        "id": rid,
        "length": L,
        "seq": seq,
        "pred_g": pred_g,
        "pred_nl": pred_nl,
        "pred_dp": pred_dp,
        "p_fin": p_fin.astype(np.float32),
        "p_s0": p_s0.astype(np.float32),
    }


def score_records(records: List[dict], raw_outputs: Dict[str, dict], model_tag: str, split_name: str, thr: float) -> dict:
    acc_nl, acc_dp = MetricAccumulator(), MetricAccumulator()
    y_list, p_fin_list, p_s0_list = [], [], []
    preds_g = {}
    for r in records:
        rid = str(r["id"])
        L = int(r["length"])
        seq = r["sequence"]
        ref = [(min(int(a), int(b)), max(int(a), int(b))) for a, b in r["pairs"]]
        out = raw_outputs[rid]
        preds_g[rid] = out["pred_g"]
        acc_nl.add(rid, str(r.get("family", "PDB_crystal")), ref, out["pred_nl"], length=L)
        acc_dp.add(rid, str(r.get("family", "PDB_crystal")), ref, out["pred_dp"], length=L)
        elig_np = rna_data.candidate_mask(seq, min_sep=4)
        cand = np.triu(np.ones((L, L), dtype=bool), k=1) & elig_np
        tgt = rna_data.pair_matrix(L, ref, dtype=np.float32)
        if cand.any():
            y_list.append(tgt[cand].astype(np.float32))
            p_fin_list.append(out["p_fin"])
            p_s0_list.append(out["p_s0"])

    greedy_summary = write_pred_jsonl_and_summary(
        records, preds_g, OUT_DIR / model_tag / f"predictions_{split_name}.jsonl", split_name
    )
    y_cat = np.concatenate(y_list)
    cal_fin = binary_calibration_metrics(np.concatenate(p_fin_list), y_cat, n_bins=15)
    cal_s0 = binary_calibration_metrics(np.concatenate(p_s0_list), y_cat, n_bins=15)
    return {
        "n_rna": len(records),
        "threshold": thr,
        "decoders": {
            "greedy": greedy_summary,
            "greedy_nolp": acc_nl.summary(),
            "nussinov_dp": acc_dp.summary(),
        },
        "calibration": {"final_logits": cal_fin, "base_s0_logits": cal_s0},
    }


def eval_ckpt(model_tag: str, ckpt_path: Path, canon_records: List[dict], all_records: List[dict]) -> dict:
    out_p = OUT_DIR / model_tag / "pdb_diagnostics.json"
    if out_p.exists():
        print(f"[650M PDB] {model_tag} cached -> {out_p}", flush=True)
        return json.loads(out_p.read_text(encoding="utf-8"))
    if not ckpt_path.exists():
        print(f"[650M PDB] SKIP missing {ckpt_path}", flush=True)
        return {}
    t0 = time.time()
    thr = float(torch.load(ckpt_path, map_location="cpu", weights_only=False).get("threshold", 0.2))
    with cf.ProcessPoolExecutor(max_workers=8, initializer=_init_worker, initargs=(str(ckpt_path), 4)) as ex:
        rows = list(ex.map(_eval_one, canon_records, chunksize=4))
    raw_map = {r["id"]: r for r in rows}
    res = {
        "model_tag": model_tag,
        "checkpoint": str(ckpt_path),
        "threshold": thr,
        "canonical": score_records(canon_records, raw_map, model_tag, "PDB_test", thr),
        "all_3d_pairs": score_records(all_records, raw_map, model_tag, "PDB_test_all_pairs", thr),
        "elapsed_s": round(time.time() - t0, 2),
    }
    save_json(out_p, res)
    c_g = res["canonical"]["decoders"]["greedy"]
    a_g = res["all_3d_pairs"]["decoders"]["greedy"]
    print(
        f"[650M PDB] {model_tag}: canon ExactF1={c_g['rna_macro_exact_f1']:.4f} FlexF1={c_g['rna_macro_flexible_f1']:.4f} "
        f"ECE={res['canonical']['calibration']['final_logits']['ece']:.4f} | all3D ExactF1={a_g['rna_macro_exact_f1']:.4f} in {time.time()-t0:.1f}s",
        flush=True,
    )
    return res


def main() -> int:
    canon_records = load_jsonl(DATASETS_DIR / "pdb_test.jsonl.gz")
    all_records = load_jsonl(DATASETS_DIR / "pdb_test_all_pairs.jsonl.gz")
    targets = [
        ("tr0_officialhead_s17", V1_RUNS / "tr0_officialhead_s17" / "best.pt"),
        ("tr0_seq_s17", V1_RUNS / "tr0_seq_s17" / "best.pt"),
        ("bprna_c2tf_wo_logdist_entropy_s17", S17_RUNS / "bprna_c2tf_wo_logdist_entropy_s17" / "best.pt"),
        ("bprna_c2tf_zerobpp_s17", S17_RUNS / "bprna_c2tf_zerobpp_s17" / "best.pt"),
    ]
    all_res = {}
    for tag, ckpt in targets:
        r = eval_ckpt(tag, ckpt, canon_records, all_records)
        if r:
            all_res[tag] = r
    save_json(OUT_DIR / "remote_650m_pdb_summary.json", all_res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
