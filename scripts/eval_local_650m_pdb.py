#!/usr/bin/env python
"""CPU/GPU evaluator of archived 650M checkpoints on PDB_test (canonical + all_3d_pairs)."""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

WORK_ROOT = Path(__file__).resolve().parents[1]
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


def load_650m_model(ckpt_path: Path, device: torch.device) -> Tuple[torch.nn.Module, float]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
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
    model.to(device)
    model.eval()
    return model, float(ckpt.get("threshold", 0.2))


@torch.no_grad()
def eval_records(
    model: torch.nn.Module,
    alphabet,
    thr: float,
    records: List[dict],
    thermo_dir: Path,
    device: torch.device,
) -> Dict[str, dict]:
    dch = model.data_channels()
    raw_map: Dict[str, dict] = {}
    for rec in records:
        rid = str(rec["id"])
        seq = rec["sequence"]
        L = int(rec["length"])
        features = None
        if dch:
            npz_p = thermo_dir / f"{seq_sha256(seq)}.npz"
            d = np.load(npz_p, allow_pickle=True)
            raw_bpp = np.asarray(d["bpp"], dtype=np.float32)[:L, :L]
            bpp = np.maximum(raw_bpp, raw_bpp.T)
            np.fill_diagonal(bpp, 0.0)
            features = {}
            for cname in dch:
                if cname == "bpp":
                    features["bpp"] = torch.from_numpy(bpp).unsqueeze(0).to(device)
                elif cname == "bpp_entropy":
                    row_sum = np.clip(bpp.sum(axis=-1), 1e-6, 1.0 - 1e-6)
                    pos_ent = -(row_sum * np.log(row_sum) + (1.0 - row_sum) * np.log(1.0 - row_sum)) / np.log(2.0)
                    pent = 0.5 * (pos_ent[:, None] + pos_ent[None, :]).astype(np.float32)
                    np.fill_diagonal(pent, 0.0)
                    features["bpp_entropy"] = torch.from_numpy(pent).unsqueeze(0).to(device)

        tokens = torch.tensor([alphabet.encode(seq)], dtype=torch.long, device=device)
        padding_mask = tokens.eq(1)
        lengths = torch.tensor([L], dtype=torch.long, device=device)
        elig_np = rna_data.candidate_mask(seq, min_sep=4)
        elig = torch.from_numpy(elig_np).unsqueeze(0).to(device)
        pmask = torch.ones((1, L, L), dtype=torch.bool, device=device)

        rep = model.backbone(tokens, padding_mask=padding_mask)
        emb = model._sequence_embeddings(rep, tokens, lengths, padding_mask)
        if isinstance(model.head, Wide2DHead):
            dg = model.head.forward_with_diagnostics(emb, features=features, pair_mask=pmask, eligible_mask=elig)
            logits = dg["logits"][0, :L, :L].float().cpu().numpy()
            s0 = dg["base_logits"][0, :L, :L].float().cpu().numpy()
        else:
            logits = model.head(emb)[0, :L, :L].float().cpu().numpy()
            s0 = logits

        triu = np.triu(np.ones((L, L), dtype=bool), k=1)
        cand = triu & elig_np
        p_fin = 1.0 / (1.0 + np.exp(-np.clip(logits[cand], -30.0, 30.0))) if cand.any() else np.zeros(0, dtype=np.float32)
        p_s0 = 1.0 / (1.0 + np.exp(-np.clip(s0[cand], -30.0, 30.0))) if cand.any() else np.zeros(0, dtype=np.float32)
        raw_map[rid] = {
            "id": rid,
            "length": L,
            "seq": seq,
            "pred_g": decode(logits, seq, thr),
            "pred_nl": decode_nolp(logits, seq, thr),
            "pred_dp": decode_nussinov_dp(logits, seq, thr),
            "p_fin": p_fin.astype(np.float32),
            "p_s0": p_s0.astype(np.float32),
        }
    return raw_map


def score_records(records: List[dict], raw_map: Dict[str, dict], out_dir: Path, model_tag: str, split_name: str, thr: float) -> dict:
    acc_nl, acc_dp = MetricAccumulator(), MetricAccumulator()
    y_list, p_fin_list, p_s0_list = [], [], []
    preds_g = {}
    for r in records:
        rid = str(r["id"])
        L = int(r["length"])
        seq = r["sequence"]
        ref = [(min(int(a), int(b)), max(int(a), int(b))) for a, b in r["pairs"]]
        out = raw_map[rid]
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
        records, preds_g, out_dir / model_tag / f"predictions_{split_name}.jsonl", split_name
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", action="append", required=True, help="TAG=PATH_TO_PT")
    ap.add_argument("--datasets-dir", default="data/datasets")
    ap.add_argument("--thermo-dir", default="data/thermo/unified")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=10)
    args = ap.parse_args()

    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    ds_dir = Path(args.datasets_dir)
    thermo_dir = Path(args.thermo_dir)
    out_dir = Path(args.out_dir)

    canon_records = load_jsonl(ds_dir / "pdb_test.jsonl.gz")
    all_records = load_jsonl(ds_dir / "pdb_test_all_pairs.jsonl.gz")
    alphabet = rna_data.get_alphabet(prefer_rinalmo=True)

    results = {}
    for spec in args.ckpt:
        tag, ckpt_str = spec.split("=", 1)
        ckpt_p = Path(ckpt_str)
        out_p = out_dir / tag / "pdb_diagnostics.json"
        if out_p.exists():
            results[tag] = json.loads(out_p.read_text(encoding="utf-8"))
            print(f"[Local PDB] cached {tag}", flush=True)
            continue
        t0 = time.time()
        model, thr = load_650m_model(ckpt_p, device)
        raw_map = eval_records(model, alphabet, thr, canon_records, thermo_dir, device)
        res = {
            "model_tag": tag,
            "checkpoint": ckpt_p.name,
            "threshold": thr,
            "canonical": score_records(canon_records, raw_map, out_dir, tag, "PDB_test", thr),
            "all_3d_pairs": score_records(all_records, raw_map, out_dir, tag, "PDB_test_all_pairs", thr),
            "elapsed_s": round(time.time() - t0, 2),
        }
        save_json(out_p, res)
        results[tag] = res
        c_g = res["canonical"]["decoders"]["greedy"]
        a_g = res["all_3d_pairs"]["decoders"]["greedy"]
        print(
            f"[Local PDB] {tag}: canon ExactF1={c_g['rna_macro_exact_f1']:.4f} FlexF1={c_g['rna_macro_flexible_f1']:.4f} "
            f"ECE={res['canonical']['calibration']['final_logits']['ece']:.4f} | all3D ExactF1={a_g['rna_macro_exact_f1']:.4f} in {time.time()-t0:.1f}s",
            flush=True,
        )
    save_json(out_dir / "local_650m_pdb_summary.json", results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
