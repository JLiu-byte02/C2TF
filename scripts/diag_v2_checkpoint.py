#!/usr/bin/env python
"""Lightweight zero-leakage diagnostic on a validation split for C2TF-v2 checkpoints."""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import sys
from pathlib import Path
from typing import List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import data as rna_data  # noqa: E402
from src.model import Wide2DHead, build_model  # noqa: E402


def seq_sha256(seq: str) -> str:
    return hashlib.sha256(seq.strip().upper().replace("T", "U").encode("ascii")).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--valid-jsonl", required=True)
    ap.add_argument("--thermo-dir", default="data/thermo/unified")
    ap.add_argument("--max-records", type=int, default=32)
    args = ap.parse_args()

    torch.set_num_threads(4)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    mcfg = copy.deepcopy(ckpt["cfg"]["model"])
    bb = mcfg.get("backbone") or {}
    bb["pretrained_path"] = None
    bb["allow_random_init"] = True
    bb["flash_attn"] = False
    model = build_model(mcfg)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    alpha = rna_data.get_alphabet(prefer_rinalmo=True)

    with gzip.open(args.valid_jsonl, "rt", encoding="utf-8") as fh:
        recs = [json.loads(ln) for ln in fh if ln.strip()][: args.max_records]

    sums = {k: 0.0 for k in ("pos_s0", "neg_s0", "pos_seq", "neg_seq", "pos_phys", "neg_phys", "pos_gate", "neg_gate", "pos_n", "neg_n")}
    thermo_dir = Path(args.thermo_dir)
    dch = model.data_channels()

    with torch.no_grad():
        for rec in recs:
            seq = rec["sequence"]
            L = int(rec["length"])
            ref = [(min(int(a), int(b)), max(int(a), int(b))) for a, b in rec["pairs"]]
            features = None
            if dch:
                d = np.load(thermo_dir / f"{seq_sha256(seq)}.npz", allow_pickle=True)
                raw_bpp = np.asarray(d["bpp"], dtype=np.float32)[:L, :L]
                bpp = np.maximum(raw_bpp, raw_bpp.T)
                np.fill_diagonal(bpp, 0.0)
                features = {}
                for c in dch:
                    if c == "bpp":
                        features["bpp"] = torch.from_numpy(bpp).unsqueeze(0)
                    elif c == "bpp_entropy":
                        rs = np.clip(bpp.sum(axis=-1), 1e-6, 1.0 - 1e-6)
                        pe = -(rs * np.log(rs) + (1.0 - rs) * np.log(1.0 - rs)) / np.log(2.0)
                        pent = 0.5 * (pe[:, None] + pe[None, :]).astype(np.float32)
                        np.fill_diagonal(pent, 0.0)
                        features["bpp_entropy"] = torch.from_numpy(pent).unsqueeze(0)

            toks = torch.tensor([alpha.encode(seq)], dtype=torch.long)
            elig_np = rna_data.candidate_mask(seq, min_sep=4)
            rep = model.backbone(toks, padding_mask=toks.eq(1))
            emb = model._sequence_embeddings(rep, toks, torch.tensor([L]), toks.eq(1))
            assert isinstance(model.head, Wide2DHead)
            dg = model.head.forward_with_diagnostics(
                emb,
                features=features,
                pair_mask=torch.ones((1, L, L), dtype=torch.bool),
                eligible_mask=torch.from_numpy(elig_np).unsqueeze(0),
            )
            triu = np.triu(np.ones((L, L), dtype=bool), k=1) & elig_np
            tgt = rna_data.pair_matrix(L, ref, dtype=np.float32) > 0.5
            pos = torch.from_numpy(triu & tgt)
            neg = torch.from_numpy(triu & (~tgt))

            s0 = dg["base_logits"][0, :L, :L].float()
            seq_l = dg.get("seq_logits", s0.unsqueeze(0))[0, :L, :L].float()
            phys_l = dg["prior_logits"][0, :L, :L].float()
            gate = dg["gate"][0, :L, :L].float()

            for mask, tag in ((pos, "pos"), (neg, "neg")):
                if mask.any():
                    sums[f"{tag}_n"] += int(mask.sum().item())
                    sums[f"{tag}_s0"] += float(s0[mask].sum().item())
                    sums[f"{tag}_seq"] += float(seq_l[mask].sum().item())
                    sums[f"{tag}_phys"] += float(phys_l[mask].sum().item())
                    sums[f"{tag}_gate"] += float(gate[mask].sum().item())

    pn = max(sums["pos_n"], 1.0)
    nn = max(sums["neg_n"], 1.0)
    out = {
        "epoch": ckpt.get("epoch"),
        "best_score": ckpt.get("best_score"),
        "n_valid_sampled": len(recs),
        "pos_pairs": int(sums["pos_n"]),
        "neg_pairs": int(sums["neg_n"]),
        "base_s0_pos_mean": round(sums["pos_s0"] / pn, 4),
        "base_s0_neg_mean": round(sums["neg_s0"] / nn, 4),
        "seq_stream_pos_mean": round(sums["pos_seq"] / pn, 4),
        "seq_stream_neg_mean": round(sums["neg_seq"] / nn, 4),
        "prior_pos_mean": round(sums["pos_phys"] / pn, 4),
        "prior_neg_mean": round(sums["neg_phys"] / nn, 4),
        "gate_pos_mean": round(sums["pos_gate"] / pn, 4),
        "gate_neg_mean": round(sums["neg_gate"] / nn, 4),
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
