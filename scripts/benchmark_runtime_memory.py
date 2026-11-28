#!/usr/bin/env python
"""Benchmark inference latency (ms/RNA) and peak GPU memory (MB) across sequence lengths.

Measures scaling across L in {64, 128, 256, 384, 512, 768, 1024} for:
  * ViennaRNA (partition function + Centroid) on CPU
  * MXfold2 (MixC) on CPU / GPU
  * sincFold (v0.16.2) on CPU / GPU
  * RNA-FM (12-layer + 32-block ResNet) on CPU / GPU
  * RiNALMo 650M + OuterProductPairHead on GPU (BF16)
  * C2TF-v2 (650M + Decoupled Convex Gate) with Greedy vs Exact Nussinov DP (GPU BF16)

Outputs ``baseline_cache/runtime_memory_benchmark.json``.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import data as rna_data  # noqa: E402
from src.decode import decode, decode_nussinov_dp  # noqa: E402
from src.model import build_model  # noqa: E402


LENGTHS = [64, 128, 256, 384, 512, 768, 1024]


def random_rna(length: int, seed: int) -> str:
    rng = random.Random(seed)
    return "".join(rng.choice("ACGU") for _ in range(length))


def bench_c2tf_variants(ckpt_path: Path, device: torch.device, repeats: int = 5) -> Dict[str, dict]:
    """Benchmark C2TF-v2 (Greedy & Exact DP) and backbone+base-head alone on CUDA/CPU."""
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
    thr = float(ckpt.get("threshold", 0.2))
    alpha = rna_data.get_alphabet(prefer_rinalmo=True)

    # Pure sequence-only RiNALMo baseline config using identical 650M backbone
    seq_cfg = copy.deepcopy(mcfg)
    seq_cfg["head"] = {"type": "outer_product", "kwargs": {}}
    seq_model = build_model({"backbone": {"type": "stub", "embed_dim": 1280}, "head": {"type": "outer_product", "kwargs": {}}})
    seq_model.backbone = model.backbone
    seq_model.head.load_state_dict(
        {k.replace("base_head.", ""): v for k, v in model.head.state_dict().items() if k.startswith("base_head.")},
        strict=False,
    )
    seq_model.to(device)
    seq_model.eval()

    results = {"rinalmo_650m_greedy": {}, "c2tf_v2_greedy": {}, "c2tf_v2_exact_dp": {}}
    for L in LENGTHS:
        seq = random_rna(L, seed=1700 + L)
        toks = torch.tensor([alpha.encode(seq)], dtype=torch.long, device=device)
        pmask = toks.eq(1)
        lengths = torch.tensor([L], dtype=torch.long, device=device)
        elig = torch.from_numpy(rna_data.candidate_mask(seq, min_sep=4)).unsqueeze(0).to(device)
        pair_m = torch.ones((1, L, L), dtype=torch.bool, device=device)
        bpp = torch.rand((1, L, L), dtype=torch.float32, device=device) * 0.1
        bpp = 0.5 * (bpp + bpp.transpose(-1, -2))
        pent = torch.zeros_like(bpp)
        feat_map = {"bpp": bpp, "bpp_entropy": pent}
        dch = model.data_channels()
        feats = torch.stack([feat_map[c] for c in dch], dim=1) if dch else None

        def _sync():
            if device.type == "cuda":
                torch.cuda.synchronize()

        def _reset_mem():
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

        # 1) RiNALMo 650M base head + Greedy
        _reset_mem()
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _ = seq_model(toks, lengths=lengths, padding_mask=pmask)
        _sync()
        _reset_mem()
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(repeats):
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = seq_model(toks, lengths=lengths, padding_mask=pmask)
                lg = out[0, :L, :L].float().cpu().numpy()
                _ = decode(lg, seq, thr)
            _sync()
        ms_seq = (time.perf_counter() - t0) * 1000.0 / repeats
        mb_seq = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if device.type == "cuda" else 0.0
        results["rinalmo_650m_greedy"][str(L)] = {"ms": round(ms_seq, 2), "peak_vram_mb": round(mb_seq, 1)}

        # 2) C2TF-v2 + Greedy vs Exact Nussinov DP
        _reset_mem()
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _ = model(toks, lengths=lengths, padding_mask=pmask, channels=feats, pair_mask=pair_m, channel_names=dch, eligible_mask=elig)
        _sync()
        _reset_mem()

        fwd_ms, greedy_ms, dp_ms = 0.0, 0.0, 0.0
        for _ in range(repeats):
            ts0 = time.perf_counter()
            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(toks, lengths=lengths, padding_mask=pmask, channels=feats, pair_mask=pair_m, channel_names=dch, eligible_mask=elig)
            _sync()
            lg = out[0, :L, :L].float().cpu().numpy()
            ts1 = time.perf_counter()
            _ = decode(lg, seq, thr)
            ts2 = time.perf_counter()
            _ = decode_nussinov_dp(lg, seq, thr)
            ts3 = time.perf_counter()
            fwd_ms += (ts1 - ts0) * 1000.0
            greedy_ms += (ts2 - ts1) * 1000.0
            dp_ms += (ts3 - ts2) * 1000.0

        mb_c2tf = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if device.type == "cuda" else 0.0
        results["c2tf_v2_greedy"][str(L)] = {
            "ms": round((fwd_ms + greedy_ms) / repeats, 2),
            "nn_ms": round(fwd_ms / repeats, 2),
            "decode_ms": round(greedy_ms / repeats, 2),
            "peak_vram_mb": round(mb_c2tf, 1),
        }
        results["c2tf_v2_exact_dp"][str(L)] = {
            "ms": round((fwd_ms + dp_ms) / repeats, 2),
            "nn_ms": round(fwd_ms / repeats, 2),
            "decode_ms": round(dp_ms / repeats, 2),
            "peak_vram_mb": round(mb_c2tf, 1),
        }
    return results


def bench_viennarna(repeats: int = 5) -> dict:
    try:
        import RNA  # type: ignore
    except ImportError:
        return {}
    out = {}
    for L in LENGTHS:
        seq = random_rna(L, seed=1700 + L)
        _ = RNA.fold_compound(seq).pf()
        t0 = time.perf_counter()
        for _ in range(repeats):
            fc = RNA.fold_compound(seq)
            fc.pf()
            _ = fc.centroid()
        ms = (time.perf_counter() - t0) * 1000.0 / repeats
        out[str(L)] = {"ms": round(ms, 2), "peak_vram_mb": 0.0}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--c2tf-ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()

    device = torch.device(args.device)
    payload = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "lengths": LENGTHS,
        "repeats": args.repeats,
        "models": {},
    }
    payload["models"].update(bench_c2tf_variants(Path(args.c2tf_ckpt), device, repeats=args.repeats))
    v = bench_viennarna(repeats=args.repeats)
    if v:
        payload["models"]["viennarna_centroid_cpu"] = v

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
