#!/usr/bin/env python
"""Generate standardized single-seed (seed=17) 650M C2TF & controlled ablation YAML configs
for ICML 2027 end-to-end training across ArchiveII (9 folds) and bpRNA (flagship + 4 ablations).
"""
from __future__ import annotations

import copy
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "configs" / "icml2027"

FAMILIES = ["5s", "srp", "RNaseP", "tRNA", "telomerase", "tmRNA", "16s", "23s", "grp1"]
DIAG_FAMILIES = ["telomerase", "16s", "tmRNA"]


def base_train_block() -> dict:
    return {
        "epochs": 15,
        "batch_size": 1,
        "eval_batch_size": 1,
        "eval_max_tokens_per_batch": 512,
        "bucket_size": 1,
        "grad_accum": 1,
        "optimizer": "adam",
        "betas": [0.9, 0.999],
        "lr": 1.0e-4,
        "weight_decay": 0.0,
        "fused_optimizer": True,
        "loss": "full_upper_triangle",
        "scheduler": "linear",
        "scheduler_total_steps": 7000,
        "min_lr_ratio": 0.1,
        "warmup_steps": 0,
        "clip_grad_norm": 1.0,
        "bf16": True,
        "patience": 0,
        "log_every": 50,
        "num_workers": 0,
        "save_every_epoch": False,
        "save_epochs": [13, 14, 15],
        "smoke_epochs": 2,
        "smoke_max_length": 512,
        "smoke_max_records": 8,
        "unfreeze_initial_denom_lr": 10.0,
        "unfreeze_entry_lr": "base",
        "unfreeze_schedule": {
            1: {"mode": "frozen"},
            4: {"mode": "last_k", "last_k": 3},
            7: {"mode": "last_k", "last_k": 6},
            10: {"mode": "last_k", "last_k": 9},
            13: {"mode": "last_k", "last_k": 12},
        },
    }


def c2tf_head_kwargs() -> dict:
    return {
        "channels": ["s0", "bpp", "bpp_entropy", "log_distance", "candidate_mask"],
        "conv_dim": 64,
        "depth": 4,
        "kernel_size": 3,
        "base_blocks": 2,
        "base_conv_dim": 64,
        "zero_init": True,
        "fusion_mode": "convex_gate",
        "prior_eps": 1.0e-4,
        "gate_init_bias": -1.5,
        "s0_dropout_prob": 0.35,
        "s0_shift_range": [-4.5, -1.5],
        "prior_scale_init": 1.0,
        "prior_bias_init": 0.0,
    }


def backbone_block() -> dict:
    return {
        "type": "rinalmo",
        "lm_config": "giga",
        "pretrained_path": "weights/rinalmo_giga_native.pt",
        "mode": "frozen",
        "last_k": 3,
        "flash_attn": False,
        "gradient_checkpointing": True,
    }


def make_archiveii_cfg(family: str, variant: str = "c2tf_full") -> dict:
    head_kw = c2tf_head_kwargs()
    data_channels = ["bpp", "bpp_entropy"]
    if variant == "wo_convex_gate":
        head_kw["fusion_mode"] = "additive"
        head_kw["s0_dropout_prob"] = 0.0
    elif variant == "wo_logdist_entropy":
        data_channels = ["bpp"]
        head_kw["channels"] = ["s0", "bpp", "distance", "mask"]

    run_name = (
        f"c2tf_arch_{family}_s17"
        if variant == "c2tf_full"
        else f"c2tf_arch_{family}_{variant}_s17"
    )
    return {
        "run_name": run_name,
        "seed": 17,
        "device": "auto",
        "output_dir": "runs",
        "data": {
            "train": {"glob": f"data/datasets/archiveii/{family}/train.jsonl.gz"},
            "select": {"glob": f"data/datasets/archiveii/{family}/valid.jsonl.gz"},
            "eval": {family: {"glob": f"data/datasets/archiveii/{family}/test.jsonl.gz"}},
            "thermo_dir": "data/thermo/unified",
            "require_thermo": True,
            "channels": data_channels,
            "max_length": 4096,
            "min_sep": 4,
            "strict_sequence": False,
            "strict_pairs": False,
            "require_eligible": False,
            "use_rinalmo_alphabet": True,
        },
        "model": {
            "backbone": backbone_block(),
            "head": {"type": "wide2d", "kwargs": head_kw},
        },
        "train": base_train_block(),
        "selection": {
            "metric": "rna_macro_official_flexible_f1",
            "thresholds": "0.01:0.50:0.01",
        },
        "decode": {"min_sep": 4, "write_predictions": True},
    }


def make_bprna_cfg(variant: str) -> dict:
    head_kw = copy.deepcopy(c2tf_head_kwargs())
    data_channels = ["bpp", "bpp_entropy"]
    if variant == "full":
        run_name = "bprna_c2tf_full_s17"
    elif variant == "wo_convex_gate":
        run_name = "bprna_c2tf_wo_convex_gate_s17"
        head_kw["fusion_mode"] = "additive"
        head_kw["s0_dropout_prob"] = 0.0
    elif variant == "wo_s0dropout":
        run_name = "bprna_c2tf_wo_s0dropout_s17"
        head_kw["s0_dropout_prob"] = 0.0
    elif variant == "wo_logdist_entropy":
        run_name = "bprna_c2tf_wo_logdist_entropy_s17"
        data_channels = ["bpp"]
        head_kw["channels"] = ["s0", "bpp", "distance", "mask"]
    elif variant == "zerobpp":
        run_name = "bprna_c2tf_zerobpp_s17"
        head_kw["zero_channels"] = ["bpp", "bpp_entropy"]
    else:
        raise ValueError(variant)

    return {
        "run_name": run_name,
        "seed": 17,
        "device": "auto",
        "output_dir": "runs",
        "data": {
            "train": {"glob": "data/datasets/official_bprna_train.jsonl.gz"},
            "select": {"glob": "data/datasets/official_bprna_valid.jsonl.gz"},
            "eval": {
                "TS0": {"glob": "data/datasets/official_bprna_test.jsonl.gz"},
                "bpRNA-new": {"glob": "data/datasets/official_bprna_bprna_new.jsonl.gz"},
                "RFC-CD": {"glob": "data/datasets/rfc_cd_strict.jsonl.gz"},
            },
            "thermo_dir": "data/thermo/unified",
            "require_thermo": True,
            "channels": data_channels,
            "max_length": 1024,
            "min_sep": 4,
            "strict_sequence": False,
            "strict_pairs": False,
            "require_eligible": False,
            "use_rinalmo_alphabet": True,
        },
        "model": {
            "backbone": backbone_block(),
            "head": {"type": "wide2d", "kwargs": head_kw},
        },
        "train": base_train_block(),
        "selection": {
            "metric": "rna_macro_official_flexible_f1",
            "thresholds": "0.01:0.50:0.01",
        },
        "decode": {"min_sep": 4, "write_predictions": True},
    }


def write_yaml(path: Path, payload: dict, comment: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = f"# {comment}\n" + yaml.safe_dump(payload, sort_keys=False)
    path.write_text(text, encoding="utf-8")


def main() -> int:
    arch_dir = OUT_ROOT / "archiveii_c2tf_s17"
    for fam in FAMILIES:
        cfg = make_archiveii_cfg(fam, "c2tf_full")
        write_yaml(
            arch_dir / f"c2tf_{fam}_s17.yaml",
            cfg,
            f"ICML 2027 Exp A: ArchiveII 650M C2TF Leave-One-Family-Out ({fam}, seed=17)",
        )

    bprna_dir = OUT_ROOT / "bprna_c2tf_s17"
    for var, desc in [
        ("full", "Exp B: Flagship 650M C2TF on TR0 -> VL0 -> TS0 / bpRNA-new / RFC-CD (seed=17)"),
        ("wo_convex_gate", "Exp C1: 650M C2TF w/o Convex Gate (Additive fusion, keeping new channels, seed=17)"),
        ("wo_s0dropout", "Exp C2: 650M C2TF w/o S0-Dropout (s0_dropout_prob=0.0, seed=17)"),
        ("wo_logdist_entropy", "Exp C3: 650M C2TF w/o log_distance & bpp_entropy (linear distance + standard mask, seed=17)"),
        ("zerobpp", "Exp C4: 650M C2TF Zero-BPP Matched-Capacity Control (zero_channels=[bpp, bpp_entropy], seed=17)"),
    ]:
        cfg = make_bprna_cfg(var)
        write_yaml(bprna_dir / f"bprna_c2tf_{var}_s17.yaml", cfg, f"ICML 2027 {desc}")

    diag_dir = OUT_ROOT / "archiveii_ablation_s17"
    for fam in DIAG_FAMILIES:
        for var in ("wo_convex_gate", "wo_logdist_entropy"):
            cfg = make_archiveii_cfg(fam, var)
            write_yaml(
                diag_dir / f"c2tf_{fam}_{var}_s17.yaml",
                cfg,
                f"ICML 2027 Optional Diagnostic Ablation: ArchiveII {fam} ({var}, seed=17)",
            )

    print(f"Generated 9 ArchiveII + 5 bpRNA + 6 Diagnostic YAML configs under {OUT_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
