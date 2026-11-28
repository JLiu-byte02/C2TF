#!/usr/bin/env python
"""Generate all ICML 2027 C2TF-v2, multi-seed bpRNA, and ArchiveII YAML configs."""
from __future__ import annotations

import copy
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "configs" / "c2tf_v2"

FAMILIES = ["5s", "srp", "RNaseP", "tRNA", "telomerase", "tmRNA", "16s", "23s", "grp1"]
POLAR_FAMILIES = ["telomerase", "tmRNA"]


def base_train_block(*, aux_seq_weight: float = 0.25) -> dict:
    block = {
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
    if aux_seq_weight > 0.0:
        block["aux_seq_weight"] = float(aux_seq_weight)
    return block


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


def head_kwargs_v2() -> dict:
    return {
        "channels": ["s0", "bpp", "bpp_entropy", "log_distance", "candidate_mask"],
        "conv_dim": 64,
        "depth": 4,
        "kernel_size": 3,
        "base_blocks": 2,
        "base_conv_dim": 64,
        "zero_init": True,
        "fusion_mode": "decoupled_convex_gate",
        "prior_eps": 1.0e-4,
        "gate_init_bias": -1.0,
        "s0_dropout_prob": 0.30,
        "s0_dropout_prob_end": 0.10,
        "s0_shift_range": [-4.0, -1.2],
        "prior_scale_init": 1.0,
        "prior_bias_init": 0.0,
        "phys_residual_scale": 2.0,
    }


def head_kwargs_v1() -> dict:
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


def make_bprna_cfg(variant: str, seed: int) -> dict:
    aux_w = 0.25
    if variant == "c2tf_v2":
        head_kw = head_kwargs_v2()
        run_name = f"c2tf_v2_bprna_s{seed}"
    elif variant == "c2tf_v2_wo_aux_bce":
        head_kw = head_kwargs_v2()
        aux_w = 0.0
        run_name = f"c2tf_v2_wo_aux_bce_bprna_s{seed}"
    elif variant == "c2tf_v2_wo_phys_bound":
        head_kw = head_kwargs_v2()
        head_kw["phys_residual_scale"] = 12.0
        run_name = f"c2tf_v2_wo_phys_bound_bprna_s{seed}"
    elif variant == "c2tf_v1":
        head_kw = head_kwargs_v1()
        aux_w = 0.0
        run_name = f"bprna_c2tf_full_s{seed}"
    elif variant == "wo_convex_gate":
        head_kw = head_kwargs_v1()
        head_kw["fusion_mode"] = "additive"
        head_kw["s0_dropout_prob"] = 0.0
        aux_w = 0.0
        run_name = f"bprna_c2tf_wo_convex_gate_s{seed}"
    else:
        raise ValueError(variant)

    return {
        "run_name": run_name,
        "seed": int(seed),
        "device": "auto",
        "output_dir": "runs",
        "data": {
            "train": {"glob": "data/datasets/official_bprna_train.jsonl.gz"},
            "select": {"glob": "data/datasets/official_bprna_valid.jsonl.gz"},
            "eval": {
                "TS0": {"glob": "data/datasets/official_bprna_test.jsonl.gz"},
                "bpRNA-new": {"glob": "data/datasets/official_bprna_bprna_new.jsonl.gz"},
                "RFC-CD": {"glob": "data/datasets/rfc_cd_strict.jsonl.gz"},
                "PDB_test": {"glob": "data/datasets/pdb_test.jsonl.gz"},
            },
            "thermo_dir": "data/thermo/unified",
            "require_thermo": True,
            "channels": ["bpp", "bpp_entropy"],
            "max_length": 1024,
            "min_sep": 4,
            "strict_sequence": False,
            "strict_pairs": False,
            "require_eligible": False,
            "use_rinalmo_alphabet": True,
        },
        "model": {
            "backbone": backbone_block(),
            "head": {"type": "wide2d", "kwargs": copy.deepcopy(head_kw)},
        },
        "train": base_train_block(aux_seq_weight=aux_w),
        "selection": {
            "metric": "rna_macro_official_flexible_f1",
            "thresholds": "0.01:0.50:0.01",
        },
        "decode": {"min_sep": 4, "write_predictions": True},
    }


def make_archiveii_v2_cfg(family: str, seed: int) -> dict:
    run_name = f"c2tf_v2_arch_{family}_s{seed}"
    return {
        "run_name": run_name,
        "seed": int(seed),
        "device": "auto",
        "output_dir": "runs",
        "data": {
            "train": {"glob": f"data/datasets/archiveii/{family}/train.jsonl.gz"},
            "select": {"glob": f"data/datasets/archiveii/{family}/valid.jsonl.gz"},
            "eval": {family: {"glob": f"data/datasets/archiveii/{family}/test.jsonl.gz"}},
            "thermo_dir": "data/thermo/unified",
            "require_thermo": True,
            "channels": ["bpp", "bpp_entropy"],
            "max_length": 4096,
            "min_sep": 4,
            "strict_sequence": False,
            "strict_pairs": False,
            "require_eligible": False,
            "use_rinalmo_alphabet": True,
        },
        "model": {
            "backbone": backbone_block(),
            "head": {"type": "wide2d", "kwargs": head_kwargs_v2()},
        },
        "train": base_train_block(aux_seq_weight=0.25),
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
    bprna_specs = [
        ("c2tf_v2", 17, "C2TF-v2 Anchored Decoupled Convex Gate bpRNA flagship (seed=17)"),
        ("c2tf_v2", 42, "C2TF-v2 Anchored Decoupled Convex Gate bpRNA flagship (seed=42)"),
        ("c2tf_v2", 73, "C2TF-v2 Anchored Decoupled Convex Gate bpRNA flagship (seed=73)"),
        ("c2tf_v1", 42, "C2TF-v1 Coupled Convex Gate bpRNA comparison (seed=42)"),
        ("c2tf_v1", 73, "C2TF-v1 Coupled Convex Gate bpRNA comparison (seed=73)"),
        ("wo_convex_gate", 42, "w/o Convex Gate Additive Residual bpRNA comparison (seed=42)"),
        ("wo_convex_gate", 73, "w/o Convex Gate Additive Residual bpRNA comparison (seed=73)"),
        ("c2tf_v2_wo_aux_bce", 17, "C2TF-v2 Ablation: w/o Aux Sequence BCE (seed=17)"),
        ("c2tf_v2_wo_phys_bound", 17, "C2TF-v2 Ablation: w/o Bounded Physics Residual (seed=17)"),
    ]
    for var, seed, desc in bprna_specs:
        cfg = make_bprna_cfg(var, seed)
        write_yaml(OUT_ROOT / f"{cfg['run_name']}.yaml", cfg, desc)

    count_arch = 0
    for fam in FAMILIES:
        cfg = make_archiveii_v2_cfg(fam, 17)
        write_yaml(
            OUT_ROOT / f"{cfg['run_name']}.yaml",
            cfg,
            f"C2TF-v2 ArchiveII Leave-One-Family-Out ({fam}, seed=17)",
        )
        count_arch += 1
    for fam in POLAR_FAMILIES:
        for seed in (42, 73):
            cfg = make_archiveii_v2_cfg(fam, seed)
            write_yaml(
                OUT_ROOT / f"{cfg['run_name']}.yaml",
                cfg,
                f"C2TF-v2 ArchiveII Polar Multi-Seed ({fam}, seed={seed})",
            )
            count_arch += 1

    print(f"Generated {len(bprna_specs)} bpRNA configs + {count_arch} ArchiveII configs in {OUT_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
