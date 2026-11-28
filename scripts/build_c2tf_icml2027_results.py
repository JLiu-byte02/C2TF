#!/usr/bin/env python
"""Master ICML 2027 End-to-End 650M C2TF Analysis, Statistical Testing, Tables & 300-DPI Figures.

Compares C2TF (650M RiNALMo-Giga + Calibrated Convex Thermodynamic Gate) exclusively
against published baselines (ViennaRNA MFE/MEA/Centroid/BPP, MXfold2, RiNALMo 650M)
and controlled end-to-end ablations (w/o ConvexGate [Additive Residual], w/o S0-Dropout,
w/o LogDist & Entropy, w/o Weight Soup, and matched-parameter Zero-BPP control).

Outputs:
  * Clean master summary JSON (`results/c2tf_icml2027_master_summary.json`)
  * 9 structured CSV + Markdown tables (`06_Results/Tables` and `results/tables`)
  * 8 publication-quality 300-DPI PNG figures (`06_Results/Figures` and `results/figures`)
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.ndimage import maximum_filter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.decode import split_crossing_pairs  # noqa: E402
from src.metrics import flexible_prf, pair_prf  # noqa: E402

FAMILIES = [
    ("5s", "5S"),
    ("srp", "SRP"),
    ("RNaseP", "RNase P"),
    ("tRNA", "tRNA"),
    ("telomerase", "Telomerase"),
    ("tmRNA", "tmRNA"),
    ("16s", "16S"),
    ("23s", "23S"),
    ("grp1", "Group I intron"),
]

# Published family-wise exact F1 reported by Penic et al. (RiNALMo, Nature Communications 2025)
RINALMO_OFFICIAL_ARCHIVEII = {
    "5s": 0.8772,
    "srp": 0.6691,
    "RNaseP": 0.7833,
    "tRNA": 0.9303,
    "telomerase": 0.1173,
    "tmRNA": 0.7680,
    "16s": 0.7303,
    "23s": 0.8383,
    "grp1": 0.6391,
}


# ---------------------------------------------------------------------------
# IO & Statistical Helpers
# ---------------------------------------------------------------------------
def load_jsonl(path: Path) -> List[dict]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_pred_map(path: Path) -> Dict[str, dict]:
    if not path.exists():
        raise FileNotFoundError(f"Missing prediction JSONL: {path}")
    out: Dict[str, dict] = {}
    for row in load_jsonl(path):
        rid = str(row["id"])
        if "exact_precision" not in row and "predicted_pairs" in row and "reference_pairs" in row:
            ep, er, ef1 = pair_prf(row["reference_pairs"], row["predicted_pairs"])
            fp, fr, ff1 = flexible_prf(row["reference_pairs"], row["predicted_pairs"])
            row = {
                **row,
                "exact_precision": ep,
                "exact_recall": er,
                "exact_f1": ef1,
                "flexible_precision": fp,
                "flexible_recall": fr,
                "flexible_f1": ff1,
            }
        out[rid] = row
    return out


def macro_prf_from_map(pred_map: Mapping[str, dict], ids: Sequence[str] | None = None) -> dict:
    keys = list(ids) if ids is not None else list(pred_map.keys())
    rows = [pred_map[k] for k in keys]
    n = len(rows)
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "exact_precision": float(np.mean([r["exact_precision"] for r in rows])),
        "exact_recall": float(np.mean([r["exact_recall"] for r in rows])),
        "exact_f1": float(np.mean([r["exact_f1"] for r in rows])),
        "flexible_precision": float(np.mean([r.get("flexible_precision", r["exact_precision"]) for r in rows])),
        "flexible_recall": float(np.mean([r.get("flexible_recall", r["exact_recall"]) for r in rows])),
        "flexible_f1": float(np.mean([r["flexible_f1"] for r in rows])),
    }


def paired_bootstrap_test(
    a_vals: Sequence[float],
    b_vals: Sequence[float],
    *,
    n_boot: int = 10000,
    seed: int = 2027,
) -> dict:
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError(f"Paired array shape mismatch: {a.shape} vs {b.shape}")
    diff = a - b
    n = int(diff.size)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    mean_diff = float(diff.mean())
    se_boot = float(boot_means.std(ddof=1))
    ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))

    nz = diff[np.abs(diff) > 1e-12]
    if nz.size >= 10:
        try:
            p_wilcoxon = float(stats.wilcoxon(nz, alternative="two-sided").pvalue)
        except Exception:
            p_wilcoxon = 1.0
    elif nz.size > 0:
        wins = int(np.sum(nz > 0))
        p_wilcoxon = float(stats.binomtest(wins, int(nz.size), 0.5).pvalue)
    else:
        p_wilcoxon = 1.0

    corr = float(np.corrcoef(a, b)[0, 1]) if (n > 1 and np.std(a) > 0 and np.std(b) > 0) else 0.0
    sd_d = float(diff.std(ddof=1)) if n > 1 else 0.0
    return {
        "n": n,
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_diff": mean_diff,
        "paired_se": se_boot,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "p_wilcoxon": p_wilcoxon,
        "corr": corr,
        "cohens_dz": (mean_diff / sd_d) if sd_d > 1e-12 else 0.0,
        "wins": int(np.sum(diff > 1e-12)),
        "losses": int(np.sum(diff < -1e-12)),
    }


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    out = [1.0] * m
    running_max = 0.0
    for rank, (orig_i, p) in enumerate(indexed):
        adj = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, adj)
        out[orig_i] = running_max
    return out


def span_micro_from_map(pred_map: Mapping[str, dict], ids: Sequence[str]) -> Dict[str, float]:
    buckets = {"short_4_24": [0, 0, 0], "mid_25_99": [0, 0, 0], "long_100p": [0, 0, 0]}
    for rid in ids:
        row = pred_map[rid]
        ref_s = {(min(int(a), int(b)), max(int(a), int(b))) for a, b in row["reference_pairs"]}
        prd_s = {(min(int(a), int(b)), max(int(a), int(b))) for a, b in row["predicted_pairs"]}
        for a, b in ref_s:
            d = b - a
            k = "short_4_24" if d < 25 else ("mid_25_99" if d < 100 else "long_100p")
            buckets[k][1] += 1
            if (a, b) in prd_s:
                buckets[k][0] += 1
        for a, b in prd_s:
            d = b - a
            k = "short_4_24" if d < 25 else ("mid_25_99" if d < 100 else "long_100p")
            buckets[k][2] += 1
    res = {}
    for k, (tp, r_c, p_c) in buckets.items():
        pr = tp / p_c if p_c else 0.0
        rc = tp / r_c if r_c else 0.0
        res[k] = (2 * pr * rc / (pr + rc)) if (pr + rc) > 0 else 0.0
    return res


def fmt(val: float | None, digits: int = 4) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "—"
    return f"{val:.{digits}f}"


def fmt_ci_pp(b: Mapping[str, Any]) -> str:
    return f"{100*b['mean_diff']:+.2f} [{100*b['ci95_lo']:+.2f}, {100*b['ci95_hi']:+.2f}]"


def write_table_multi(rows: Sequence[dict], stem: str, title: str, dirs: Sequence[Path]) -> None:
    if not rows:
        return
    cols = list(rows[0].keys())
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
        with (d / f"{stem}.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=cols)
            writer.writeheader()
            writer.writerows(rows)
        md = [
            f"### {title}\n",
            "| " + " | ".join(cols) + " |",
            "| " + " | ".join(["---"] * len(cols)) + " |",
        ]
        for r in rows:
            md.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
        (d / f"{stem}.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def style_setup() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.24,
        "grid.linestyle": "--",
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })


def save_fig_multi(fig, filename: str, dirs: Sequence[Path]) -> None:
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / filename, bbox_inches="tight", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def run_full_analysis(
    datasets_dir: Path,
    e2e_runs_dir: Path,
    baseline_cache_dir: Path,
    out_jsons: Sequence[Path],
    table_dirs: Sequence[Path],
    fig_dirs: Sequence[Path],
) -> dict:
    style_setup()

    arch_ids_by_fam: Dict[str, List[str]] = {}
    arch_all_ids: List[str] = []
    arch_len_by_id: Dict[str, int] = {}
    for f_key, _ in FAMILIES:
        recs = load_jsonl(datasets_dir / "archiveii" / f_key / "test.jsonl.gz")
        ids = [str(r["id"]) for r in recs]
        arch_ids_by_fam[f_key] = ids
        arch_all_ids.extend(ids)
        for r in recs:
            arch_len_by_id[str(r["id"])] = int(r["length"])

    ts0_recs = load_jsonl(datasets_dir / "official_bprna_test.jsonl.gz")
    new_recs = load_jsonl(datasets_dir / "official_bprna_bprna_new.jsonl.gz")
    rfc_recs = load_jsonl(datasets_dir / "rfc_cd_strict.jsonl.gz")
    ts0_ids = [str(r["id"]) for r in ts0_recs]
    new_ids = [str(r["id"]) for r in new_recs]
    rfc_ids = [str(r["id"]) for r in rfc_recs]

    sim_to_tr0: Dict[str, float] = json.loads(
        (baseline_cache_dir / "sim_to_tr0.json").read_text(encoding="utf-8")
    )
    vienna_summary = json.loads(
        (baseline_cache_dir / "vienna" / "vienna_full_summary.json").read_text(encoding="utf-8")
    )

    vienna_maps: Dict[Tuple[str, str], Dict[str, dict]] = {}
    for sp in ("ArchiveII", "TS0", "bpRNA-new", "RFC-CD"):
        for v in ("mfe", "mea", "centroid", "bpp_greedy", "bpp_nolp", "bpp_dp"):
            vienna_maps[(sp, v)] = load_pred_map(
                baseline_cache_dir / "vienna" / f"predictions_{sp}_{v}.jsonl"
            )

    mx_maps = {
        sp: load_pred_map(baseline_cache_dir / "mxfold2" / f"predictions_mxfold2_{sp}.jsonl")
        for sp in ("ArchiveII", "TS0", "bpRNA-new", "RFC-CD")
    }

    # Published neural baselines only: RiNALMo Official-Head + Seq-Only Wide2D control
    pub_models = {}
    for mtag in ("tr0_officialhead_s17", "tr0_seq_s17"):
        mdir = baseline_cache_dir / "models_650m" / mtag
        pub_models[mtag] = {
            "diag": json.loads((mdir / "diagnostics_summary.json").read_text(encoding="utf-8")),
            "maps": {sp: load_pred_map(mdir / f"predictions_{sp}.jsonl") for sp in ("TS0", "bpRNA-new", "RFC-CD")},
        }

    # Load all C2TF end-to-end 650M ArchiveII 9-fold runs
    c2tf_arch_soup_maps: Dict[str, dict] = {}
    c2tf_arch_best_maps: Dict[str, dict] = {}
    c2tf_arch_diags: Dict[str, dict] = {}
    for f_key, _ in FAMILIES:
        rdir = e2e_runs_dir / f"c2tf_arch_{f_key}_s17"
        c2tf_arch_diags[f_key] = json.loads((rdir / "icml2027_diagnostics.json").read_text(encoding="utf-8"))
        c2tf_arch_soup_maps.update(load_pred_map(rdir / "eval_soup" / f"predictions_{f_key}.jsonl"))
        c2tf_arch_best_maps.update(load_pred_map(rdir / f"predictions_{f_key}.jsonl"))

    # Load C2TF bpRNA flagship + controlled 650M ablations
    bprna_variants = [
        ("bprna_c2tf_full_soup_s17", "C2TF 650M (Weight Soup, Full)"),
        ("bprna_c2tf_full_s17", "w/o Weight Soup (Single-Best)"),
        ("bprna_c2tf_wo_s0dropout_s17", "w/o S0-Dropout (p_drop = 0.0)"),
        ("bprna_c2tf_wo_convex_gate_s17", "w/o ConvexGate (Additive Residual)"),
        ("bprna_c2tf_wo_logdist_entropy_s17", "w/o LogDist & Entropy (RelDist+Mask)"),
        ("bprna_c2tf_zerobpp_s17", "C2TF Zero-BPP (Matched Control)"),
    ]
    bprna_e2e: Dict[str, dict] = {}
    for rname, label in bprna_variants:
        if rname == "bprna_c2tf_full_soup_s17":
            rdir = e2e_runs_dir / "bprna_c2tf_full_s17"
            diag_p = rdir / "icml2027_diagnostics_soup.json"
            diag = json.loads((diag_p if diag_p.exists() else (rdir / "icml2027_diagnostics.json")).read_text(encoding="utf-8"))
            met = json.loads((rdir / "metrics.json").read_text(encoding="utf-8"))
            soup_lock_p = rdir / "soup_selection_lock.json"
            if soup_lock_p.exists():
                slock = json.loads(soup_lock_p.read_text(encoding="utf-8"))
                met = {**met, "best_score": slock.get("select_score", met.get("best_score"))}
            maps = {
                sp: load_pred_map(rdir / "eval_soup" / f"predictions_{sp}.jsonl")
                for sp in ("TS0", "bpRNA-new", "RFC-CD")
            }
        else:
            rdir = e2e_runs_dir / rname
            diag = json.loads((rdir / "icml2027_diagnostics.json").read_text(encoding="utf-8"))
            met = json.loads((rdir / "metrics.json").read_text(encoding="utf-8"))
            maps = {
                sp: load_pred_map(rdir / f"predictions_{sp}.jsonl")
                for sp in ("TS0", "bpRNA-new", "RFC-CD")
            }
        bprna_e2e[rname] = {"label": label, "diag": diag, "metrics": met, "maps": maps}

    # =========================================================================
    # TABLE 1: ArchiveII 9-Fold Main Benchmark (Published Baselines vs C2TF)
    # =========================================================================
    t1_rows = []
    arch_fam_pvals_mx = []
    arch_fam_pvals_cent = []
    arch_per_fam_summary = {}

    for f_key, f_label in FAMILIES:
        f_ids = arch_ids_by_fam[f_key]
        m_mfe = macro_prf_from_map(vienna_maps[("ArchiveII", "mfe")], f_ids)
        m_cent = macro_prf_from_map(vienna_maps[("ArchiveII", "centroid")], f_ids)
        m_mx = macro_prf_from_map(mx_maps["ArchiveII"], f_ids)
        m_c2_soup = macro_prf_from_map(c2tf_arch_soup_maps, f_ids)
        m_c2_best = macro_prf_from_map(c2tf_arch_best_maps, f_ids)

        arr_c2 = [c2tf_arch_soup_maps[i]["exact_f1"] for i in f_ids]
        arr_mx = [mx_maps["ArchiveII"][i]["exact_f1"] for i in f_ids]
        arr_cent = [vienna_maps[("ArchiveII", "centroid")][i]["exact_f1"] for i in f_ids]
        b_mx = paired_bootstrap_test(arr_c2, arr_mx, n_boot=10000, seed=2028)
        b_cent = paired_bootstrap_test(arr_c2, arr_cent, n_boot=10000, seed=2029)
        arch_fam_pvals_mx.append(b_mx["p_wilcoxon"])
        arch_fam_pvals_cent.append(b_cent["p_wilcoxon"])

        pc = c2tf_arch_diags[f_key]["prior_calibration"]
        d_vs_rin_pp = 100.0 * (m_c2_soup["exact_f1"] - RINALMO_OFFICIAL_ARCHIVEII[f_key])
        arch_per_fam_summary[f_key] = {
            "label": f_label,
            "n": len(f_ids),
            "vienna_mfe": m_mfe,
            "vienna_centroid": m_cent,
            "mxfold2": m_mx,
            "rinalmo_official_exact_f1": RINALMO_OFFICIAL_ARCHIVEII[f_key],
            "c2tf_soup_sdpa": m_c2_soup,
            "c2tf_best_sdpa": m_c2_best,
            "threshold": c2tf_arch_diags[f_key]["threshold"],
            "prior_scale": pc["prior_scale"],
            "prior_bias": pc["prior_bias"],
            "dF1_vs_rinalmo_pp": d_vs_rin_pp,
            "boot_vs_mxfold2": b_mx,
            "boot_vs_centroid": b_cent,
        }

    holm_arch_mx = holm_bonferroni(arch_fam_pvals_mx)
    holm_arch_cent = holm_bonferroni(arch_fam_pvals_cent)
    for idx, (f_key, f_label) in enumerate(FAMILIES):
        s = arch_per_fam_summary[f_key]
        s["boot_vs_mxfold2"]["p_holm"] = holm_arch_mx[idx]
        s["boot_vs_centroid"]["p_holm"] = holm_arch_cent[idx]
        t1_rows.append({
            "Family": f_label,
            "n": s["n"],
            "Vienna_MFE": fmt(s["vienna_mfe"]["exact_f1"]),
            "Vienna_Cent": fmt(s["vienna_centroid"]["exact_f1"]),
            "MXfold2": fmt(s["mxfold2"]["exact_f1"]),
            "RiNALMo_Official": fmt(s["rinalmo_official_exact_f1"]),
            "C2TF_Best_ExF1": fmt(s["c2tf_best_sdpa"]["exact_f1"]),
            "C2TF_Soup_ExF1": fmt(s["c2tf_soup_sdpa"]["exact_f1"]),
            "C2TF_Soup_FlexF1": fmt(s["c2tf_soup_sdpa"]["flexible_f1"]),
            "C2TF_Prec": fmt(s["c2tf_soup_sdpa"]["exact_precision"]),
            "C2TF_Rec": fmt(s["c2tf_soup_sdpa"]["exact_recall"]),
            "Thr": f"{s['threshold']:.2f}",
            "Prior_Scale_Bias": f"{s['prior_scale']:.3f} / {s['prior_bias']:+.3f}",
            "dF1_vs_MXfold2_pp": fmt_ci_pp(s["boot_vs_mxfold2"]),
            "Holm_p_vs_MX": f"{holm_arch_mx[idx]:.2e}",
            "dF1_vs_RiNALMo_pp": f"{s['dF1_vs_rinalmo_pp']:+.2f}",
        })

    def fam_macro_key(getter) -> float:
        return float(np.mean([getter(arch_per_fam_summary[fk]) for fk, _ in FAMILIES]))

    pooled_boot_arch_mx = paired_bootstrap_test(
        [c2tf_arch_soup_maps[i]["exact_f1"] for i in arch_all_ids],
        [mx_maps["ArchiveII"][i]["exact_f1"] for i in arch_all_ids],
        n_boot=10000,
        seed=2030,
    )
    pooled_boot_arch_cent = paired_bootstrap_test(
        [c2tf_arch_soup_maps[i]["exact_f1"] for i in arch_all_ids],
        [vienna_maps[("ArchiveII", "centroid")][i]["exact_f1"] for i in arch_all_ids],
        n_boot=10000,
        seed=2031,
    )
    arch_macro = {
        "vienna_mfe_exact": fam_macro_key(lambda d: d["vienna_mfe"]["exact_f1"]),
        "vienna_centroid_exact": fam_macro_key(lambda d: d["vienna_centroid"]["exact_f1"]),
        "mxfold2_exact": fam_macro_key(lambda d: d["mxfold2"]["exact_f1"]),
        "rinalmo_official_exact": fam_macro_key(lambda d: d["rinalmo_official_exact_f1"]),
        "c2tf_best_exact": fam_macro_key(lambda d: d["c2tf_best_sdpa"]["exact_f1"]),
        "c2tf_soup_exact": fam_macro_key(lambda d: d["c2tf_soup_sdpa"]["exact_f1"]),
        "c2tf_soup_flex": fam_macro_key(lambda d: d["c2tf_soup_sdpa"]["flexible_f1"]),
        "c2tf_soup_prec": fam_macro_key(lambda d: d["c2tf_soup_sdpa"]["exact_precision"]),
        "c2tf_soup_rec": fam_macro_key(lambda d: d["c2tf_soup_sdpa"]["exact_recall"]),
        "pooled_3865_c2tf": macro_prf_from_map(c2tf_arch_soup_maps, arch_all_ids),
        "pooled_boot_vs_mxfold2": pooled_boot_arch_mx,
        "pooled_boot_vs_centroid": pooled_boot_arch_cent,
    }
    t1_rows.append({
        "Family": "9-Fold Macro",
        "n": 3865,
        "Vienna_MFE": fmt(arch_macro["vienna_mfe_exact"]),
        "Vienna_Cent": fmt(arch_macro["vienna_centroid_exact"]),
        "MXfold2": fmt(arch_macro["mxfold2_exact"]),
        "RiNALMo_Official": fmt(arch_macro["rinalmo_official_exact"]),
        "C2TF_Best_ExF1": fmt(arch_macro["c2tf_best_exact"]),
        "C2TF_Soup_ExF1": fmt(arch_macro["c2tf_soup_exact"]),
        "C2TF_Soup_FlexF1": fmt(arch_macro["c2tf_soup_flex"]),
        "C2TF_Prec": fmt(arch_macro["c2tf_soup_prec"]),
        "C2TF_Rec": fmt(arch_macro["c2tf_soup_rec"]),
        "Thr": "per-fold",
        "Prior_Scale_Bias": "1.009–1.037",
        "dF1_vs_MXfold2_pp": f"{100*(arch_macro['c2tf_soup_exact'] - arch_macro['mxfold2_exact']):+.2f} (FamMacro)",
        "Holm_p_vs_MX": f"{pooled_boot_arch_mx['p_wilcoxon']:.2e} (pooled)",
        "dF1_vs_RiNALMo_pp": f"{100*(arch_macro['c2tf_soup_exact'] - arch_macro['rinalmo_official_exact']):+.2f}",
    })
    write_table_multi(
        t1_rows,
        "table1_archiveii_main_benchmark",
        "Table 1: ArchiveII 9-Fold Leave-One-Family-Out Benchmark (C2TF 650M vs. Published Physics, MXfold2, and RiNALMo, seed=17)",
        table_dirs,
    )

    # =========================================================================
    # TABLE 2: Full-Cohort Multi-Benchmark Comparison (Published Baselines Only)
    # =========================================================================
    c2tf_flag = bprna_e2e["bprna_c2tf_full_soup_s17"]["maps"]
    c2tf_single_maps = bprna_e2e["bprna_c2tf_full_s17"]["maps"]
    benchmark_models = [
        ("ViennaRNA MFE", lambda sp: vienna_maps[(sp, "mfe")], vienna_maps[("ArchiveII", "mfe")]),
        ("ViennaRNA MEA", lambda sp: vienna_maps[(sp, "mea")], vienna_maps[("ArchiveII", "mea")]),
        ("ViennaRNA Centroid", lambda sp: vienna_maps[(sp, "centroid")], vienna_maps[("ArchiveII", "centroid")]),
        ("ViennaRNA BPP-Greedy", lambda sp: vienna_maps[(sp, "bpp_greedy")], vienna_maps[("ArchiveII", "bpp_greedy")]),
        ("ViennaRNA BPP-noLP", lambda sp: vienna_maps[(sp, "bpp_nolp")], vienna_maps[("ArchiveII", "bpp_nolp")]),
        ("MXfold2 (MixC)", lambda sp: mx_maps[sp], mx_maps["ArchiveII"]),
        ("RiNALMo 650M Official-Head (s17)", lambda sp: pub_models["tr0_officialhead_s17"]["maps"][sp], None),
        ("RiNALMo 650M Seq-Only Wide2D (s17)", lambda sp: pub_models["tr0_seq_s17"]["maps"][sp], None),
        ("C2TF 650M Single-Best (Ours, s17)", lambda sp: c2tf_single_maps[sp], c2tf_arch_best_maps),
        ("C2TF 650M Weight Soup (Ours, s17)", lambda sp: c2tf_flag[sp], c2tf_arch_soup_maps),
    ]
    t2_rows = []
    multi_bench_json = {}
    for m_name, bprna_getter, arch_map_opt in benchmark_models:
        m_ts0 = macro_prf_from_map(bprna_getter("TS0"), ts0_ids)
        m_new = macro_prf_from_map(bprna_getter("bpRNA-new"), new_ids)
        m_rfc = macro_prf_from_map(bprna_getter("RFC-CD"), rfc_ids)
        if arch_map_opt is not None:
            arch_fam_ex = float(np.mean([macro_prf_from_map(arch_map_opt, arch_ids_by_fam[fk])["exact_f1"] for fk, _ in FAMILIES]))
            arch_fam_fl = float(np.mean([macro_prf_from_map(arch_map_opt, arch_ids_by_fam[fk])["flexible_f1"] for fk, _ in FAMILIES]))
        elif "Official-Head" in m_name:
            arch_fam_ex = arch_macro["rinalmo_official_exact"]
            arch_fam_fl = None
        else:
            arch_fam_ex, arch_fam_fl = None, None

        multi_bench_json[m_name] = {
            "TS0": m_ts0,
            "bpRNA-new": m_new,
            "RFC-CD": m_rfc,
            "ArchiveII_FamMacro_ExactF1": arch_fam_ex,
            "ArchiveII_FamMacro_FlexF1": arch_fam_fl,
        }
        t2_rows.append({
            "Model": m_name,
            "Arch_9Fold_ExF1": fmt(arch_fam_ex),
            "Arch_9Fold_FlexF1": fmt(arch_fam_fl),
            "TS0_ExF1": fmt(m_ts0["exact_f1"]),
            "TS0_FlexF1": fmt(m_ts0["flexible_f1"]),
            "TS0_P_R": f"{m_ts0['exact_precision']:.3f}/{m_ts0['exact_recall']:.3f}",
            "bpRNAnew_ExF1": fmt(m_new["exact_f1"]),
            "bpRNAnew_FlexF1": fmt(m_new["flexible_f1"]),
            "bpRNAnew_P_R": f"{m_new['exact_precision']:.3f}/{m_new['exact_recall']:.3f}",
            "RFCCD_ExF1": fmt(m_rfc["exact_f1"]),
            "RFCCD_FlexF1": fmt(m_rfc["flexible_f1"]),
            "RFCCD_P_R": f"{m_rfc['exact_precision']:.3f}/{m_rfc['exact_recall']:.3f}",
        })
    write_table_multi(
        t2_rows,
        "table2_multi_benchmark_comparison",
        "Table 2: Full-Cohort Benchmark Comparison Across ArchiveII (n=3,865), bpRNA TS0 (n=1,305), bpRNA-new (n=5,401), and RFC-CD (n=110)",
        table_dirs,
    )

    # =========================================================================
    # TABLE 3: Controlled 650M End-to-End Ablation Matrix (C2TF + RiNALMo)
    # =========================================================================
    t3_rows = []
    ablation_json = {}
    ref_ts0_c2 = [c2tf_flag["TS0"][i]["exact_f1"] for i in ts0_ids]
    ref_new_c2 = [c2tf_flag["bpRNA-new"][i]["exact_f1"] for i in new_ids]
    ref_rfc_c2 = [c2tf_flag["RFC-CD"][i]["exact_f1"] for i in rfc_ids]

    ab_compare_list = [
        (rname, bprna_e2e[rname]["label"], bprna_e2e[rname]["maps"], bprna_e2e[rname]["diag"], bprna_e2e[rname]["metrics"])
        for rname, _ in bprna_variants
    ] + [
        ("tr0_seq_s17", "RiNALMo 650M + Wide2D (Seq-Only)", pub_models["tr0_seq_s17"]["maps"], pub_models["tr0_seq_s17"]["diag"], None),
        ("tr0_officialhead_s17", "RiNALMo 650M Official-Head (Published)", pub_models["tr0_officialhead_s17"]["maps"], pub_models["tr0_officialhead_s17"]["diag"], None),
    ]

    p_new_list, p_rfc_list, p_ts0_list = [], [], []
    ab_temp = []
    for idx, (rkey, lbl, mps, dg, met_opt) in enumerate(ab_compare_list):
        s_ts0 = macro_prf_from_map(mps["TS0"], ts0_ids)
        s_new = macro_prf_from_map(mps["bpRNA-new"], new_ids)
        s_rfc = macro_prf_from_map(mps["RFC-CD"], rfc_ids)
        b_ts0 = paired_bootstrap_test(ref_ts0_c2, [mps["TS0"][i]["exact_f1"] for i in ts0_ids], n_boot=10000, seed=3100 + idx)
        b_new = paired_bootstrap_test(ref_new_c2, [mps["bpRNA-new"][i]["exact_f1"] for i in new_ids], n_boot=10000, seed=3200 + idx)
        b_rfc = paired_bootstrap_test(ref_rfc_c2, [mps["RFC-CD"][i]["exact_f1"] for i in rfc_ids], n_boot=10000, seed=3300 + idx)
        if rkey != "bprna_c2tf_full_soup_s17":
            p_ts0_list.append(b_ts0["p_wilcoxon"])
            p_new_list.append(b_new["p_wilcoxon"])
            p_rfc_list.append(b_rfc["p_wilcoxon"])
        ab_temp.append((rkey, lbl, s_ts0, s_new, s_rfc, b_ts0, b_new, b_rfc, dg, met_opt))

    h_ts0 = holm_bonferroni(p_ts0_list)
    h_new = holm_bonferroni(p_new_list)
    h_rfc = holm_bonferroni(p_rfc_list)
    h_ptr = 0
    for rkey, lbl, s_ts0, s_new, s_rfc, b_ts0, b_new, b_rfc, dg, met_opt in ab_temp:
        if rkey == "bprna_c2tf_full_soup_s17":
            pt, pn, pr = None, None, None
        else:
            pt, pn, pr = h_ts0[h_ptr], h_new[h_ptr], h_rfc[h_ptr]
            h_ptr += 1
        pc = dg.get("prior_calibration") or {}
        ps_str = f"{pc['prior_scale']:.3f}/{pc['prior_bias']:+.3f}" if pc.get("prior_scale") is not None else "—"
        vl0_sc = met_opt["best_score"] if met_opt else None
        ablation_json[rkey] = {
            "label": lbl,
            "threshold": dg["threshold"],
            "vl0_best_score": vl0_sc,
            "prior_calibration": pc,
            "TS0": s_ts0,
            "bpRNA-new": s_new,
            "RFC-CD": s_rfc,
            "c2tf_minus_variant_TS0": {**b_ts0, "p_holm": pt},
            "c2tf_minus_variant_new": {**b_new, "p_holm": pn},
            "c2tf_minus_variant_rfccd": {**b_rfc, "p_holm": pr},
        }
        t3_rows.append({
            "Variant": lbl,
            "VL0_OffFlex": fmt(vl0_sc),
            "Thr": f"{dg['threshold']:.2f}",
            "Prior_Scale_Bias": ps_str,
            "TS0_ExF1": fmt(s_ts0["exact_f1"]),
            "TS0_FlexF1": fmt(s_ts0["flexible_f1"]),
            "bpRNAnew_ExF1": fmt(s_new["exact_f1"]),
            "bpRNAnew_FlexF1": fmt(s_new["flexible_f1"]),
            "C2TF_Gain_new_pp": "Ref" if pt is None else fmt_ci_pp(b_new),
            "Holm_p_new": "—" if pn is None else f"{pn:.2e}",
            "RFCCD_ExF1": fmt(s_rfc["exact_f1"]),
            "RFCCD_FlexF1": fmt(s_rfc["flexible_f1"]),
            "C2TF_Gain_RFCCD_pp": "Ref" if pr is None else fmt_ci_pp(b_rfc),
            "Holm_p_RFCCD": "—" if pr is None else f"{pr:.2e}",
        })
    write_table_multi(
        t3_rows,
        "table3_c2tf_controlled_ablations",
        "Table 3: Controlled 650M End-to-End C2TF Ablation Matrix on TR0 -> VL0 -> TS0 (1,305) / bpRNA-new (5,401) / RFC-CD (110) (seed=17)",
        table_dirs,
    )

    # =========================================================================
    # TABLE 4: Calibration (ECE/Brier/AUPRC) & 5-Point Stress Test
    # =========================================================================
    arch_c2_stress = {
        sh: float(np.mean([c2tf_arch_diags[fk]["splits"][fk]["stress_curve"][sh]["rna_macro_exact_f1"] for fk, _ in FAMILIES]))
        for sh in ("0.0", "-1.5", "-3.0", "-5.0", "-8.0")
    }
    arch_c2_cal = {
        k: float(np.mean([c2tf_arch_diags[fk]["splits"][fk]["calibration"]["final_logits"][k] for fk, _ in FAMILIES]))
        for k in ("ece", "brier", "auprc")
    }
    telo_add_diag = json.loads((e2e_runs_dir / "c2tf_arch_telomerase_wo_convex_gate_s17" / "icml2027_diagnostics.json").read_text(encoding="utf-8"))["splits"]["telomerase"]
    telo_c2_diag = c2tf_arch_diags["telomerase"]["splits"]["telomerase"]

    t4_rows = [
        {
            "Benchmark": "ArchiveII 9-Fold Macro (n=3,865)",
            "Model": "ViennaRNA BPP / Centroid",
            "ECE": fmt(vienna_summary["ArchiveII"]["bpp_calibration"]["ece"]),
            "Brier": fmt(vienna_summary["ArchiveII"]["bpp_calibration"]["brier"], 5),
            "AUPRC": fmt(vienna_summary["ArchiveII"]["bpp_calibration"]["auprc"]),
            "Shift_0.0": fmt(arch_macro["vienna_centroid_exact"]),
            "Shift_-1.5": fmt(arch_macro["vienna_centroid_exact"]),
            "Shift_-3.0": fmt(arch_macro["vienna_centroid_exact"]),
            "Shift_-5.0": fmt(arch_macro["vienna_centroid_exact"]),
            "Shift_-8.0": fmt(arch_macro["vienna_centroid_exact"]),
        },
        {
            "Benchmark": "ArchiveII 9-Fold Macro (n=3,865)",
            "Model": "C2TF 650M Weight Soup (Ours)",
            "ECE": fmt(arch_c2_cal["ece"]),
            "Brier": fmt(arch_c2_cal["brier"], 5),
            "AUPRC": fmt(arch_c2_cal["auprc"]),
            "Shift_0.0": fmt(arch_c2_stress["0.0"]),
            "Shift_-1.5": fmt(arch_c2_stress["-1.5"]),
            "Shift_-3.0": fmt(arch_c2_stress["-3.0"]),
            "Shift_-5.0": fmt(arch_c2_stress["-5.0"]),
            "Shift_-8.0": fmt(arch_c2_stress["-8.0"]),
        },
        {
            "Benchmark": "ArchiveII Telomerase (OOD, n=35)",
            "Model": "w/o ConvexGate (Additive Residual)",
            "ECE": fmt(telo_add_diag["calibration"]["final_logits"]["ece"]),
            "Brier": fmt(telo_add_diag["calibration"]["final_logits"]["brier"], 5),
            "AUPRC": fmt(telo_add_diag["calibration"]["final_logits"]["auprc"]),
            "Shift_0.0": fmt(telo_add_diag["stress_curve"]["0.0"]["rna_macro_exact_f1"]),
            "Shift_-1.5": fmt(telo_add_diag["stress_curve"]["-1.5"]["rna_macro_exact_f1"]),
            "Shift_-3.0": fmt(telo_add_diag["stress_curve"]["-3.0"]["rna_macro_exact_f1"]),
            "Shift_-5.0": fmt(telo_add_diag["stress_curve"]["-5.0"]["rna_macro_exact_f1"]),
            "Shift_-8.0": fmt(telo_add_diag["stress_curve"]["-8.0"]["rna_macro_exact_f1"]),
        },
        {
            "Benchmark": "ArchiveII Telomerase (OOD, n=35)",
            "Model": "C2TF 650M Weight Soup (Ours)",
            "ECE": fmt(telo_c2_diag["calibration"]["final_logits"]["ece"]),
            "Brier": fmt(telo_c2_diag["calibration"]["final_logits"]["brier"], 5),
            "AUPRC": fmt(telo_c2_diag["calibration"]["final_logits"]["auprc"]),
            "Shift_0.0": fmt(telo_c2_diag["stress_curve"]["0.0"]["rna_macro_exact_f1"]),
            "Shift_-1.5": fmt(telo_c2_diag["stress_curve"]["-1.5"]["rna_macro_exact_f1"]),
            "Shift_-3.0": fmt(telo_c2_diag["stress_curve"]["-3.0"]["rna_macro_exact_f1"]),
            "Shift_-5.0": fmt(telo_c2_diag["stress_curve"]["-5.0"]["rna_macro_exact_f1"]),
            "Shift_-8.0": fmt(telo_c2_diag["stress_curve"]["-8.0"]["rna_macro_exact_f1"]),
        },
    ]

    for sp_name, sp_label in [("TS0", "bpRNA TS0 (n=1,305)"), ("bpRNA-new", "bpRNA-new OOD (n=5,401)"), ("RFC-CD", "RFC-CD Strict (n=110)")]:
        vc = vienna_summary[sp_name]["bpp_calibration"]
        vc_f1 = vienna_summary[sp_name]["variants"]["centroid"]["rna_macro_exact_f1"]
        t4_rows.append({
            "Benchmark": sp_label,
            "Model": "ViennaRNA BPP / Centroid",
            "ECE": fmt(vc["ece"]),
            "Brier": fmt(vc["brier"], 5),
            "AUPRC": fmt(vc["auprc"]),
            "Shift_0.0": fmt(vc_f1),
            "Shift_-1.5": fmt(vc_f1),
            "Shift_-3.0": fmt(vc_f1),
            "Shift_-5.0": fmt(vc_f1),
            "Shift_-8.0": fmt(vc_f1),
        })
        hd = pub_models["tr0_officialhead_s17"]["diag"]["splits"][sp_name]
        hc = hd["calibration"]["final_logits"]
        hs = hd["stress_curve"]
        t4_rows.append({
            "Benchmark": sp_label,
            "Model": "RiNALMo 650M Official-Head",
            "ECE": fmt(hc["ece"]),
            "Brier": fmt(hc["brier"], 5),
            "AUPRC": fmt(hc["auprc"]),
            "Shift_0.0": fmt(hs["0.0"]["rna_macro_exact_f1"]),
            "Shift_-1.5": fmt(hs["-1.5"]["rna_macro_exact_f1"]),
            "Shift_-3.0": fmt(hs["-3.0"]["rna_macro_exact_f1"]),
            "Shift_-5.0": fmt(hs["-5.0"]["rna_macro_exact_f1"]),
            "Shift_-8.0": fmt(hs["-8.0"]["rna_macro_exact_f1"]),
        })
        for rname, rlbl in bprna_variants:
            ed = bprna_e2e[rname]["diag"]["splits"][sp_name]
            ec = ed["calibration"]["final_logits"]
            es = ed["stress_curve"]
            t4_rows.append({
                "Benchmark": sp_label,
                "Model": rlbl,
                "ECE": fmt(ec["ece"]),
                "Brier": fmt(ec["brier"], 5),
                "AUPRC": fmt(ec["auprc"]),
                "Shift_0.0": fmt(es["0.0"]["rna_macro_exact_f1"]),
                "Shift_-1.5": fmt(es["-1.5"]["rna_macro_exact_f1"]),
                "Shift_-3.0": fmt(es["-3.0"]["rna_macro_exact_f1"]),
                "Shift_-5.0": fmt(es["-5.0"]["rna_macro_exact_f1"]),
                "Shift_-8.0": fmt(es["-8.0"]["rna_macro_exact_f1"]),
            })
    write_table_multi(
        t4_rows,
        "table4_calibration_and_stress_test",
        "Table 4: Probability Calibration (ECE, Brier, AUPRC) & 5-Point Negative-Logit Suppression Stress Test (ΔS0 in {0, -1.5, -3, -5, -8})",
        table_dirs,
    )

    # =========================================================================
    # TABLE 5: Decoders (Greedy vs noLP vs Exact DP) & Pseudoknot Analysis
    # =========================================================================
    t5_rows = []
    arch_c2_g = float(np.mean([c2tf_arch_diags[fk]["splits"][fk]["decoders"]["greedy"]["rna_macro_exact_f1"] for fk, _ in FAMILIES]))
    arch_c2_nl = float(np.mean([c2tf_arch_diags[fk]["splits"][fk]["decoders"]["greedy_nolp"]["rna_macro_exact_f1"] for fk, _ in FAMILIES]))
    arch_c2_dp = float(np.mean([c2tf_arch_diags[fk]["splits"][fk]["decoders"]["nussinov_dp"]["rna_macro_exact_f1"] for fk, _ in FAMILIES]))

    def arch_crossing_stats(pmap: Mapping[str, dict]) -> Tuple[float, float]:
        ctp, cref, nn_cnt = 0, 0, 0
        for rid in arch_all_ids:
            row = pmap[rid]
            ref_s = {(min(int(a), int(b)), max(int(a), int(b))) for a, b in row["reference_pairs"]}
            prd_s = {(min(int(a), int(b)), max(int(a), int(b))) for a, b in row["predicted_pairs"]}
            _, c_r = split_crossing_pairs(ref_s)
            _, c_p = split_crossing_pairs(prd_s)
            if c_p:
                nn_cnt += 1
            if c_r:
                cref += len(c_r)
                ctp += len(set(c_r) & prd_s)
        return (ctp / cref if cref else 0.0), (nn_cnt / len(arch_all_ids))

    c2_arch_crec, c2_arch_nn = arch_crossing_stats(c2tf_arch_soup_maps)
    mx_arch_crec, mx_arch_nn = arch_crossing_stats(mx_maps["ArchiveII"])
    cent_arch_crec, cent_arch_nn = arch_crossing_stats(vienna_maps[("ArchiveII", "centroid")])

    t5_rows.extend([
        {
            "Cohort": "ArchiveII 9-Fold (n=3,865)",
            "Model": "ViennaRNA BPP / Centroid",
            "Greedy_ExF1": fmt(fam_macro_key(lambda d: macro_prf_from_map(vienna_maps[("ArchiveII", "bpp_greedy")], arch_ids_by_fam[next(k for k, v in FAMILIES if v == d["label"])])["exact_f1"])),
            "noLP_ExF1": fmt(fam_macro_key(lambda d: macro_prf_from_map(vienna_maps[("ArchiveII", "bpp_nolp")], arch_ids_by_fam[next(k for k, v in FAMILIES if v == d["label"])])["exact_f1"])),
            "ExactDP_ExF1": fmt(fam_macro_key(lambda d: macro_prf_from_map(vienna_maps[("ArchiveII", "bpp_dp")], arch_ids_by_fam[next(k for k, v in FAMILIES if v == d["label"])])["exact_f1"])),
            "Crossing_Pair_Recall": fmt(cent_arch_crec),
            "NonNested_Pred_Rate": fmt(cent_arch_nn),
        },
        {
            "Cohort": "ArchiveII 9-Fold (n=3,865)",
            "Model": "MXfold2 (Nested DP)",
            "Greedy_ExF1": "—",
            "noLP_ExF1": "—",
            "ExactDP_ExF1": fmt(arch_macro["mxfold2_exact"]),
            "Crossing_Pair_Recall": fmt(mx_arch_crec),
            "NonNested_Pred_Rate": fmt(mx_arch_nn),
        },
        {
            "Cohort": "ArchiveII 9-Fold (n=3,865)",
            "Model": "C2TF 650M Weight Soup (Ours)",
            "Greedy_ExF1": fmt(arch_c2_g),
            "noLP_ExF1": fmt(arch_c2_nl),
            "ExactDP_ExF1": fmt(arch_c2_dp),
            "Crossing_Pair_Recall": fmt(c2_arch_crec),
            "NonNested_Pred_Rate": fmt(c2_arch_nn),
        },
    ])

    tm_d = c2tf_arch_diags["tmRNA"]["splits"]["tmRNA"]
    t5_rows.append({
        "Cohort": "ArchiveII tmRNA PK Fold (n=462)",
        "Model": "C2TF 650M Weight Soup (Ours)",
        "Greedy_ExF1": fmt(tm_d["decoders"]["greedy"]["rna_macro_exact_f1"]),
        "noLP_ExF1": fmt(tm_d["decoders"]["greedy_nolp"]["rna_macro_exact_f1"]),
        "ExactDP_ExF1": fmt(tm_d["decoders"]["nussinov_dp"]["rna_macro_exact_f1"]),
        "Crossing_Pair_Recall": fmt(tm_d["pseudoknot"]["crossing_pair_recall"]),
        "NonNested_Pred_Rate": fmt(tm_d["pseudoknot"]["pred_non_nested_rate_greedy"]),
    })

    for sp_name, sp_lbl in [("TS0", "bpRNA TS0 (n=1,305)"), ("bpRNA-new", "bpRNA-new (n=5,401)"), ("RFC-CD", "RFC-CD (n=110)")]:
        for rname, rlbl in [
            ("bprna_c2tf_full_soup_s17", "C2TF 650M Weight Soup (Ours)"),
            ("bprna_c2tf_full_s17", "w/o Weight Soup (Single-Best)"),
            ("bprna_c2tf_wo_convex_gate_s17", "w/o ConvexGate (Additive Residual)"),
        ]:
            ed = bprna_e2e[rname]["diag"]["splits"][sp_name]
            t5_rows.append({
                "Cohort": sp_lbl,
                "Model": rlbl,
                "Greedy_ExF1": fmt(ed["decoders"]["greedy"]["rna_macro_exact_f1"]),
                "noLP_ExF1": fmt(ed["decoders"]["greedy_nolp"]["rna_macro_exact_f1"]),
                "ExactDP_ExF1": fmt(ed["decoders"]["nussinov_dp"]["rna_macro_exact_f1"]),
                "Crossing_Pair_Recall": fmt(ed["pseudoknot"]["crossing_pair_recall"]),
                "NonNested_Pred_Rate": fmt(ed["pseudoknot"]["pred_non_nested_rate_greedy"]),
            })
    write_table_multi(
        t5_rows,
        "table5_decoders_and_pseudoknot",
        "Table 5: Decoder Comparison (Greedy vs. Greedy+noLP vs. Exact Nussinov DP) & Pseudoknot Expressivity Analysis",
        table_dirs,
    )

    # =========================================================================
    # TABLE 6 & TABLE 7: Homology Stratification & Span/Length Stratification
    # =========================================================================
    sim_bins = [
        ("<0.30", 0.0, 0.30),
        ("0.30-0.50", 0.30, 0.50),
        ("0.50-0.75", 0.50, 0.75),
        (">=0.75", 0.75, 1.01),
    ]
    t6_rows = []
    homology_json = {}
    pooled_maps = {
        "centroid": {**vienna_maps[("TS0", "centroid")], **vienna_maps[("bpRNA-new", "centroid")], **vienna_maps[("RFC-CD", "centroid")]},
        "mxfold2": {**mx_maps["TS0"], **mx_maps["bpRNA-new"], **mx_maps["RFC-CD"]},
        "official": {**pub_models["tr0_officialhead_s17"]["maps"]["TS0"], **pub_models["tr0_officialhead_s17"]["maps"]["bpRNA-new"], **pub_models["tr0_officialhead_s17"]["maps"]["RFC-CD"]},
        "seq": {**pub_models["tr0_seq_s17"]["maps"]["TS0"], **pub_models["tr0_seq_s17"]["maps"]["bpRNA-new"], **pub_models["tr0_seq_s17"]["maps"]["RFC-CD"]},
        "wo_gate": {**bprna_e2e["bprna_c2tf_wo_convex_gate_s17"]["maps"]["TS0"], **bprna_e2e["bprna_c2tf_wo_convex_gate_s17"]["maps"]["bpRNA-new"], **bprna_e2e["bprna_c2tf_wo_convex_gate_s17"]["maps"]["RFC-CD"]},
        "c2tf": {**c2tf_flag["TS0"], **c2tf_flag["bpRNA-new"], **c2tf_flag["RFC-CD"]},
    }
    for cohort_name, id_list in [
        ("TS0 (ID)", ts0_ids),
        ("bpRNA-new (OOD)", new_ids),
        ("RFC-CD (Clan-Disjoint)", rfc_ids),
        ("All Pooled (n=6,816)", ts0_ids + new_ids + rfc_ids),
    ]:
        homology_json[cohort_name] = {}
        for b_lbl, lo, hi in sim_bins:
            sub_ids = [i for i in id_list if lo <= sim_to_tr0.get(i, 0.0) < hi]
            if not sub_ids:
                continue
            v_c = [pooled_maps["centroid"][i]["exact_f1"] for i in sub_ids]
            v_m = [pooled_maps["mxfold2"][i]["exact_f1"] for i in sub_ids]
            v_o = [pooled_maps["official"][i]["exact_f1"] for i in sub_ids]
            v_s = [pooled_maps["seq"][i]["exact_f1"] for i in sub_ids]
            v_wg = [pooled_maps["wo_gate"][i]["exact_f1"] for i in sub_ids]
            v_c2 = [pooled_maps["c2tf"][i]["exact_f1"] for i in sub_ids]
            b_vs_off = paired_bootstrap_test(v_c2, v_o, n_boot=10000, seed=4100)
            b_vs_cent = paired_bootstrap_test(v_c2, v_c, n_boot=10000, seed=4200)
            homology_json[cohort_name][b_lbl] = {
                "n": len(sub_ids),
                "vienna_centroid": float(np.mean(v_c)),
                "mxfold2": float(np.mean(v_m)),
                "rinalmo_official": float(np.mean(v_o)),
                "seq_only_650m": float(np.mean(v_s)),
                "wo_convex_gate": float(np.mean(v_wg)),
                "c2tf_650m": float(np.mean(v_c2)),
                "boot_c2tf_vs_official": b_vs_off,
                "boot_c2tf_vs_cent": b_vs_cent,
            }
            t6_rows.append({
                "Cohort": cohort_name,
                "TR0_MaxIdent_Bin": b_lbl,
                "n": len(sub_ids),
                "Vienna_Cent": fmt(float(np.mean(v_c))),
                "MXfold2": fmt(float(np.mean(v_m))),
                "RiNALMo_Official": fmt(float(np.mean(v_o))),
                "SeqOnly_650M": fmt(float(np.mean(v_s))),
                "wo_ConvexGate": fmt(float(np.mean(v_wg))),
                "C2TF_650M": fmt(float(np.mean(v_c2))),
                "C2TF_vs_RiNALMo_pp": fmt_ci_pp(b_vs_off),
                "C2TF_vs_Cent_pp": fmt_ci_pp(b_vs_cent),
            })
    write_table_multi(
        t6_rows,
        "table6_homology_stratification",
        "Table 6: Sequence Homology Stratification (Max Identity vs. TR0) Across TS0, bpRNA-new, and RFC-CD (10,000-Iter Paired Bootstrap)",
        table_dirs,
    )

    t_span_rows = []
    span_models_new = [
        ("ViennaRNA Centroid", vienna_maps[("bpRNA-new", "centroid")]),
        ("MXfold2", mx_maps["bpRNA-new"]),
        ("RiNALMo 650M Official-Head", pub_models["tr0_officialhead_s17"]["maps"]["bpRNA-new"]),
        ("RiNALMo Seq-Only Wide2D", pub_models["tr0_seq_s17"]["maps"]["bpRNA-new"]),
        ("C2TF w/o LogDist & Entropy", bprna_e2e["bprna_c2tf_wo_logdist_entropy_s17"]["maps"]["bpRNA-new"]),
        ("C2TF w/o ConvexGate", bprna_e2e["bprna_c2tf_wo_convex_gate_s17"]["maps"]["bpRNA-new"]),
        ("C2TF 650M Full (Ours)", c2tf_flag["bpRNA-new"]),
    ]
    span_json = {"bpRNA-new": {}, "ArchiveII": {}}
    for m_lbl, mp in span_models_new:
        sp_m = span_micro_from_map(mp, new_ids)
        lb = {"<=100": [], "101-200": [], "201-400": [], ">400": []}
        for i in new_ids:
            L = int(mp[i]["length"])
            k = "<=100" if L <= 100 else ("101-200" if L <= 200 else ("201-400" if L <= 400 else ">400"))
            lb[k].append(mp[i]["exact_f1"])
        lb_m = {k: float(np.mean(v)) if v else None for k, v in lb.items()}
        span_json["bpRNA-new"][m_lbl] = {"span": sp_m, "length": lb_m}
        t_span_rows.append({
            "Benchmark": "bpRNA-new (n=5,401)",
            "Model": m_lbl,
            "Short_4_24_F1": fmt(sp_m["short_4_24"]),
            "Mid_25_99_F1": fmt(sp_m["mid_25_99"]),
            "Long_100p_F1": fmt(sp_m["long_100p"]),
            "Len<=100": fmt(lb_m["<=100"]),
            "Len101_200": fmt(lb_m["101-200"]),
            "Len201_400": fmt(lb_m["201-400"]),
            "Len>400": fmt(lb_m[">400"]),
        })
    for m_lbl, mp in [
        ("ViennaRNA Centroid", vienna_maps[("ArchiveII", "centroid")]),
        ("MXfold2", mx_maps["ArchiveII"]),
        ("C2TF 650M Soup (Ours)", c2tf_arch_soup_maps),
    ]:
        sp_m = span_micro_from_map(mp, arch_all_ids)
        lb = {"<=100": [], "101-200": [], "201-400": [], ">400": []}
        for i in arch_all_ids:
            L = arch_len_by_id[i]
            k = "<=100" if L <= 100 else ("101-200" if L <= 200 else ("201-400" if L <= 400 else ">400"))
            lb[k].append(mp[i]["exact_f1"])
        lb_m = {k: float(np.mean(v)) if v else None for k, v in lb.items()}
        span_json["ArchiveII"][m_lbl] = {"span": sp_m, "length": lb_m}
        t_span_rows.append({
            "Benchmark": "ArchiveII (n=3,865)",
            "Model": m_lbl,
            "Short_4_24_F1": fmt(sp_m["short_4_24"]),
            "Mid_25_99_F1": fmt(sp_m["mid_25_99"]),
            "Long_100p_F1": fmt(sp_m["long_100p"]),
            "Len<=100": fmt(lb_m["<=100"]),
            "Len101_200": fmt(lb_m["101-200"]),
            "Len201_400": fmt(lb_m["201-400"]),
            "Len>400": fmt(lb_m[">400"]),
        })
    write_table_multi(
        t_span_rows,
        "table7_span_and_length_stratification",
        "Table 7: Base-Pair Contact Span & Sequence Length Stratification Across bpRNA-new (n=5,401) and ArchiveII (n=3,865)",
        table_dirs,
    )

    # =========================================================================
    # TABLE 8: Comprehensive Pairwise Hypothesis Tests (Published + C2TF)
    # =========================================================================
    hyp_specs = [
        ("ArchiveII (3,865)", "C2TF Soup vs. MXfold2", [c2tf_arch_soup_maps[i]["exact_f1"] for i in arch_all_ids], [mx_maps["ArchiveII"][i]["exact_f1"] for i in arch_all_ids]),
        ("ArchiveII (3,865)", "C2TF Soup vs. ViennaRNA Centroid", [c2tf_arch_soup_maps[i]["exact_f1"] for i in arch_all_ids], [vienna_maps[("ArchiveII", "centroid")][i]["exact_f1"] for i in arch_all_ids]),
        ("bpRNA TS0 (1,305)", "C2TF Full vs. RiNALMo Official", ref_ts0_c2, [pub_models["tr0_officialhead_s17"]["maps"]["TS0"][i]["exact_f1"] for i in ts0_ids]),
        ("bpRNA TS0 (1,305)", "C2TF Full vs. RiNALMo Seq-Only Wide2D", ref_ts0_c2, [pub_models["tr0_seq_s17"]["maps"]["TS0"][i]["exact_f1"] for i in ts0_ids]),
        ("bpRNA TS0 (1,305)", "C2TF Full vs. MXfold2", ref_ts0_c2, [mx_maps["TS0"][i]["exact_f1"] for i in ts0_ids]),
        ("bpRNA TS0 (1,305)", "C2TF Full vs. ViennaRNA Centroid", ref_ts0_c2, [vienna_maps[("TS0", "centroid")][i]["exact_f1"] for i in ts0_ids]),
        ("bpRNA-new (5,401)", "C2TF Full vs. RiNALMo Official", ref_new_c2, [pub_models["tr0_officialhead_s17"]["maps"]["bpRNA-new"][i]["exact_f1"] for i in new_ids]),
        ("bpRNA-new (5,401)", "C2TF Full vs. RiNALMo Seq-Only Wide2D", ref_new_c2, [pub_models["tr0_seq_s17"]["maps"]["bpRNA-new"][i]["exact_f1"] for i in new_ids]),
        ("bpRNA-new (5,401)", "C2TF Full vs. w/o ConvexGate (Additive)", ref_new_c2, [bprna_e2e["bprna_c2tf_wo_convex_gate_s17"]["maps"]["bpRNA-new"][i]["exact_f1"] for i in new_ids]),
        ("bpRNA-new (5,401)", "C2TF Full vs. w/o S0-Dropout", ref_new_c2, [bprna_e2e["bprna_c2tf_wo_s0dropout_s17"]["maps"]["bpRNA-new"][i]["exact_f1"] for i in new_ids]),
        ("bpRNA-new (5,401)", "C2TF Full vs. w/o LogDist&Entropy", ref_new_c2, [bprna_e2e["bprna_c2tf_wo_logdist_entropy_s17"]["maps"]["bpRNA-new"][i]["exact_f1"] for i in new_ids]),
        ("bpRNA-new (5,401)", "C2TF Full vs. C2TF Zero-BPP", ref_new_c2, [bprna_e2e["bprna_c2tf_zerobpp_s17"]["maps"]["bpRNA-new"][i]["exact_f1"] for i in new_ids]),
        ("bpRNA-new (5,401)", "C2TF Full vs. ViennaRNA Centroid", ref_new_c2, [vienna_maps[("bpRNA-new", "centroid")][i]["exact_f1"] for i in new_ids]),
        ("bpRNA-new (5,401)", "C2TF Full vs. MXfold2", ref_new_c2, [mx_maps["bpRNA-new"][i]["exact_f1"] for i in new_ids]),
        ("RFC-CD (110)", "C2TF Full vs. RiNALMo Official", ref_rfc_c2, [pub_models["tr0_officialhead_s17"]["maps"]["RFC-CD"][i]["exact_f1"] for i in rfc_ids]),
        ("RFC-CD (110)", "C2TF Full vs. w/o ConvexGate (Additive)", ref_rfc_c2, [bprna_e2e["bprna_c2tf_wo_convex_gate_s17"]["maps"]["RFC-CD"][i]["exact_f1"] for i in rfc_ids]),
        ("RFC-CD (110)", "C2TF Full vs. MXfold2", ref_rfc_c2, [mx_maps["RFC-CD"][i]["exact_f1"] for i in rfc_ids]),
        ("RFC-CD (110)", "C2TF Full vs. ViennaRNA Centroid", ref_rfc_c2, [vienna_maps[("RFC-CD", "centroid")][i]["exact_f1"] for i in rfc_ids]),
    ]
    hyp_boots = [paired_bootstrap_test(a, b, n_boot=10000, seed=5000 + i) for i, (_, _, a, b) in enumerate(hyp_specs)]
    hyp_holm = holm_bonferroni([hb["p_wilcoxon"] for hb in hyp_boots])
    t8_rows = []
    for (bm, cmp_lbl, _, _), hb, ph in zip(hyp_specs, hyp_boots, hyp_holm):
        t8_rows.append({
            "Benchmark": bm,
            "Comparison": cmp_lbl,
            "n": hb["n"],
            "Mean_A": fmt(hb["mean_a"]),
            "Mean_B": fmt(hb["mean_b"]),
            "Diff_pp_95CI": fmt_ci_pp(hb),
            "Paired_SE": fmt(hb["paired_se"]),
            "Corr_rho": fmt(hb["corr"], 3),
            "Cohens_dz": fmt(hb["cohens_dz"], 3),
            "Wilcoxon_p": f"{hb['p_wilcoxon']:.2e}",
            "Holm_p": f"{ph:.2e}",
        })
    write_table_multi(
        t8_rows,
        "table8_statistical_significance_audit",
        "Table 8: Comprehensive 10,000-Iteration Paired Bootstrap 95% CI, Effect Size, and Wilcoxon/Holm-Bonferroni Significance Audit",
        table_dirs,
    )

    # =========================================================================
    # TABLE 9: ArchiveII 650M End-to-End Controlled Diagnostic Ablations
    # =========================================================================
    arch_diag_json = {}
    t9_rows = []
    for dfam, dlbl in [("telomerase", "Telomerase (OOD, n=35)"), ("tmRNA", "tmRNA (Pseudoknot, n=462)"), ("16s", "16S rRNA (Long, n=67)")]:
        f_ids = arch_ids_by_fam[dfam]
        arch_diag_json[dfam] = {}
        c2_full_arr = [c2tf_arch_soup_maps[i]["exact_f1"] for i in f_ids]
        variants_df = [
            ("c2tf_full", "C2TF 650M Soup (Full)", e2e_runs_dir / f"c2tf_arch_{dfam}_s17", c2tf_arch_diags[dfam], c2tf_arch_soup_maps),
            ("wo_convex_gate", "w/o ConvexGate (Additive Residual)", e2e_runs_dir / f"c2tf_arch_{dfam}_wo_convex_gate_s17", None, None),
            ("wo_logdist_entropy", "w/o LogDist & Entropy (RelDist+Mask)", e2e_runs_dir / f"c2tf_arch_{dfam}_wo_logdist_entropy_s17", None, None),
        ]
        for vkey, vlbl, vrdir, vdiag_pre, vmap_pre in variants_df:
            if vdiag_pre is None:
                vdg = json.loads((vrdir / "icml2027_diagnostics.json").read_text(encoding="utf-8"))
                vmp = load_pred_map(vrdir / "eval_soup" / f"predictions_{dfam}.jsonl")
            else:
                vdg = vdiag_pre
                vmp = vmap_pre
            sp_d = vdg["splits"][dfam]
            prf = macro_prf_from_map(vmp, f_ids)
            bt = paired_bootstrap_test(c2_full_arr, [vmp[i]["exact_f1"] for i in f_ids], n_boot=10000, seed=6100)
            sh8 = sp_d["stress_curve"]["-8.0"]["rna_macro_exact_f1"]
            dp_f1 = sp_d["decoders"]["nussinov_dp"]["rna_macro_exact_f1"]
            ece_v = sp_d["calibration"]["final_logits"]["ece"]
            arch_diag_json[dfam][vkey] = {
                "label": vlbl,
                "prf": prf,
                "dp_exact_f1": dp_f1,
                "shift_neg8_exact_f1": sh8,
                "ece": ece_v,
                "c2tf_minus_variant": bt,
            }
            t9_rows.append({
                "Diagnostic_Fold": dlbl,
                "Variant": vlbl,
                "Exact_F1": fmt(prf["exact_f1"]),
                "Flex_F1": fmt(prf["flexible_f1"]),
                "ExactDP_F1": fmt(dp_f1),
                "Shift_-8.0_F1": fmt(sh8),
                "ECE": fmt(ece_v),
                "C2TF_Gain_pp_95CI": "Ref" if vkey == "c2tf_full" else fmt_ci_pp(bt),
                "Wilcoxon_p": "—" if vkey == "c2tf_full" else f"{bt['p_wilcoxon']:.2e}",
            })
    write_table_multi(
        t9_rows,
        "table9_archiveii_diagnostic_ablations",
        "Table 9: Controlled ArchiveII 650M End-to-End Diagnostic Ablations (Weight Soup, seed=17)",
        table_dirs,
    )

    # =========================================================================
    # FIGURES 1-8 (300 DPI, Zero Overlap, Published Baselines + C2TF)
    # =========================================================================
    # ---- Fig 1: ArchiveII 9-Fold Main Benchmark + Effect Size vs MXfold2 & RiNALMo ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 4.8), gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.28})
    f_labels = [lbl for _, lbl in FAMILIES] + ["9-Fold Macro"]
    x = np.arange(len(f_labels))
    w = 0.19
    v_cent = [arch_per_fam_summary[fk]["vienna_centroid"]["exact_f1"] for fk, _ in FAMILIES] + [arch_macro["vienna_centroid_exact"]]
    v_mx = [arch_per_fam_summary[fk]["mxfold2"]["exact_f1"] for fk, _ in FAMILIES] + [arch_macro["mxfold2_exact"]]
    v_rin = [arch_per_fam_summary[fk]["rinalmo_official_exact_f1"] for fk, _ in FAMILIES] + [arch_macro["rinalmo_official_exact"]]
    v_c2 = [arch_per_fam_summary[fk]["c2tf_soup_sdpa"]["exact_f1"] for fk, _ in FAMILIES] + [arch_macro["c2tf_soup_exact"]]

    ax1.bar(x - 1.5 * w, v_cent, w, label="ViennaRNA Centroid", color="#7f8c8d", edgecolor="white")
    ax1.bar(x - 0.5 * w, v_mx, w, label="MXfold2 (MixC)", color="#16a085", edgecolor="white")
    ax1.bar(x + 0.5 * w, v_rin, w, label="RiNALMo Official", color="#3498db", edgecolor="white")
    ax1.bar(x + 1.5 * w, v_c2, w, label="C2TF 650M Soup (Ours)", color="#c0392b", edgecolor="white")
    ax1.axvline(8.5, color="#2c3e50", linestyle=":", lw=1.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(f_labels, rotation=22, ha="right")
    ax1.set_ylim(0.0, 1.09)
    ax1.set_ylabel("Exact Base-Pair F1")
    ax1.set_title("(a) ArchiveII 9-Fold Cross-Family Generalization (n=3,865)")
    ax1.legend(ncol=2, loc="upper right", fontsize=7.2, frameon=True)

    fy = np.arange(len(FAMILIES))
    d_mx_m = [100 * arch_per_fam_summary[fk]["boot_vs_mxfold2"]["mean_diff"] for fk, _ in FAMILIES]
    d_mx_lo = [100 * (arch_per_fam_summary[fk]["boot_vs_mxfold2"]["mean_diff"] - arch_per_fam_summary[fk]["boot_vs_mxfold2"]["ci95_lo"]) for fk, _ in FAMILIES]
    d_mx_hi = [100 * (arch_per_fam_summary[fk]["boot_vs_mxfold2"]["ci95_hi"] - arch_per_fam_summary[fk]["boot_vs_mxfold2"]["mean_diff"]) for fk, _ in FAMILIES]
    d_rin_m = [arch_per_fam_summary[fk]["dF1_vs_rinalmo_pp"] for fk, _ in FAMILIES]
    ax2.errorbar(d_mx_m, fy + 0.14, xerr=[d_mx_lo, d_mx_hi], fmt="o", color="#16a085", capsize=3, lw=1.4, label="C2TF Soup - MXfold2 (95% CI)")
    ax2.scatter(d_rin_m, fy - 0.14, marker="D", s=34, color="#c0392b", label="C2TF Soup - RiNALMo Official")
    ax2.axvline(0.0, color="#2c3e50", linestyle="--", lw=1.0)
    ax2.set_yticks(fy)
    ax2.set_yticklabels([lbl for _, lbl in FAMILIES])
    ax2.set_xlabel("Exact F1 Difference (pp)")
    ax2.set_title("(b) Per-Family Effect Size vs. Published Baselines")
    ax2.legend(loc="upper right", fontsize=6.9)
    save_fig_multi(fig, "fig1_c2tf_archiveii_benchmark.png", fig_dirs)

    # ---- Fig 2: Full-Cohort Multi-Benchmark Comparison & Controlled 650M Ablations ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.9), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.44})
    b_cohorts = ["bpRNA TS0\n(ID, n=1,305)", "bpRNA-new\n(OOD, n=5,401)", "RFC-CD\n(Clan-OOD, n=110)", "ArchiveII\n(9-Fold, n=3,865)"]
    bx = np.arange(len(b_cohorts))
    bw = 0.18
    s_rin = [multi_bench_json["RiNALMo 650M Official-Head (s17)"]["TS0"]["exact_f1"], multi_bench_json["RiNALMo 650M Official-Head (s17)"]["bpRNA-new"]["exact_f1"], multi_bench_json["RiNALMo 650M Official-Head (s17)"]["RFC-CD"]["exact_f1"], arch_macro["rinalmo_official_exact"]]
    s_mx = [multi_bench_json["MXfold2 (MixC)"]["TS0"]["exact_f1"], multi_bench_json["MXfold2 (MixC)"]["bpRNA-new"]["exact_f1"], multi_bench_json["MXfold2 (MixC)"]["RFC-CD"]["exact_f1"], arch_macro["mxfold2_exact"]]
    s_cen = [multi_bench_json["ViennaRNA Centroid"]["TS0"]["exact_f1"], multi_bench_json["ViennaRNA Centroid"]["bpRNA-new"]["exact_f1"], multi_bench_json["ViennaRNA Centroid"]["RFC-CD"]["exact_f1"], arch_macro["vienna_centroid_exact"]]
    s_c2f = [multi_bench_json["C2TF 650M Weight Soup (Ours, s17)"]["TS0"]["exact_f1"], multi_bench_json["C2TF 650M Weight Soup (Ours, s17)"]["bpRNA-new"]["exact_f1"], multi_bench_json["C2TF 650M Weight Soup (Ours, s17)"]["RFC-CD"]["exact_f1"], arch_macro["c2tf_soup_exact"]]

    ax1.bar(bx - 1.5 * bw, s_rin, bw, label="RiNALMo Official 650M", color="#3498db", edgecolor="white")
    ax1.bar(bx - 0.5 * bw, s_mx, bw, label="MXfold2 (MixC)", color="#16a085", edgecolor="white")
    ax1.bar(bx + 0.5 * bw, s_cen, bw, label="ViennaRNA Centroid", color="#7f8c8d", edgecolor="white")
    bars_c2 = ax1.bar(bx + 1.5 * bw, s_c2f, bw, label="C2TF 650M Soup (Ours)", color="#c0392b", edgecolor="white")
    for b in bars_c2:
        ax1.text(
            b.get_x() + 0.02,
            b.get_height() + 0.015,
            f"{b.get_height():.3f}",
            ha="left",
            fontsize=6.8,
            fontweight="bold",
            color="#c0392b",
        )
    ax1.set_xlim(-0.52, 3.65)
    ax1.set_xticks(bx)
    ax1.set_xticklabels(b_cohorts)
    ax1.set_ylim(0.0, 0.92)
    ax1.set_ylabel("Exact Base-Pair F1")
    ax1.set_title("(a) Published Baselines vs. C2TF Across Four Benchmarks")
    ax1.legend(loc="upper left", ncol=2, fontsize=7.0, frameon=True)

    ab_order = [
        ("bprna_c2tf_full_soup_s17", "C2TF 650M Soup (Full)"),
        ("bprna_c2tf_wo_s0dropout_s17", "w/o S0-Dropout (p=0)"),
        ("bprna_c2tf_wo_convex_gate_s17", "w/o ConvexGate (Additive)"),
        ("bprna_c2tf_wo_logdist_entropy_s17", "w/o LogDist & Entropy"),
        ("bprna_c2tf_full_s17", "w/o Weight Soup (Single-Best)"),
        ("tr0_seq_s17", "RiNALMo Seq-Only Wide2D"),
        ("bprna_c2tf_zerobpp_s17", "C2TF Zero-BPP Control"),
        ("tr0_officialhead_s17", "RiNALMo Official-Head"),
    ]
    ab_order.reverse()
    ay = np.arange(len(ab_order))
    ah = 0.35
    new_v = [ablation_json[k]["bpRNA-new"]["exact_f1"] for k, _ in ab_order]
    rfc_v = [ablation_json[k]["RFC-CD"]["exact_f1"] for k, _ in ab_order]
    ax2.barh(ay + ah / 2, new_v, ah, color="#c0392b", alpha=0.90, label="bpRNA-new (n=5,401)")
    ax2.barh(ay - ah / 2, rfc_v, ah, color="#2980b9", alpha=0.88, label="RFC-CD (n=110)")
    for yi, nv in zip(ay, new_v):
        ax2.text(nv + 0.006, yi + ah / 2, f"{nv:.3f}", va="center", fontsize=7.0, color="#922b21")
    ax2.axvline(multi_bench_json["ViennaRNA Centroid"]["bpRNA-new"]["exact_f1"], color="#7f8c8d", linestyle="--", lw=1.0, label="Centroid on bpRNA-new")
    ax2.set_yticks(ay)
    ax2.set_yticklabels([lbl for _, lbl in ab_order], fontsize=7.6)
    ax2.set_xlim(0.32, 0.82)
    ax2.set_xlabel("Exact Base-Pair F1")
    ax2.set_title("(b) Controlled 650M End-to-End Ablations (seed=17)")
    ax2.legend(loc="lower right", fontsize=6.9)
    save_fig_multi(fig, "fig2_c2tf_multi_benchmark_and_ablations.png", fig_dirs)

    # ---- Fig 3: Sequence Homology Stratification & Base-Pair Span Stratification ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.5), gridspec_kw={"wspace": 0.28})
    p_hom = homology_json["All Pooled (n=6,816)"]
    h_keys = [k for k, _, _ in sim_bins if k in p_hom]
    hx = np.arange(len(h_keys))
    ax1.plot(hx, [p_hom[k]["vienna_centroid"] for k in h_keys], marker="s", lw=2.0, color="#7f8c8d", label="ViennaRNA Centroid")
    ax1.plot(hx, [p_hom[k]["mxfold2"] for k in h_keys], marker="^", lw=2.0, color="#16a085", label="MXfold2 (MixC)")
    ax1.plot(hx, [p_hom[k]["rinalmo_official"] for k in h_keys], marker="v", lw=1.8, color="#2980b9", linestyle=":", label="RiNALMo Official 650M")
    ax1.plot(hx, [p_hom[k]["seq_only_650m"] for k in h_keys], marker="d", lw=1.8, color="#3498db", linestyle="--", label="RiNALMo Seq-Only Wide2D")
    ax1.plot(hx, [p_hom[k]["wo_convex_gate"] for k in h_keys], marker="o", lw=1.9, color="#e67e22", label="w/o ConvexGate (Additive)")
    ax1.plot(hx, [p_hom[k]["c2tf_650m"] for k in h_keys], marker="*", ms=9, lw=2.4, color="#c0392b", label="C2TF 650M Full (Ours)")
    ax1.set_xticks(hx)
    ax1.set_xticklabels([f"{k}\n(n={p_hom[k]['n']})" for k in h_keys])
    ax1.set_ylabel("Exact Base-Pair F1")
    ax1.set_xlabel("Max Sequence Identity vs. TR0 Training Set")
    ax1.set_title("(a) Homology Stratification Across TS0 + bpRNA-new + RFC-CD")
    ax1.legend(loc="upper left", fontsize=6.8)

    sp_keys = ["short_4_24", "mid_25_99", "long_100p"]
    sx = np.arange(len(sp_keys))
    sw = 0.16
    sp_new = span_json["bpRNA-new"]
    for idx_m, (m_lbl, col) in enumerate([
        ("ViennaRNA Centroid", "#7f8c8d"),
        ("RiNALMo 650M Official-Head", "#3498db"),
        ("C2TF w/o ConvexGate", "#e67e22"),
        ("C2TF w/o LogDist & Entropy", "#2980b9"),
        ("C2TF 650M Full (Ours)", "#c0392b"),
    ]):
        vals = [sp_new[m_lbl]["span"][k] for k in sp_keys]
        ax2.bar(sx + (idx_m - 2.0) * sw, vals, sw, color=col, label=m_lbl, edgecolor="white")
    ax2.set_xticks(sx)
    ax2.set_xticklabels(["Short Span\n[4, 24) nt", "Medium Span\n[25, 99] nt", "Long Span\n>= 100 nt"])
    ax2.set_ylim(0.0, 0.78)
    ax2.set_ylabel("Micro Pair F1 on bpRNA-new (n=5,401)")
    ax2.set_title("(b) Base-Pair Contact Span Stratification (bpRNA-new)")
    ax2.legend(loc="upper right", ncol=2, fontsize=6.4, frameon=True)
    save_fig_multi(fig, "fig3_c2tf_homology_and_span.png", fig_dirs)

    # ---- Fig 4: Pseudoknot Pareto, Non-Nested Expressivity & Decoders ----
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.0, 4.2), gridspec_kw={"wspace": 0.30})
    off_arch_crec = 0.0  # Placeholder computed only from full prediction cohorts below
    pareto_pts = [
        ("ViennaRNA\nCentroid", multi_bench_json["ViennaRNA Centroid"]["bpRNA-new"]["exact_f1"], cent_arch_crec, "#7f8c8d", "X"),
        ("MXfold2", multi_bench_json["MXfold2 (MixC)"]["bpRNA-new"]["exact_f1"], mx_arch_crec, "#16a085", "^"),
        ("C2TF 650M\nSoup (Ours)", multi_bench_json["C2TF 650M Weight Soup (Ours, s17)"]["bpRNA-new"]["exact_f1"], c2_arch_crec, "#c0392b", "*"),
    ]
    for name, ox, py_v, col, mk in pareto_pts:
        off_xy = (-68, -14) if "ViennaRNA" in name or "MXfold2" in name else (-18, -28)
        ax1.scatter([ox], [py_v], color=col, marker=mk, s=190 if mk == "*" else 95, zorder=4)
        ax1.annotate(f"{name}\n({ox:.3f}, {py_v:.3f})", xy=(ox, py_v), xytext=off_xy, textcoords="offset points", fontsize=7.0, fontweight="bold" if "C2TF" in name else "normal")
    ax1.set_xlabel("bpRNA-new Unseen-Family Exact F1 (n=5,401)")
    ax1.set_ylabel("ArchiveII Crossing-Pair Recall")
    ax1.set_title("(a) OOD Accuracy vs. Pseudoknot Recall")
    ax1.margins(x=0.28, y=0.22)

    nn_cats = ["ViennaRNA\nCentroid", "MXfold2\n(Nested DP)", "w/o ConvexGate\n(Additive)", "C2TF 650M\nSoup (Ours)"]
    tm_wog_diag = json.loads((e2e_runs_dir / "c2tf_arch_tmRNA_wo_convex_gate_s17" / "icml2027_diagnostics.json").read_text(encoding="utf-8"))["splits"]["tmRNA"]
    nn_tm = [0.0, 0.0, 100.0 * tm_wog_diag["pseudoknot"]["pred_non_nested_rate_greedy"], 100.0 * tm_d["pseudoknot"]["pred_non_nested_rate_greedy"]]
    nn_rfc = [
        0.0,
        0.0,
        100.0 * bprna_e2e["bprna_c2tf_wo_convex_gate_s17"]["diag"]["splits"]["RFC-CD"]["pseudoknot"]["pred_non_nested_rate_greedy"],
        100.0 * bprna_e2e["bprna_c2tf_full_soup_s17"]["diag"]["splits"]["RFC-CD"]["pseudoknot"]["pred_non_nested_rate_greedy"],
    ]
    kx = np.arange(len(nn_cats))
    kw = 0.34
    ax2.bar(kx - kw / 2, nn_tm, kw, label="tmRNA PK Fold (n=462)", color="#8e44ad")
    ax2.bar(kx + kw / 2, nn_rfc, kw, label="RFC-CD Nested (n=110)", color="#3498db")
    ax2.set_xticks(kx)
    ax2.set_xticklabels(nn_cats, fontsize=7.3)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Non-Nested Predictions (%)")
    ax2.set_title("(b) Non-Nested Topological Expressivity")
    ax2.legend(loc="upper left", fontsize=7.0)

    dec_cohorts = ["ArchiveII\n(3,865)", "bpRNA TS0\n(1,305)", "bpRNA-new\n(5,401)", "RFC-CD\n(110)"]
    dx = np.arange(len(dec_cohorts))
    dw = 0.25
    c2_sp = bprna_e2e["bprna_c2tf_full_soup_s17"]["diag"]["splits"]
    g_v = [arch_c2_g, c2_sp["TS0"]["decoders"]["greedy"]["rna_macro_exact_f1"], c2_sp["bpRNA-new"]["decoders"]["greedy"]["rna_macro_exact_f1"], c2_sp["RFC-CD"]["decoders"]["greedy"]["rna_macro_exact_f1"]]
    nl_v = [arch_c2_nl, c2_sp["TS0"]["decoders"]["greedy_nolp"]["rna_macro_exact_f1"], c2_sp["bpRNA-new"]["decoders"]["greedy_nolp"]["rna_macro_exact_f1"], c2_sp["RFC-CD"]["decoders"]["greedy_nolp"]["rna_macro_exact_f1"]]
    dp_v = [arch_c2_dp, c2_sp["TS0"]["decoders"]["nussinov_dp"]["rna_macro_exact_f1"], c2_sp["bpRNA-new"]["decoders"]["nussinov_dp"]["rna_macro_exact_f1"], c2_sp["RFC-CD"]["decoders"]["nussinov_dp"]["rna_macro_exact_f1"]]
    ax3.bar(dx - dw, g_v, dw, label="Greedy (PK-Aware)", color="#c0392b")
    ax3.bar(dx, nl_v, dw, label="Greedy + noLP", color="#16a085")
    ax3.bar(dx + dw, dp_v, dw, label="Exact Nussinov DP", color="#2c3e50")
    ax3.set_xticks(dx)
    ax3.set_xticklabels(dec_cohorts, fontsize=7.4)
    ax3.set_ylim(0.45, 0.88)
    ax3.set_ylabel("C2TF 650M Exact F1")
    ax3.set_title("(c) Decoder Comparison on C2TF 650M")
    ax3.legend(loc="lower right", fontsize=7.0)
    save_fig_multi(fig, "fig4_c2tf_pseudoknot_and_decoders.png", fig_dirs)

    # ---- Fig 5: 5-Point Negative-Logit Suppression Stress Test & Gate Takeover ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.4), gridspec_kw={"wspace": 0.26})
    sh_keys = ["0.0", "-1.5", "-3.0", "-5.0", "-8.0"]
    sh_x = np.arange(len(sh_keys))
    stress_lines = [
        ("C2TF 650M Soup (Full)", [bprna_e2e["bprna_c2tf_full_soup_s17"]["diag"]["splits"]["bpRNA-new"]["stress_curve"][k]["rna_macro_exact_f1"] for k in sh_keys], "#c0392b", "*", "-"),
        ("w/o Weight Soup (Single-Best)", [bprna_e2e["bprna_c2tf_full_s17"]["diag"]["splits"]["bpRNA-new"]["stress_curve"][k]["rna_macro_exact_f1"] for k in sh_keys], "#922b21", "P", "-."),
        ("w/o S0-Dropout (p=0.0)", [bprna_e2e["bprna_c2tf_wo_s0dropout_s17"]["diag"]["splits"]["bpRNA-new"]["stress_curve"][k]["rna_macro_exact_f1"] for k in sh_keys], "#16a085", "o", "-"),
        ("w/o LogDist & Entropy", [bprna_e2e["bprna_c2tf_wo_logdist_entropy_s17"]["diag"]["splits"]["bpRNA-new"]["stress_curve"][k]["rna_macro_exact_f1"] for k in sh_keys], "#2980b9", "^", "-."),
        ("w/o ConvexGate (Additive)", [bprna_e2e["bprna_c2tf_wo_convex_gate_s17"]["diag"]["splits"]["bpRNA-new"]["stress_curve"][k]["rna_macro_exact_f1"] for k in sh_keys], "#e67e22", "s", "--"),
        ("C2TF Zero-BPP Control", [bprna_e2e["bprna_c2tf_zerobpp_s17"]["diag"]["splits"]["bpRNA-new"]["stress_curve"][k]["rna_macro_exact_f1"] for k in sh_keys], "#7f8c8d", "d", ":"),
        ("RiNALMo 650M Official-Head", [pub_models["tr0_officialhead_s17"]["diag"]["splits"]["bpRNA-new"]["stress_curve"][k]["rna_macro_exact_f1"] for k in sh_keys], "#3498db", "v", ":"),
    ]
    for lbl, ys, col, mk, ls in stress_lines:
        ax1.plot(sh_x, ys, marker=mk, color=col, linestyle=ls, lw=2.3 if "Full" in lbl else 1.6, ms=8 if mk == "*" else 5.0, label=lbl)
    ax1.set_xticks(sh_x)
    ax1.set_xticklabels(["0.0\n(Clean)", "-1.5", "-3.0", "-5.0", "-8.0\n(Severe)"])
    ax1.set_ylim(0.0, 0.74)
    ax1.set_xlabel("Backbone Base-Logit Shift (ΔS0)")
    ax1.set_ylabel("bpRNA-new Exact F1 (n=5,401)")
    ax1.set_title("(a) Negative-Logit Suppression Stress Test (bpRNA-new)")
    ax1.legend(loc="lower left", fontsize=6.5, ncol=1)

    g_hb_full = [bprna_e2e["bprna_c2tf_full_soup_s17"]["diag"]["splits"]["bpRNA-new"]["stress_curve"][k]["mean_gate_high_bpp"] for k in sh_keys]
    g_all_full = [bprna_e2e["bprna_c2tf_full_soup_s17"]["diag"]["splits"]["bpRNA-new"]["stress_curve"][k]["mean_gate"] for k in sh_keys]
    g_hb_nodrop = [bprna_e2e["bprna_c2tf_wo_s0dropout_s17"]["diag"]["splits"]["bpRNA-new"]["stress_curve"][k]["mean_gate_high_bpp"] for k in sh_keys]
    telo_c2_s = [telo_c2_diag["stress_curve"][k]["rna_macro_exact_f1"] for k in sh_keys]
    telo_add_s = [telo_add_diag["stress_curve"][k]["rna_macro_exact_f1"] for k in sh_keys]
    ax2.plot(sh_x, g_hb_full, marker="*", ms=8, lw=2.3, color="#c0392b", label="C2TF Soup: Mean Gate (BPP >= 0.5)")
    ax2.plot(sh_x, g_hb_nodrop, marker="o", lw=1.8, color="#16a085", linestyle="--", label="w/o S0-Dropout: Mean Gate (BPP >= 0.5)")
    ax2.plot(sh_x, g_all_full, marker="s", lw=1.6, color="#34495e", linestyle=":", label="C2TF Soup: Mean Gate (All Candidates)")
    ax2.plot(sh_x, telo_c2_s, marker="^", lw=1.9, color="#8e44ad", label="Telomerase C2TF Soup Exact F1 (n=35)")
    ax2.plot(sh_x, telo_add_s, marker="v", lw=1.7, color="#e67e22", linestyle="--", label="Telomerase w/o ConvexGate Exact F1")
    ax2.set_xticks(sh_x)
    ax2.set_xticklabels(["0.0\n(Clean)", "-1.5", "-3.0", "-5.0", "-8.0\n(Severe)"])
    ax2.set_ylim(0.0, 1.06)
    ax2.set_xlabel("Backbone Base-Logit Shift (ΔS0)")
    ax2.set_ylabel("Mean Gate G_ij / Exact F1")
    ax2.set_title("(b) Dynamic Gate Takeover & Telomerase OOD Survival")
    ax2.legend(loc="upper left", fontsize=6.5, frameon=True)
    save_fig_multi(fig, "fig5_c2tf_negative_logit_stress.png", fig_dirs)

    # ---- Fig 6: 15-Bin Reliability Diagrams Across TS0, bpRNA-new, and RFC-CD ----
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2), gridspec_kw={"wspace": 0.26})
    for ax, (sp_name, sp_title) in zip(axes, [("TS0", "bpRNA TS0 (n=1,305)"), ("bpRNA-new", "bpRNA-new OOD (n=5,401)"), ("RFC-CD", "RFC-CD Strict (n=110)")]):
        ax.plot([0, 1], [0, 1], "k--", lw=0.9, alpha=0.5, label="Ideal")
        curves = [
            ("RiNALMo Official", pub_models["tr0_officialhead_s17"]["diag"]["splits"][sp_name]["calibration"]["final_logits"], "#3498db", ":"),
            ("w/o ConvexGate (Add.)", bprna_e2e["bprna_c2tf_wo_convex_gate_s17"]["diag"]["splits"][sp_name]["calibration"]["final_logits"], "#e67e22", "--"),
            ("ViennaRNA BPP", vienna_summary[sp_name]["bpp_calibration"], "#7f8c8d", "-."),
            ("C2TF 650M Soup", bprna_e2e["bprna_c2tf_full_soup_s17"]["diag"]["splits"][sp_name]["calibration"]["final_logits"], "#c0392b", "-"),
        ]
        for lbl, cal_d, col, ls in curves:
            bins = [b for b in cal_d.get("bins", []) if b["count"] >= 20 and b["empirical_acc"] is not None]
            ax.plot(
                [b["mean_conf"] for b in bins],
                [b["empirical_acc"] for b in bins],
                marker="o",
                ms=3.3,
                lw=2.0 if "C2TF" in lbl else 1.5,
                color=col,
                linestyle=ls,
                label=f"{lbl} (ECE={cal_d['ece']:.4f}, AP={cal_d['auprc']:.3f})",
            )
        ax.set_xlim(0.0, 1.02)
        ax.set_ylim(0.0, 1.02)
        ax.set_xlabel("Predicted Base-Pair Probability")
        ax.set_ylabel("Empirical Pairing Frequency")
        ax.set_title(sp_title)
        ax.legend(loc="upper left", fontsize=6.4, frameon=True)
    save_fig_multi(fig, "fig6_c2tf_calibration_reliability.png", fig_dirs)

    # ---- Fig 7: Real End-to-End 650M Gate Interpretability Case Studies ----
    telo_npz_p = e2e_runs_dir / "c2tf_arch_telomerase_s17" / "cases" / "case_study_telomerase.npz"
    tmrna_npz_p = e2e_runs_dir / "c2tf_arch_tmRNA_s17" / "cases" / "case_study_tmRNA.npz"
    if telo_npz_p.exists() and tmrna_npz_p.exists():
        fig, axes = plt.subplots(2, 4, figsize=(14.4, 7.6))
        for r_idx, (npz_p, row_lbl, show_pk) in enumerate([
            (telo_npz_p, "Row A: Telomerase OOD", False),
            (tmrna_npz_p, "Row B: tmRNA Pseudoknot", True),
        ]):
            cd = np.load(npz_p, allow_pickle=True)
            cid = str(cd["id"].item() if hasattr(cd["id"], "item") else cd["id"])
            L = int(cd["length"])
            p_s0 = maximum_filter(np.asarray(cd["p_s0"], dtype=np.float32), size=3)
            bpp = maximum_filter(np.asarray(cd["bpp"], dtype=np.float32), size=3)
            gate = np.asarray(cd["gate"], dtype=np.float32)
            p_c2 = maximum_filter(np.asarray(cd["p_c2tf"], dtype=np.float32), size=3)
            p_c2_up = np.where(np.triu(np.ones((L, L), dtype=bool), k=1), p_c2, 0.0)
            t_prs = np.asarray(cd["true_pairs"], dtype=np.int32)
            c_prs = np.asarray(cd["crossing_pairs"], dtype=np.int32)

            panels = [
                (p_s0, f"Backbone S0\n(Exact F1 = {float(cd['f1_s0']):.3f})", "Blues"),
                (bpp, f"ViennaRNA BPP\n(BPP>0.5 F1 = {float(cd['f1_bpp']):.3f})", "Greens"),
                (gate, f"Convex Gate G_ij (Raw)\n(Mean = {float(gate.mean()):.3f})", "magma"),
                (p_c2_up, f"C2TF (Upper) / Truth (Lower)\n(Exact F1 = {float(cd['f1_c2tf']):.3f})", "Reds"),
            ]
            for c_idx, (mat, stitle, cmap) in enumerate(panels):
                ax = axes[r_idx, c_idx]
                im = ax.imshow(mat, cmap=cmap, vmin=0.0, vmax=1.0, origin="upper")
                if c_idx == 3 and len(t_prs) > 0:
                    ax.scatter([min(a, b) for a, b in t_prs], [max(a, b) for a, b in t_prs], s=5.0, c="#1f2d3d", alpha=0.9, label="True Pairs")
                    if show_pk and len(c_prs) > 0:
                        ax.scatter([min(a, b) for a, b in c_prs], [max(a, b) for a, b in c_prs], s=11.0, c="#00bcd4", marker="^", label="Crossing PK")
                        ax.legend(loc="lower left", fontsize=6.3, frameon=True)
                    ax.plot([0, L - 1], [0, L - 1], "k--", lw=0.7)
                if c_idx == 0:
                    ax.set_ylabel("Nucleotide Index i")
                if r_idx == 1:
                    ax.set_xlabel("Nucleotide Index j")
                ax.set_title(stitle, fontsize=8.3)
                fig.colorbar(im, ax=ax, fraction=0.044, pad=0.03)
            axes[r_idx, 0].text(-0.42, 0.5, f"{row_lbl}\n{cid} (L={L})", transform=axes[r_idx, 0].transAxes, rotation=90, va="center", ha="center", fontsize=8.0, fontweight="bold")
        plt.subplots_adjust(left=0.11, right=0.98, top=0.92, bottom=0.08, wspace=0.34, hspace=0.34)
        save_fig_multi(fig, "fig7_c2tf_gate_case_studies.png", fig_dirs)

    # ---- Fig 8: 15-Epoch Gradual Unfreezing Curves & Learned Prior Calibration ----
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.0, 4.2), gridspec_kw={"wspace": 0.30})
    for rname, rlbl, col, ls in [
        ("bprna_c2tf_full_s17", "C2TF Full", "#c0392b", "-"),
        ("bprna_c2tf_wo_convex_gate_s17", "w/o ConvexGate", "#e67e22", "--"),
        ("bprna_c2tf_wo_s0dropout_s17", "w/o S0-Dropout", "#16a085", "-."),
        ("bprna_c2tf_wo_logdist_entropy_s17", "w/o LogDist&Ent", "#2980b9", ":"),
        ("bprna_c2tf_zerobpp_s17", "C2TF Zero-BPP", "#7f8c8d", ":"),
    ]:
        hist = bprna_e2e[rname]["metrics"].get("selection_history", [])
        eps = [h["epoch"] for h in hist]
        ax1.plot(eps, [h["mean_train_loss"] for h in hist], color=col, linestyle=ls, lw=1.8, marker="o", ms=3, label=rlbl)
        ax2.plot(eps, [h["exact_f1"] for h in hist], color=col, linestyle=ls, lw=1.8, marker="o", ms=3, label=rlbl)
    for u_ep in (4, 7, 10, 13):
        ax1.axvline(u_ep, color="#bdc3c7", linestyle=":", lw=0.9)
        ax2.axvline(u_ep, color="#bdc3c7", linestyle=":", lw=0.9)
    ax1.set_xlabel("Epoch (Unfreeze at 4, 7, 10, 13)")
    ax1.set_ylabel("Mean Training BCE Loss (TR0)")
    ax1.set_title("(a) 650M Gradual-Unfreezing Train Loss")
    ax1.legend(loc="upper right", fontsize=6.8)

    ax2.set_xlabel("Epoch (Unfreeze at 4, 7, 10, 13)")
    ax2.set_ylabel("Validation VL0 Exact F1 (n=1,300)")
    ax2.set_title("(b) Validation VL0 Trajectory (Zero Leakage)")
    ax2.legend(loc="lower right", fontsize=6.8)

    ps_names, ps_scales, ps_biases = [], [], []
    for fk, flbl in FAMILIES:
        ps_names.append(flbl)
        ps_scales.append(arch_per_fam_summary[fk]["prior_scale"])
        ps_biases.append(arch_per_fam_summary[fk]["prior_bias"])
    ps_names.append("bpRNA TR0")
    ps_scales.append(bprna_e2e["bprna_c2tf_full_soup_s17"]["diag"]["prior_calibration"]["prior_scale"])
    ps_biases.append(bprna_e2e["bprna_c2tf_full_soup_s17"]["diag"]["prior_calibration"]["prior_bias"])
    py_i = np.arange(len(ps_names))
    ax3.scatter(ps_scales, py_i, color="#c0392b", s=45, label="prior_scale (init=1.0)")
    ax3.scatter(ps_biases, py_i, color="#2980b9", marker="s", s=40, label="prior_bias (init=0.0)")
    ax3.axvline(1.0, color="#c0392b", linestyle="--", lw=0.8, alpha=0.5)
    ax3.axvline(0.0, color="#2980b9", linestyle="--", lw=0.8, alpha=0.5)
    ax3.set_yticks(py_i)
    ax3.set_yticklabels(ps_names, fontsize=7.5)
    ax3.set_xlabel("Learned Scalar Parameter Value")
    ax3.set_title("(c) Learned BPP Temperature & Bias")
    ax3.legend(loc="center right", fontsize=6.8)
    save_fig_multi(fig, "fig8_c2tf_training_and_temperature.png", fig_dirs)

    master = {
        "archiveii_per_family": arch_per_fam_summary,
        "archiveii_macro": arch_macro,
        "archiveii_diagnostic_ablations": arch_diag_json,
        "multi_benchmark": multi_bench_json,
        "bprna_e2e_ablations": ablation_json,
        "homology_stratification": homology_json,
        "span_and_length_stratification": span_json,
        "hypothesis_tests": t8_rows,
    }
    payload = json.dumps(master, indent=2, ensure_ascii=False) + "\n"
    for out_p in out_jsons:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(payload, encoding="utf-8")
    print(f"C2TF_MASTER_ANALYSIS_COMPLETE -> {out_jsons[0]}", flush=True)
    return master


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets-dir", default=os.environ.get("C2TF_DATASETS_DIR", "data/datasets"))
    ap.add_argument("--e2e-runs-dir", default=os.environ.get("C2TF_RUNS_DIR", "runs"))
    ap.add_argument("--baseline-cache-dir", default=os.environ.get("C2TF_BASELINES_DIR", "results/baseline_cache"))
    ap.add_argument("--out-json", default=str(ROOT / "results" / "c2tf_icml2027_master_summary.json"))
    ap.add_argument("--extra-out-json", default="")
    ap.add_argument("--tables-out", default=str(ROOT / "results" / "tables"))
    ap.add_argument("--extra-tables-out", default="")
    ap.add_argument("--figs-out", default=str(ROOT / "results" / "figures"))
    ap.add_argument("--extra-figs-out", default="")
    args = ap.parse_args()

    out_jsons = [Path(args.out_json)]
    if args.extra_out_json:
        out_jsons.append(Path(args.extra_out_json))
    table_dirs = [Path(args.tables_out)]
    if args.extra_tables_out:
        table_dirs.append(Path(args.extra_tables_out))
    fig_dirs = [Path(args.figs_out)]
    if args.extra_figs_out:
        fig_dirs.append(Path(args.extra_figs_out))

    run_full_analysis(
        datasets_dir=Path(args.datasets_dir),
        e2e_runs_dir=Path(args.e2e_runs_dir),
        baseline_cache_dir=Path(args.baseline_cache_dir),
        out_jsons=out_jsons,
        table_dirs=table_dirs,
        fig_dirs=fig_dirs,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
