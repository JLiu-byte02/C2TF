#!/usr/bin/env python
"""Synthesize multi-seed (17, 42, 73), 3D PDB_test, external DL baselines,
two-pole aux_seq_weight mechanism diagnostics, and runtime/VRAM scaling
into Tables 10-12 and Figure 9 (300 DPI) for ICML 2027.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def mean_sd(vals: Sequence[float]) -> tuple[float, float]:
    arr = [float(v) for v in vals if v is not None]
    m = sum(arr) / len(arr)
    sd = math.sqrt(sum((x - m) ** 2 for x in arr) / (len(arr) - 1)) if len(arr) > 1 else 0.0
    return m, sd


def fmt_ms(vals: Sequence[float], digits: int = 4) -> str:
    m, sd = mean_sd(vals)
    return f"{m:.{digits}f} ± {sd:.{digits}f}"


def fmt(v: float | None, digits: int = 4) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    return f"{v:.{digits}f}"


def write_table_multi(rows: Sequence[dict], stem: str, title: str, dirs: Sequence[Path]) -> None:
    if not rows:
        return
    cols = list(rows[0].keys())
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
        with (d / f"{stem}.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        md = [
            f"### {title}\n",
            "| " + " | ".join(cols) + " |",
            "| " + " | ".join(["---"] * len(cols)) + " |",
        ]
        for r in rows:
            md.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
        (d / f"{stem}.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v1-runs-dir", required=True)
    ap.add_argument("--v2-runs-dir", required=True)
    ap.add_argument("--v1-cache-dir", required=True)
    ap.add_argument("--v2-cache-dir", required=True)
    ap.add_argument("--out-json", action="append", required=True)
    ap.add_argument("--table-dir", action="append", required=True)
    ap.add_argument("--fig-dir", action="append", required=True)
    args = ap.parse_args()

    v1_runs = Path(args.v1_runs_dir)
    v2_runs = Path(args.v2_runs_dir)
    v1_cache = Path(args.v1_cache_dir)
    v2_cache = Path(args.v2_cache_dir)
    table_dirs = [Path(d) for d in args.table_dir]
    fig_dirs = [Path(d) for d in args.fig_dir]
    out_jsons = [Path(p) for p in args.out_json]

    # Load external baselines
    pdb_vm = load_json(v2_cache / "pdb_eval" / "pdb_vienna_mxfold2_summary.json")
    pdb_rem = load_json(v2_cache / "pdb_eval" / "models_650m" / "remote_650m_pdb_summary.json")
    pdb_loc = load_json(v2_cache / "pdb_eval" / "models_650m" / "local_650m_pdb_summary.json")
    pdb_ms = load_json(v2_cache / "pdb_eval" / "models_650m_multiseed" / "local_650m_pdb_summary.json")
    rnafm = load_json(v2_cache / "ext_dl" / "rnafm" / "rnafm_summary.json")
    sinc = load_json(v2_cache / "ext_dl" / "sincfold" / "sincfold_summary.json")
    v1_master = load_json(Path(__file__).resolve().parents[1] / "results" / "c2tf_icml2027_master_summary.json")

    def get_bprna_diag(rdir: Path, use_soup: bool = False) -> dict:
        if use_soup and (rdir / "icml2027_diagnostics_soup.json").exists():
            return load_json(rdir / "icml2027_diagnostics_soup.json")
        return load_json(rdir / "icml2027_diagnostics.json")

    def get_eval_soup_split(rdir: Path, split: str) -> dict:
        m = load_json(rdir / "eval_soup" / "metrics.json")
        return m["splits"][split]

    # Collect 3-seed bpRNA metrics (s17, s42, s73)
    full_dirs = [v1_runs / "bprna_c2tf_full_s17", v2_runs / "bprna_c2tf_full_s42", v2_runs / "bprna_c2tf_full_s73"]
    wocg_dirs = [v1_runs / "bprna_c2tf_wo_convex_gate_s17", v2_runs / "bprna_c2tf_wo_convex_gate_s42", v2_runs / "bprna_c2tf_wo_convex_gate_s73"]

    full_soup_diags = [get_bprna_diag(d, use_soup=True) for d in full_dirs]
    full_best_diags = [get_bprna_diag(d, use_soup=False) for d in full_dirs]
    wocg_diags = [get_bprna_diag(d, use_soup=False) for d in wocg_dirs]

    # Canonical TS0/bpRNA-new/RFC-CD greedy scores: for soup use eval_soup/metrics.json (matches published locked soup metrics)
    def collect_split_series(dirs: List[Path], diags: List[dict], split: str, use_eval_soup: bool) -> dict:
        ex, fl, dp, sh, ece, auprc = [], [], [], [], [], []
        for rdir, dg in zip(dirs, diags):
            sd = dg["splits"][split]
            if use_eval_soup and (rdir / "eval_soup" / "metrics.json").exists():
                es = get_eval_soup_split(rdir, split)
                ex.append(es["rna_macro_exact_f1"])
                fl.append(es["rna_macro_flexible_f1"])
            else:
                ex.append(sd["decoders"]["greedy"]["rna_macro_exact_f1"])
                fl.append(sd["decoders"]["greedy"]["rna_macro_flexible_f1"])
            dp.append(sd["decoders"]["nussinov_dp"]["rna_macro_exact_f1"])
            sh.append(sd["stress_curve"]["-8.0"]["rna_macro_exact_f1"])
            ece.append(sd["calibration"]["final_logits"]["ece"])
            auprc.append(sd["calibration"]["final_logits"]["auprc"])
        return {"exact_f1": ex, "flexible_f1": fl, "dp_f1": dp, "shift_neg8": sh, "ece": ece, "auprc": auprc}

    bprna_ms = {}
    for sp in ("TS0", "bpRNA-new", "RFC-CD"):
        bprna_ms[sp] = {
            "c2tf_soup": collect_split_series(full_dirs, full_soup_diags, sp, True),
            "c2tf_best": collect_split_series(full_dirs, full_best_diags, sp, False),
            "wo_convex_gate": collect_split_series(wocg_dirs, wocg_diags, sp, False),
        }

    # PDB_test 3-seed (canonical & all_3d_pairs) from eval_local_650m_pdb summaries
    pdb_soup_tags = [pdb_loc["bprna_c2tf_full_s17_soup"], pdb_ms["bprna_c2tf_full_soup_s42"], pdb_ms["bprna_c2tf_full_soup_s73"]]
    pdb_best_tags = [pdb_loc["bprna_c2tf_full_s17_best"], pdb_ms["bprna_c2tf_full_best_s42"], pdb_ms["bprna_c2tf_full_best_s73"]]
    pdb_wocg_tags = [pdb_loc["bprna_c2tf_wo_convex_gate_s17"], pdb_ms["bprna_c2tf_wo_convex_gate_s42"], pdb_ms["bprna_c2tf_wo_convex_gate_s73"]]

    def extract_pdb_series(entries: List[dict], sh_source: List[dict] | None = None) -> dict:
        c_ex = [e["canonical"]["decoders"]["greedy"]["rna_macro_exact_f1"] for e in entries]
        c_fl = [e["canonical"]["decoders"]["greedy"]["rna_macro_flexible_f1"] for e in entries]
        c_dp = [e["canonical"]["decoders"]["nussinov_dp"]["rna_macro_exact_f1"] for e in entries]
        c_ece = [e["canonical"]["calibration"]["final_logits"]["ece"] for e in entries]
        c_au = [e["canonical"]["calibration"]["final_logits"]["auprc"] for e in entries]
        a_ex = [e["all_3d_pairs"]["decoders"]["greedy"]["rna_macro_exact_f1"] for e in entries]
        a_fl = [e["all_3d_pairs"]["decoders"]["greedy"]["rna_macro_flexible_f1"] for e in entries]
        sh = []
        if sh_source is not None:
            for dg in sh_source:
                if "PDB_test" in dg["splits"]:
                    sh.append(dg["splits"]["PDB_test"]["stress_curve"]["-8.0"]["rna_macro_exact_f1"])
        return {
            "canon_exact_f1": c_ex, "canon_flex_f1": c_fl, "canon_dp_f1": c_dp,
            "canon_ece": c_ece, "canon_auprc": c_au,
            "all3d_exact_f1": a_ex, "all3d_flex_f1": a_fl,
            "shift_neg8": sh,
        }

    pdb_ms_stats = {
        "c2tf_soup": extract_pdb_series(pdb_soup_tags, full_soup_diags),
        "c2tf_best": extract_pdb_series(pdb_best_tags, full_best_diags),
        "wo_convex_gate": extract_pdb_series(pdb_wocg_tags, wocg_diags),
    }

    # Polar ArchiveII 3-seed (Telomerase & tmRNA)
    def collect_arch_series(dirs: List[Path], fam: str) -> dict:
        ex, fl, dp, sh, ece, au = [], [], [], [], [], []
        for rdir in dirs:
            sd = load_json(rdir / "icml2027_diagnostics.json")["splits"][fam]
            ex.append(sd["decoders"]["greedy"]["rna_macro_exact_f1"])
            fl.append(sd["decoders"]["greedy"]["rna_macro_flexible_f1"])
            dp.append(sd["decoders"]["nussinov_dp"]["rna_macro_exact_f1"])
            sh.append(sd["stress_curve"]["-8.0"]["rna_macro_exact_f1"])
            ece.append(sd["calibration"]["final_logits"]["ece"])
            au.append(sd["calibration"]["final_logits"]["auprc"])
        return {"exact_f1": ex, "flexible_f1": fl, "dp_f1": dp, "shift_neg8": sh, "ece": ece, "auprc": au}

    polar_ms = {
        "Telomerase_C2TF": collect_arch_series([v1_runs / "c2tf_arch_telomerase_s17", v2_runs / "c2tf_arch_telomerase_s42", v2_runs / "c2tf_arch_telomerase_s73"], "telomerase"),
        "Telomerase_wo_ConvexGate": collect_arch_series([v1_runs / "c2tf_arch_telomerase_wo_convex_gate_s17", v2_runs / "c2tf_arch_telomerase_wo_convex_gate_s42", v2_runs / "c2tf_arch_telomerase_wo_convex_gate_s73"], "telomerase"),
        "tmRNA_C2TF": collect_arch_series([v1_runs / "c2tf_arch_tmRNA_s17", v2_runs / "c2tf_arch_tmRNA_s42", v2_runs / "c2tf_arch_tmRNA_s73"], "tmRNA"),
    }

    # =========================================================================
    # TABLE 10 (Upgraded with 3-seed mean ± SD & External DL Baselines)
    # =========================================================================
    v_canon = pdb_vm["vienna"]["canonical"]["variants"]
    v_all = pdb_vm["vienna"]["all_3d_pairs"]["variants"]
    mx_can = pdb_vm["mxfold2"]["canonical"]
    mx_all = pdb_vm["mxfold2"]["all_3d_pairs"]

    def v_ext_split(var: str, sp: str) -> float:
        return v1_master["multi_benchmark"][f"ViennaRNA {var}"][sp]["exact_f1"]

    def mb_split(key: str, sp: str) -> float:
        return v1_master["multi_benchmark"][key][sp]["exact_f1"]

    def ab_split(key: str, sp: str) -> float:
        return v1_master["bprna_e2e_ablations"][key][sp]["exact_f1"]

    t10_rows = [
        {"Model": "ViennaRNA MFE", "Exposure": "Physics DP (Zero-Shot)", "PDB_Canon_ExF1": fmt(v_canon["mfe"]["rna_macro_exact_f1"]), "PDB_Canon_FlexF1": fmt(v_canon["mfe"]["rna_macro_flexible_f1"]), "PDB_All3D_ExF1": fmt(v_all["mfe"]["rna_macro_exact_f1"]), "PDB_ECE": "—", "RFC_CD_ExF1": fmt(v_ext_split("MFE", "RFC-CD")), "TS0_ExF1": fmt(v_ext_split("MFE", "TS0")), "bpRNA_new_ExF1": fmt(v_ext_split("MFE", "bpRNA-new"))},
        {"Model": "ViennaRNA MEA", "Exposure": "Physics DP (Zero-Shot)", "PDB_Canon_ExF1": fmt(v_canon["mea"]["rna_macro_exact_f1"]), "PDB_Canon_FlexF1": fmt(v_canon["mea"]["rna_macro_flexible_f1"]), "PDB_All3D_ExF1": fmt(v_all["mea"]["rna_macro_exact_f1"]), "PDB_ECE": "—", "RFC_CD_ExF1": fmt(v_ext_split("MEA", "RFC-CD")), "TS0_ExF1": fmt(v_ext_split("MEA", "TS0")), "bpRNA_new_ExF1": fmt(v_ext_split("MEA", "bpRNA-new"))},
        {"Model": "ViennaRNA Centroid", "Exposure": "Physics DP (Zero-Shot)", "PDB_Canon_ExF1": fmt(v_canon["centroid"]["rna_macro_exact_f1"]), "PDB_Canon_FlexF1": fmt(v_canon["centroid"]["rna_macro_flexible_f1"]), "PDB_All3D_ExF1": fmt(v_all["centroid"]["rna_macro_exact_f1"]), "PDB_ECE": "—", "RFC_CD_ExF1": fmt(v_ext_split("Centroid", "RFC-CD")), "TS0_ExF1": fmt(v_ext_split("Centroid", "TS0")), "bpRNA_new_ExF1": fmt(v_ext_split("Centroid", "bpRNA-new"))},
        {"Model": "ViennaRNA BPP Greedy (0.20)", "Exposure": "Physics DP (Zero-Shot)", "PDB_Canon_ExF1": fmt(v_canon["bpp_greedy"]["rna_macro_exact_f1"]), "PDB_Canon_FlexF1": fmt(v_canon["bpp_greedy"]["rna_macro_flexible_f1"]), "PDB_All3D_ExF1": fmt(v_all["bpp_greedy"]["rna_macro_exact_f1"]), "PDB_ECE": fmt(pdb_vm["vienna"]["canonical"]["bpp_calibration"]["ece"]), "RFC_CD_ExF1": fmt(v_ext_split("BPP-Greedy", "RFC-CD")), "TS0_ExF1": fmt(v_ext_split("BPP-Greedy", "TS0")), "bpRNA_new_ExF1": fmt(v_ext_split("BPP-Greedy", "bpRNA-new"))},
        {"Model": "MXfold2 (MixC)", "Exposure": "TrainSetAB (Zero PDB)", "PDB_Canon_ExF1": fmt(mx_can["rna_macro_exact_f1"]), "PDB_Canon_FlexF1": fmt(mx_can["rna_macro_flexible_f1"]), "PDB_All3D_ExF1": fmt(mx_all["rna_macro_exact_f1"]), "PDB_ECE": "—", "RFC_CD_ExF1": fmt(mb_split("MXfold2 (MixC)", "RFC-CD")), "TS0_ExF1": fmt(mb_split("MXfold2 (MixC)", "TS0")), "bpRNA_new_ExF1": fmt(mb_split("MXfold2 (MixC)", "bpRNA-new"))},
        {"Model": "sincFold (v0.16.2 Pretrained)*", "Exposure": "bpRNA+ArchiveII+PDB Union*", "PDB_Canon_ExF1": fmt(sinc["splits"]["PDB_test"]["decoders"]["official_post"]["rna_macro_exact_f1"]), "PDB_Canon_FlexF1": fmt(sinc["splits"]["PDB_test"]["decoders"]["official_post"]["rna_macro_flexible_f1"]), "PDB_All3D_ExF1": fmt(sinc["splits"]["PDB_test_all_pairs"]["decoders"]["official_post"]["rna_macro_exact_f1"]), "PDB_ECE": fmt(sinc["splits"]["PDB_test"]["calibration"]["final_logits"]["ece"]), "RFC_CD_ExF1": fmt(sinc["splits"]["RFC-CD"]["decoders"]["official_post"]["rna_macro_exact_f1"]), "TS0_ExF1": fmt(sinc["splits"]["TS0"]["decoders"]["official_post"]["rna_macro_exact_f1"]), "bpRNA_new_ExF1": fmt(sinc["splits"]["bpRNA-new"]["decoders"]["official_post"]["rna_macro_exact_f1"])},
        {"Model": "RNA-FM (bpRNA ResNet, VL0=0.35)", "Exposure": "bpRNA TR0 Only (Zero PDB)", "PDB_Canon_ExF1": fmt(rnafm["splits"]["PDB_test"]["decoders"]["greedy"]["rna_macro_exact_f1"]), "PDB_Canon_FlexF1": fmt(rnafm["splits"]["PDB_test"]["decoders"]["greedy"]["rna_macro_flexible_f1"]), "PDB_All3D_ExF1": fmt(rnafm["splits"]["PDB_test_all_pairs"]["decoders"]["greedy"]["rna_macro_exact_f1"]), "PDB_ECE": fmt(rnafm["splits"]["PDB_test"]["calibration"]["final_logits"]["ece"]), "RFC_CD_ExF1": fmt(rnafm["splits"]["RFC-CD"]["decoders"]["greedy"]["rna_macro_exact_f1"]), "TS0_ExF1": fmt(rnafm["splits"]["TS0"]["decoders"]["greedy"]["rna_macro_exact_f1"]), "bpRNA_new_ExF1": fmt(rnafm["splits"]["bpRNA-new"]["decoders"]["greedy"]["rna_macro_exact_f1"])},
        {"Model": "RiNALMo Official (650M, s17)", "Exposure": "bpRNA TR0 Only (Zero PDB)", "PDB_Canon_ExF1": fmt(pdb_rem["tr0_officialhead_s17"]["canonical"]["decoders"]["greedy"]["rna_macro_exact_f1"]), "PDB_Canon_FlexF1": fmt(pdb_rem["tr0_officialhead_s17"]["canonical"]["decoders"]["greedy"]["rna_macro_flexible_f1"]), "PDB_All3D_ExF1": fmt(pdb_rem["tr0_officialhead_s17"]["all_3d_pairs"]["decoders"]["greedy"]["rna_macro_exact_f1"]), "PDB_ECE": fmt(pdb_rem["tr0_officialhead_s17"]["canonical"]["calibration"]["final_logits"]["ece"]), "RFC_CD_ExF1": fmt(mb_split("RiNALMo 650M Official-Head (s17)", "RFC-CD")), "TS0_ExF1": fmt(mb_split("RiNALMo 650M Official-Head (s17)", "TS0")), "bpRNA_new_ExF1": fmt(mb_split("RiNALMo 650M Official-Head (s17)", "bpRNA-new"))},
        {"Model": "RiNALMo Seq-Only Wide2D (650M, s17)", "Exposure": "bpRNA TR0 Only (Zero PDB)", "PDB_Canon_ExF1": fmt(pdb_rem["tr0_seq_s17"]["canonical"]["decoders"]["greedy"]["rna_macro_exact_f1"]), "PDB_Canon_FlexF1": fmt(pdb_rem["tr0_seq_s17"]["canonical"]["decoders"]["greedy"]["rna_macro_flexible_f1"]), "PDB_All3D_ExF1": fmt(pdb_rem["tr0_seq_s17"]["all_3d_pairs"]["decoders"]["greedy"]["rna_macro_exact_f1"]), "PDB_ECE": fmt(pdb_rem["tr0_seq_s17"]["canonical"]["calibration"]["final_logits"]["ece"]), "RFC_CD_ExF1": fmt(mb_split("RiNALMo 650M Seq-Only Wide2D (s17)", "RFC-CD")), "TS0_ExF1": fmt(mb_split("RiNALMo 650M Seq-Only Wide2D (s17)", "TS0")), "bpRNA_new_ExF1": fmt(mb_split("RiNALMo 650M Seq-Only Wide2D (s17)", "bpRNA-new"))},
        {"Model": "C2TF Zero-BPP Control (650M, s17)", "Exposure": "bpRNA TR0 Only (Zero PDB)", "PDB_Canon_ExF1": fmt(pdb_rem["bprna_c2tf_zerobpp_s17"]["canonical"]["decoders"]["greedy"]["rna_macro_exact_f1"]), "PDB_Canon_FlexF1": fmt(pdb_rem["bprna_c2tf_zerobpp_s17"]["canonical"]["decoders"]["greedy"]["rna_macro_flexible_f1"]), "PDB_All3D_ExF1": fmt(pdb_rem["bprna_c2tf_zerobpp_s17"]["all_3d_pairs"]["decoders"]["greedy"]["rna_macro_exact_f1"]), "PDB_ECE": fmt(pdb_rem["bprna_c2tf_zerobpp_s17"]["canonical"]["calibration"]["final_logits"]["ece"]), "RFC_CD_ExF1": fmt(ab_split("bprna_c2tf_zerobpp_s17", "RFC-CD")), "TS0_ExF1": fmt(ab_split("bprna_c2tf_zerobpp_s17", "TS0")), "bpRNA_new_ExF1": fmt(ab_split("bprna_c2tf_zerobpp_s17", "bpRNA-new"))},
        {"Model": "w/o LogDist & Entropy (650M, s17)", "Exposure": "bpRNA TR0 Only (Zero PDB)", "PDB_Canon_ExF1": fmt(pdb_rem["bprna_c2tf_wo_logdist_entropy_s17"]["canonical"]["decoders"]["greedy"]["rna_macro_exact_f1"]), "PDB_Canon_FlexF1": fmt(pdb_rem["bprna_c2tf_wo_logdist_entropy_s17"]["canonical"]["decoders"]["greedy"]["rna_macro_flexible_f1"]), "PDB_All3D_ExF1": fmt(pdb_rem["bprna_c2tf_wo_logdist_entropy_s17"]["all_3d_pairs"]["decoders"]["greedy"]["rna_macro_exact_f1"]), "PDB_ECE": fmt(pdb_rem["bprna_c2tf_wo_logdist_entropy_s17"]["canonical"]["calibration"]["final_logits"]["ece"]), "RFC_CD_ExF1": fmt(ab_split("bprna_c2tf_wo_logdist_entropy_s17", "RFC-CD")), "TS0_ExF1": fmt(ab_split("bprna_c2tf_wo_logdist_entropy_s17", "TS0")), "bpRNA_new_ExF1": fmt(ab_split("bprna_c2tf_wo_logdist_entropy_s17", "bpRNA-new"))},
        {"Model": "w/o S0-Dropout (650M, s17)", "Exposure": "bpRNA TR0 Only (Zero PDB)", "PDB_Canon_ExF1": fmt(pdb_loc["bprna_c2tf_wo_s0dropout_s17"]["canonical"]["decoders"]["greedy"]["rna_macro_exact_f1"]), "PDB_Canon_FlexF1": fmt(pdb_loc["bprna_c2tf_wo_s0dropout_s17"]["canonical"]["decoders"]["greedy"]["rna_macro_flexible_f1"]), "PDB_All3D_ExF1": fmt(pdb_loc["bprna_c2tf_wo_s0dropout_s17"]["all_3d_pairs"]["decoders"]["greedy"]["rna_macro_exact_f1"]), "PDB_ECE": fmt(pdb_loc["bprna_c2tf_wo_s0dropout_s17"]["canonical"]["calibration"]["final_logits"]["ece"]), "RFC_CD_ExF1": fmt(ab_split("bprna_c2tf_wo_s0dropout_s17", "RFC-CD")), "TS0_ExF1": fmt(ab_split("bprna_c2tf_wo_s0dropout_s17", "TS0")), "bpRNA_new_ExF1": fmt(ab_split("bprna_c2tf_wo_s0dropout_s17", "bpRNA-new"))},
        {"Model": "w/o ConvexGate [Additive] (3-seed)", "Exposure": "bpRNA TR0 Only (Zero PDB)", "PDB_Canon_ExF1": fmt_ms(pdb_ms_stats["wo_convex_gate"]["canon_exact_f1"]), "PDB_Canon_FlexF1": fmt_ms(pdb_ms_stats["wo_convex_gate"]["canon_flex_f1"]), "PDB_All3D_ExF1": fmt_ms(pdb_ms_stats["wo_convex_gate"]["all3d_exact_f1"]), "PDB_ECE": fmt_ms(pdb_ms_stats["wo_convex_gate"]["canon_ece"]), "RFC_CD_ExF1": fmt_ms(bprna_ms["RFC-CD"]["wo_convex_gate"]["exact_f1"]), "TS0_ExF1": fmt_ms(bprna_ms["TS0"]["wo_convex_gate"]["exact_f1"]), "bpRNA_new_ExF1": fmt_ms(bprna_ms["bpRNA-new"]["wo_convex_gate"]["exact_f1"])},
        {"Model": "C2TF Single-Best (650M, 3-seed)", "Exposure": "bpRNA TR0 Only (Zero PDB)", "PDB_Canon_ExF1": fmt_ms(pdb_ms_stats["c2tf_best"]["canon_exact_f1"]), "PDB_Canon_FlexF1": fmt_ms(pdb_ms_stats["c2tf_best"]["canon_flex_f1"]), "PDB_All3D_ExF1": fmt_ms(pdb_ms_stats["c2tf_best"]["all3d_exact_f1"]), "PDB_ECE": fmt_ms(pdb_ms_stats["c2tf_best"]["canon_ece"]), "RFC_CD_ExF1": fmt_ms(bprna_ms["RFC-CD"]["c2tf_best"]["exact_f1"]), "TS0_ExF1": fmt_ms(bprna_ms["TS0"]["c2tf_best"]["exact_f1"]), "bpRNA_new_ExF1": fmt_ms(bprna_ms["bpRNA-new"]["c2tf_best"]["exact_f1"])},
        {"Model": "C2TF Weight Soup (650M, 3-seed)", "Exposure": "bpRNA TR0 Only (Zero PDB)", "PDB_Canon_ExF1": fmt_ms(pdb_ms_stats["c2tf_soup"]["canon_exact_f1"]), "PDB_Canon_FlexF1": fmt_ms(pdb_ms_stats["c2tf_soup"]["canon_flex_f1"]), "PDB_All3D_ExF1": fmt_ms(pdb_ms_stats["c2tf_soup"]["all3d_exact_f1"]), "PDB_ECE": fmt_ms(pdb_ms_stats["c2tf_soup"]["canon_ece"]), "RFC_CD_ExF1": fmt_ms(bprna_ms["RFC-CD"]["c2tf_soup"]["exact_f1"]), "TS0_ExF1": fmt_ms(bprna_ms["TS0"]["c2tf_soup"]["exact_f1"]), "bpRNA_new_ExF1": fmt_ms(bprna_ms["bpRNA-new"]["c2tf_soup"]["exact_f1"])},
    ]
    write_table_multi(t10_rows, "table10_pdb_3d_and_baselines", "Table 10: 3D Experimental Crystal Structures (PDB_test, n=116), External DL Baselines, and 3-Seed Replications (seeds 17, 42, 73)", table_dirs)

    # =========================================================================
    # TABLE 11: Deterministic Sanitized Runtime & VRAM Scaling (no gpu_name)
    # =========================================================================
    gpu_rt = load_json(v2_cache / "runtime_memory_benchmark.json")
    cpu_rt = load_json(v2_cache / "ext_cpu_runtime_benchmark.json")
    lengths = gpu_rt["lengths"]
    t11_rows = []
    for m_name, hw, md, has_v in [
        ("ViennaRNA (Centroid, CPU 4T)", "CPU (4 threads)", cpu_rt["models"]["viennarna_centroid_cpu"], False),
        ("MXfold2 (MixC, CPU 4T)", "CPU (4 threads)", cpu_rt["models"]["mxfold2_cpu"], False),
        ("sincFold (v0.16.2, CPU 4T)", "CPU (4 threads)", cpu_rt["models"]["sincfold_cpu"], False),
        ("RNA-FM (bpRNA ResNet, CPU 4T)", "CPU (4 threads)", cpu_rt["models"]["rnafm_cpu"], False),
        ("RiNALMo 650M + Greedy (BF16)", "8 GB GPU (BF16)", gpu_rt["models"]["rinalmo_650m_greedy"], True),
        ("C2TF 650M + Greedy (BF16, NN+Dec)", "8 GB GPU (BF16)", gpu_rt["models"]["c2tf_v2_greedy"], True),
        ("C2TF 650M + Exact DP (BF16, NN+Dec)", "8 GB GPU (BF16)", gpu_rt["models"]["c2tf_v2_exact_dp"], True),
    ]:
        row = {"Method": m_name, "Hardware": hw}
        for L in lengths:
            e = md.get(str(L), {})
            row[f"L={L}_ms"] = "OOR (>1022 nt)" if e.get("note") == "exceeds_1022_limit" else fmt(e.get("ms"), 2)
        for L in (256, 512, 1024):
            e = md.get(str(L), {})
            row[f"VRAM_L={L}_MB"] = fmt(e.get("peak_vram_mb"), 1) if has_v else "0.0 (CPU)"
        t11_rows.append(row)
    write_table_multi(t11_rows, "table11_runtime_and_memory", "Table 11: Cross-Model Inference Latency (ms/RNA) and Peak GPU Memory (MB) Scaling Across L in [64, 1024]", table_dirs)

    # =========================================================================
    # TABLE 12: Multi-Seed (17, 42, 73) Full Matrix & Two-Pole aux_seq_weight Ablation
    # =========================================================================
    t12_rows = []
    for sp, sp_lbl in [("TS0", "bpRNA TS0 (n=1,305)"), ("bpRNA-new", "bpRNA-new OOD (n=5,401)"), ("RFC-CD", "RFC-CD Clan-Disjoint (n=110)")]:
        for key, mlbl in [("c2tf_soup", "C2TF Weight Soup"), ("c2tf_best", "C2TF Single-Best"), ("wo_convex_gate", "w/o ConvexGate (Additive)")]:
            d = bprna_ms[sp][key]
            t12_rows.append({
                "Section_Cohort": sp_lbl,
                "Variant": mlbl,
                "Exact_F1_Mean_SD": fmt_ms(d["exact_f1"]),
                "Flex_F1_Mean_SD": fmt_ms(d["flexible_f1"]),
                "DP_F1_Mean_SD": fmt_ms(d["dp_f1"]),
                "Stress_-8_Mean_SD": fmt_ms(d["shift_neg8"]),
                "ECE_Mean_SD": fmt_ms(d["ece"]),
                "AUPRC_Mean_SD": fmt_ms(d["auprc"]),
            })
    for key, mlbl in [("c2tf_soup", "C2TF Weight Soup"), ("c2tf_best", "C2TF Single-Best"), ("wo_convex_gate", "w/o ConvexGate (Additive)")]:
        d = pdb_ms_stats[key]
        t12_rows.append({
            "Section_Cohort": "PDB_test Canon (n=116)",
            "Variant": mlbl,
            "Exact_F1_Mean_SD": fmt_ms(d["canon_exact_f1"]),
            "Flex_F1_Mean_SD": fmt_ms(d["canon_flex_f1"]),
            "DP_F1_Mean_SD": fmt_ms(d["canon_dp_f1"]),
            "Stress_-8_Mean_SD": fmt_ms(d["shift_neg8"]) if d["shift_neg8"] else "—",
            "ECE_Mean_SD": fmt_ms(d["canon_ece"]),
            "AUPRC_Mean_SD": fmt_ms(d["canon_auprc"]),
        })
        t12_rows.append({
            "Section_Cohort": "PDB_test All-3D (n=116)",
            "Variant": mlbl,
            "Exact_F1_Mean_SD": fmt_ms(d["all3d_exact_f1"]),
            "Flex_F1_Mean_SD": fmt_ms(d["all3d_flex_f1"]),
            "DP_F1_Mean_SD": "—",
            "Stress_-8_Mean_SD": "—",
            "ECE_Mean_SD": "—",
            "AUPRC_Mean_SD": "—",
        })
    for pkey, plbl, mlbl in [
        ("Telomerase_C2TF", "ArchiveII Telomerase (OOD, n=35)", "C2TF Weight Soup"),
        ("Telomerase_wo_ConvexGate", "ArchiveII Telomerase (OOD, n=35)", "w/o ConvexGate (Additive)"),
        ("tmRNA_C2TF", "ArchiveII tmRNA (PK, n=462)", "C2TF Weight Soup"),
    ]:
        d = polar_ms[pkey]
        t12_rows.append({
            "Section_Cohort": plbl,
            "Variant": mlbl,
            "Exact_F1_Mean_SD": fmt_ms(d["exact_f1"]),
            "Flex_F1_Mean_SD": fmt_ms(d["flexible_f1"]),
            "DP_F1_Mean_SD": fmt_ms(d["dp_f1"]),
            "Stress_-8_Mean_SD": fmt_ms(d["shift_neg8"]),
            "ECE_Mean_SD": fmt_ms(d["ece"]),
            "AUPRC_Mean_SD": fmt_ms(d["auprc"]),
        })
    write_table_multi(t12_rows, "table12_multiseed_3seed_summary", "Table 12: Multi-Seed (seeds 17, 42, 73) Mean ± SD Across All Main Benchmarks and Polar ArchiveII Folds", table_dirs)

    # Two-pole mechanism table (Table 13)
    ld_tel = load_json(v2_cache / "logit_decomp_telomerase_comparison.json")
    ld_tm = load_json(v2_cache / "logit_decomp_tmRNA_comparison.json")

    def mech_row(cohort: str, fam: str, var: str, aux: str, dg_path: Path, ld_entry: dict) -> dict:
        sd = load_json(dg_path)["splits"][fam]
        return {
            "Holdout_Pole": cohort,
            "Variant": var,
            "aux_seq_weight": aux,
            "Valid_S0_Pos": f"{ld_entry['base_s0_pos_mean']:+.3f}",
            "Valid_S0_Neg": f"{ld_entry['base_s0_neg_mean']:+.3f}",
            "Valid_Gate_Pos": f"{ld_entry['gate_pos_mean']:.4f}",
            "Test_Exact_F1": fmt(sd["decoders"]["greedy"]["rna_macro_exact_f1"]),
            "Test_Flex_F1": fmt(sd["decoders"]["greedy"]["rna_macro_flexible_f1"]),
            "DP_Exact_F1": fmt(sd["decoders"]["nussinov_dp"]["rna_macro_exact_f1"]),
            "Stress_-8_F1": fmt(sd["stress_curve"]["-8.0"]["rna_macro_exact_f1"]),
            "ECE": fmt(sd["calibration"]["final_logits"]["ece"]),
            "AUPRC": fmt(sd["calibration"]["final_logits"]["auprc"]),
        }

    t13_rows = [
        mech_row("Telomerase (OOD, n=35)", "telomerase", "C2TF (convex_gate, canonical)", "0.00", v1_runs / "c2tf_arch_telomerase_s17" / "icml2027_diagnostics.json", ld_tel["c2tf_v1_arch_telomerase_s17_valid"]),
        mech_row("Telomerase (OOD, n=35)", "telomerase", "C2TF+ (convex_gate_v2)", "0.05", v2_runs / "c2tf_plus_arch_telomerase_s17" / "icml2027_diagnostics.json", ld_tel["c2tf_plus_arch_telomerase_s17_valid"]),
        mech_row("Telomerase (OOD, n=35)", "telomerase", "Decoupled-ResNet (annealed)", "0.25", v2_runs / "c2tf_v2_arch_telomerase_s17" / "icml2027_diagnostics.json", ld_tel["c2tf_v2_arch_telomerase_s17_valid"]),
        mech_row("tmRNA (Pseudoknot, n=462)", "tmRNA", "C2TF (convex_gate, canonical)", "0.00", v1_runs / "c2tf_arch_tmRNA_s17" / "icml2027_diagnostics.json", ld_tm["c2tf_v1_arch_tmRNA_s17_valid"]),
        mech_row("tmRNA (Pseudoknot, n=462)", "tmRNA", "C2TF+ (convex_gate_v2)", "0.05", v2_runs / "c2tf_plus_arch_tmRNA_s17" / "icml2027_diagnostics.json", ld_tm["c2tf_plus_arch_tmRNA_s17_valid"]),
    ]
    write_table_multi(t13_rows, "table13_two_pole_mechanism_ablation", "Table 13: Two-Pole Auxiliary Sequence Supervision Mechanism Ablation (Telomerase OOD vs. tmRNA Pseudoknot, seed=17)", table_dirs)

    # =========================================================================
    # FIGURE 9: 300-DPI Summary of External Baselines + 3-Seed + Scaling
    # =========================================================================
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.8, "axes.titlesize": 9.8,
        "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.24, "grid.linestyle": "--", "figure.dpi": 300,
    })
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 4.7), gridspec_kw={"wspace": 0.30, "width_ratios": [1.22, 1.0, 1.05]})

    # Panel (a): 5-benchmark external DL comparison incl PDB_test & sincFold RFC-CD drop + 3-seed SD
    cohorts = ["bpRNA\nTS0", "bpRNA\n-new", "RFC-CD\n(Disjoint)", "PDB_test\n(3D Canon)"]
    cx = np.arange(len(cohorts))
    cw = 0.145
    y_sinc = [sinc["splits"][s]["decoders"]["official_post"]["rna_macro_exact_f1"] for s in ("TS0", "bpRNA-new", "RFC-CD", "PDB_test")]
    y_rfm = [rnafm["splits"][s]["decoders"]["greedy"]["rna_macro_exact_f1"] for s in ("TS0", "bpRNA-new", "RFC-CD", "PDB_test")]
    y_mx = [
        v1_master["multi_benchmark"]["MXfold2 (MixC)"]["TS0"]["exact_f1"],
        v1_master["multi_benchmark"]["MXfold2 (MixC)"]["bpRNA-new"]["exact_f1"],
        v1_master["multi_benchmark"]["MXfold2 (MixC)"]["RFC-CD"]["exact_f1"],
        mx_can["rna_macro_exact_f1"],
    ]
    y_rin = [0.6971, 0.3996, 0.5843, pdb_rem["tr0_officialhead_s17"]["canonical"]["decoders"]["greedy"]["rna_macro_exact_f1"]]
    c2_means = [
        mean_sd(bprna_ms["TS0"]["c2tf_soup"]["exact_f1"])[0],
        mean_sd(bprna_ms["bpRNA-new"]["c2tf_soup"]["exact_f1"])[0],
        mean_sd(bprna_ms["RFC-CD"]["c2tf_soup"]["exact_f1"])[0],
        mean_sd(pdb_ms_stats["c2tf_soup"]["canon_exact_f1"])[0],
    ]
    c2_sds = [
        mean_sd(bprna_ms["TS0"]["c2tf_soup"]["exact_f1"])[1],
        mean_sd(bprna_ms["bpRNA-new"]["c2tf_soup"]["exact_f1"])[1],
        mean_sd(bprna_ms["RFC-CD"]["c2tf_soup"]["exact_f1"])[1],
        mean_sd(pdb_ms_stats["c2tf_soup"]["canon_exact_f1"])[1],
    ]

    ax1.bar(cx - 2 * cw, y_sinc, cw, label="sincFold* (Corpus Union)", color="#9b59b6", alpha=0.82, edgecolor="white")
    ax1.bar(cx - cw, y_rfm, cw, label="RNA-FM (TR0 Only)", color="#27ae60", alpha=0.88, edgecolor="white")
    ax1.bar(cx, y_mx, cw, label="MXfold2 (MixC)", color="#16a085", alpha=0.88, edgecolor="white")
    ax1.bar(cx + cw, y_rin, cw, label="RiNALMo Official (TR0)", color="#3498db", alpha=0.90, edgecolor="white")
    ax1.bar(cx + 2 * cw, c2_means, cw, yerr=c2_sds, capsize=2.5, label="C2TF 650M Soup (3-seed)", color="#c0392b", edgecolor="white")
    ax1.annotate("-26.8 pp\ndisjoint drop", xy=(2 - 2 * cw, y_sinc[2]), xytext=(2 - 2 * cw - 0.15, 0.80),
                 arrowprops=dict(arrowstyle="->", color="#6c3483", lw=1.1), fontsize=6.8, color="#6c3483", ha="center", fontweight="bold")
    ax1.set_xticks(cx)
    ax1.set_xticklabels(cohorts, fontsize=8.0)
    ax1.set_ylim(0.0, 1.08)
    ax1.set_ylabel("Exact Base-Pair F1")
    ax1.set_title("(a) External DL Benchmarks & 3-Seed TR0 Generalization")
    ax1.legend(loc="upper left", ncol=2, fontsize=6.5, frameon=True)

    # Panel (b): 3-Seed Ablation Variance & Two-Pole aux_seq_weight Mechanism
    cats = ["Telomerase\nClean", "Telomerase\nShift -8.0", "bpRNA-new\nClean", "bpRNA-new\nShift -8.0", "RFC-CD\nClean"]
    bx = np.arange(len(cats))
    bw = 0.34
    c2_b_m = [
        mean_sd(polar_ms["Telomerase_C2TF"]["exact_f1"])[0],
        mean_sd(polar_ms["Telomerase_C2TF"]["shift_neg8"])[0],
        mean_sd(bprna_ms["bpRNA-new"]["c2tf_soup"]["exact_f1"])[0],
        mean_sd(bprna_ms["bpRNA-new"]["c2tf_soup"]["shift_neg8"])[0],
        mean_sd(bprna_ms["RFC-CD"]["c2tf_soup"]["exact_f1"])[0],
    ]
    c2_b_sd = [
        mean_sd(polar_ms["Telomerase_C2TF"]["exact_f1"])[1],
        mean_sd(polar_ms["Telomerase_C2TF"]["shift_neg8"])[1],
        mean_sd(bprna_ms["bpRNA-new"]["c2tf_soup"]["exact_f1"])[1],
        mean_sd(bprna_ms["bpRNA-new"]["c2tf_soup"]["shift_neg8"])[1],
        mean_sd(bprna_ms["RFC-CD"]["c2tf_soup"]["exact_f1"])[1],
    ]
    wg_b_m = [
        mean_sd(polar_ms["Telomerase_wo_ConvexGate"]["exact_f1"])[0],
        mean_sd(polar_ms["Telomerase_wo_ConvexGate"]["shift_neg8"])[0],
        mean_sd(bprna_ms["bpRNA-new"]["wo_convex_gate"]["exact_f1"])[0],
        mean_sd(bprna_ms["bpRNA-new"]["wo_convex_gate"]["shift_neg8"])[0],
        mean_sd(bprna_ms["RFC-CD"]["wo_convex_gate"]["exact_f1"])[0],
    ]
    wg_b_sd = [
        mean_sd(polar_ms["Telomerase_wo_ConvexGate"]["exact_f1"])[1],
        mean_sd(polar_ms["Telomerase_wo_ConvexGate"]["shift_neg8"])[1],
        mean_sd(bprna_ms["bpRNA-new"]["wo_convex_gate"]["exact_f1"])[1],
        mean_sd(bprna_ms["bpRNA-new"]["wo_convex_gate"]["shift_neg8"])[1],
        mean_sd(bprna_ms["RFC-CD"]["wo_convex_gate"]["exact_f1"])[1],
    ]
    ax2.bar(bx - bw / 2, c2_b_m, bw, yerr=c2_b_sd, capsize=3, label="C2TF Weight Soup (3-seed)", color="#c0392b", edgecolor="white")
    ax2.bar(bx + bw / 2, wg_b_m, bw, yerr=wg_b_sd, capsize=3, label="w/o ConvexGate (3-seed)", color="#e67e22", edgecolor="white")
    ax2.set_xticks(bx)
    ax2.set_xticklabels(cats, fontsize=7.6)
    ax2.set_ylim(0.0, 0.85)
    ax2.set_ylabel("Exact Base-Pair F1 (Mean ± SD)")
    ax2.set_title("(b) 3-Seed Reproducibility & Stress Survival")
    ax2.legend(loc="upper left", fontsize=7.0, frameon=True)

    # Panel (c): Runtime (log ms) + Peak VRAM (GB) scaling across L in [64..1024]
    Ls = np.array(lengths, dtype=float)
    def series_ms(md):
        return [md.get(str(L), {}).get("ms") if md.get(str(L), {}).get("ms") is not None else np.nan for L in lengths]
    ax3.plot(Ls, series_ms(cpu_rt["models"]["sincfold_cpu"]), marker="^", lw=1.7, color="#9b59b6", label="sincFold (CPU 4T)")
    ax3.plot(Ls, series_ms(cpu_rt["models"]["mxfold2_cpu"]), marker="s", lw=1.7, color="#16a085", label="MXfold2 (CPU 4T)")
    ax3.plot(Ls, series_ms(cpu_rt["models"]["viennarna_centroid_cpu"]), marker="d", lw=1.7, color="#7f8c8d", label="ViennaRNA Cent. (CPU)")
    ax3.plot(Ls, series_ms(gpu_rt["models"]["c2tf_v2_exact_dp"]), marker="o", lw=1.9, ls="--", color="#e67e22", label="C2TF + Exact DP (GPU)")
    ax3.plot(Ls, series_ms(gpu_rt["models"]["c2tf_v2_greedy"]), marker="*", ms=8, lw=2.3, color="#c0392b", label="C2TF + Greedy (GPU)")
    ax3.set_yscale("log")
    ax3.set_xlabel("RNA Sequence Length L (nt)")
    ax3.set_ylabel("Inference Latency (ms / RNA, log)")
    ax3.set_title("(c) Inference Latency & Peak GPU VRAM Scaling")
    ax3_r = ax3.twinx()
    ax3_r.spines["top"].set_visible(False)
    vram_gb = [gpu_rt["models"]["c2tf_v2_greedy"][str(L)]["peak_vram_mb"] / 1024.0 for L in lengths]
    ax3_r.plot(Ls, vram_gb, marker=".", lw=1.5, ls=":", color="#2980b9", label="C2TF Peak VRAM (GB)")
    ax3_r.set_ylabel("Peak GPU VRAM (GB)", color="#2980b9")
    ax3_r.set_ylim(0.0, 9.5)
    ax3_r.tick_params(axis="y", colors="#2980b9")
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3_r.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.2, frameon=True)

    for fd in fig_dirs:
        fd.mkdir(parents=True, exist_ok=True)
        fig.savefig(fd / "fig9_c2tf_multiseed_pdb_and_scaling.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    summary_payload = {
        "bprna_multiseed_3seed": bprna_ms,
        "pdb_multiseed_3seed": pdb_ms_stats,
        "polar_archiveii_3seed": polar_ms,
        "table10_pdb_and_baselines": t10_rows,
        "table11_runtime_and_memory": t11_rows,
        "table12_multiseed_summary": t12_rows,
        "table13_two_pole_mechanism": t13_rows,
    }
    for oj in out_jsons:
        oj.parent.mkdir(parents=True, exist_ok=True)
        oj.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("BUILD_EXT_COMPLETE:", len(t10_rows), len(t11_rows), len(t12_rows), len(t13_rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
