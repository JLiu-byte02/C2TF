#!/usr/bin/env python
"""Post-training Soup + Zero-Leakage Validation Threshold Lock + Full ICML 2027 Diagnostics.

For a completed training directory `runs/<run_name>`:
  1) Optionally builds `soup.pt` from `epoch13.pt`, `epoch14.pt`, `epoch15.pt`, sweeps thresholds
     STRICTLY on the validation (`select`) split (`0.01:0.50:0.01` by `rna_macro_official_flexible_f1`),
     writes `soup.pt` + `soup.json` + `soup_selection_lock.json`, and runs `scripts/evaluate.py`
     on all configured `eval` splits into `<run_dir>/eval_soup/`.
  2) Evaluates the primary checkpoint (`soup.pt` for ArchiveII folds, `best.pt` for bpRNA runs)
     across all configured `eval` splits on GPU (BF16 autocast, identical attention kernel):
     - Exact / Flexible / Official-Flexible Precision, Recall, F1;
     - Decoders: Greedy vs. Greedy+noLP vs. Exact Nussinov DP (parallelized across CPU workers);
     - Candidate-pair calibration & ranking: ECE, Brier, AUPRC, 15-bin reliability curve
       (both final `logits` and backbone base head `base_logits` S0);
     - 5-point negative-logit suppression stress curve: ΔS0 in {0.0, -1.5, -3.0, -5.0, -8.0}
       (reusing the exact backbone sequence embedding `emb` per RNA);
     - Pseudoknot crossing-pair recall, non-nested prediction rate, length bins, and contact span bins;
     - Gate statistics (`mean_gate`, `mean_gate_high_bpp`, `mean_gate_low_bpp`) and learned
       `prior_scale` / `prior_bias` values;
     - Exports representative case-study contact/gate matrices (`case_study_<split>.npz`) when
       `--export-cases` is enabled (e.g. `telomerase` and `tmRNA`).
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import data as rna_data  # noqa: E402
from src.decode import (  # noqa: E402
    decode,
    decode_nolp,
    has_pseudoknot,
    select_threshold,
    split_crossing_pairs,
    threshold_grid,
)
from src.dp_worker import dp_decode_worker  # noqa: E402
from src.metrics import (  # noqa: E402
    MetricAccumulator,
    binary_calibration_metrics,
    pair_prf,
)
from src.model import Wide2DHead, build_model, symmetrize_logits  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from soup import average_checkpoints, write_soup  # noqa: E402
from train import (  # noqa: E402
    autocast_context,
    batch_to_device,
    evaluate_split,
    evaluate_thresholds,
    resolve_device,
    save_json,
    sha256_file,
)

STRESS_SHIFTS = (0.0, -1.5, -3.0, -5.0, -8.0)


def load_ckpt_model(ckpt_path: Path, device: torch.device) -> Tuple[torch.nn.Module, dict, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = copy.deepcopy(ckpt["cfg"])
    model_cfg = copy.deepcopy(cfg["model"])
    bb = model_cfg.get("backbone") or {}
    if str(bb.get("type", "rinalmo")).lower().startswith("rinalmo"):
        bb["pretrained_path"] = None
        bb["allow_random_init"] = True
    model = build_model(model_cfg)
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device)
    model.eval()
    return model, cfg, ckpt


def build_thermo_store(data_cfg: Mapping[str, Any], channels: Sequence[str], root: Path):
    if not any(c in rna_data.THERMO_CHANNELS or c == "bpp_entropy" for c in channels):
        return None
    directory = data_cfg.get("thermo_dir")
    if not directory:
        raise ValueError(f"channels {channels} require data.thermo_dir")
    tpath = Path(directory) if Path(directory).is_absolute() else (root / directory)
    t_channels = list(
        dict.fromkeys(
            [c for c in channels if c in rna_data.THERMO_CHANNELS]
            + (["bpp"] if "bpp_entropy" in channels else [])
        )
    )
    return rna_data.ThermoFeatureStore(
        tpath,
        channels=tuple(t_channels),
        require_all=bool(data_cfg.get("require_thermo", False)),
    )


@torch.no_grad()
def build_and_eval_soup(
    run_dir: Path,
    config_path: Path,
    soup_epochs: Sequence[int],
    device: torch.device,
    max_records: int | None = None,
) -> Tuple[Path, dict]:
    ckpt_paths = [run_dir / f"epoch{ep}.pt" for ep in soup_epochs]
    for p in ckpt_paths:
        if not p.exists():
            raise FileNotFoundError(f"Missing soup source checkpoint: {p}")

    raw_payload, raw_manifest = average_checkpoints(ckpt_paths)
    soup_path = run_dir / "soup.pt"
    write_soup(raw_payload, raw_manifest, soup_path, run_dir / "soup.json")
    inherited_default_thr = float(raw_payload["threshold"])
    model_cfg = copy.deepcopy(raw_payload["cfg"]["model"])
    del raw_payload, raw_manifest
    gc.collect()

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data_cfg = cfg.get("data", {})
    sel_cfg = cfg.get("selection", {})

    # Load soup.pt onto device without holding duplicate CPU state_dict copies
    bb = model_cfg.get("backbone") or {}
    if str(bb.get("type", "rinalmo")).lower().startswith("rinalmo"):
        bb["pretrained_path"] = None
        bb["allow_random_init"] = True
    model = build_model(model_cfg)
    ckpt_tmp = torch.load(soup_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt_tmp["model"], strict=True)
    del ckpt_tmp
    gc.collect()
    model.to(device)
    model.eval()
    gc.collect()

    channels = list(model.data_channels())
    thermo = build_thermo_store(data_cfg, channels, ROOT)
    alphabet = rna_data.get_alphabet(bool(data_cfg.get("use_rinalmo_alphabet", True)))
    select_ds = rna_data.build_dataset_for_spec(
        data_cfg["select"],
        root=ROOT,
        channels=channels,
        thermo=thermo,
        alphabet=alphabet,
        limit=max_records,
        min_sep=int(data_cfg.get("min_sep", 4)),
        max_length=data_cfg.get("max_length"),
        strict_sequence=bool(data_cfg.get("strict_sequence", False)),
        strict_pairs=bool(data_cfg.get("strict_pairs", False)),
        require_eligible=bool(data_cfg.get("require_eligible", False)),
    )
    select_loader = rna_data.make_dataloader(
        select_ds, batch_size=1, shuffle=False, bucket_size=1, num_workers=0
    )
    thresholds = threshold_grid(
        sel_cfg.get("thresholds"),
        start=float(sel_cfg.get("threshold_start", 0.01)),
        stop=float(sel_cfg.get("threshold_stop", 0.50)),
        step=float(sel_cfg.get("threshold_step", 0.01)),
    )
    sel_metric = str(sel_cfg.get("metric", "rna_macro_official_flexible_f1"))
    amp = device.type == "cuda"
    accs = evaluate_thresholds(model, select_loader, thresholds, device, amp=amp)
    summaries = {t: a.summary() for t, a in accs.items()}
    soup_thr, soup_val_score = select_threshold(summaries, sel_metric)
    soup_select_exact_f1 = summaries[soup_thr]["rna_macro_exact_f1"]
    del select_ds, select_loader, accs, summaries
    gc.collect()

    # Also record inherited best.pt threshold for provenance comparison
    lock_file = run_dir / "selection_lock.json"
    inherited_thr = (
        float(json.loads(lock_file.read_text(encoding="utf-8"))["threshold"])
        if lock_file.exists()
        else inherited_default_thr
    )

    soup_lock = {
        "soup_epochs": list(soup_epochs),
        "threshold": soup_thr,
        "inherited_best_epoch_threshold": inherited_thr,
        "selection_metric": sel_metric,
        "select_score": soup_val_score,
        "select_exact_f1": soup_select_exact_f1,
        "selected_on": "select split only",
        "test_splits_touched_before_lock": False,
    }
    save_json(run_dir / "soup_selection_lock.json", soup_lock)

    eval_out = run_dir / "eval_soup"
    eval_out.mkdir(parents=True, exist_ok=True)
    eval_results = {}
    for sp_name, sp_spec in (data_cfg.get("eval") or {}).items():
        ev_ds = rna_data.build_dataset_for_spec(
            sp_spec,
            root=ROOT,
            channels=channels,
            thermo=thermo,
            alphabet=alphabet,
            limit=max_records,
            min_sep=int(data_cfg.get("min_sep", 4)),
            max_length=data_cfg.get("max_length"),
            strict_sequence=bool(data_cfg.get("strict_sequence", False)),
            strict_pairs=bool(data_cfg.get("strict_pairs", False)),
            require_eligible=bool(data_cfg.get("require_eligible", False)),
        )
        ev_loader = rna_data.make_dataloader(
            ev_ds, batch_size=1, shuffle=False, bucket_size=1, num_workers=0
        )
        eval_results[sp_name] = evaluate_split(
            model,
            ev_loader,
            soup_thr,
            device,
            amp=amp,
            prediction_path=eval_out / f"predictions_{sp_name}.jsonl",
            split_name=sp_name,
        )
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Update frozen validation threshold inside soup.pt + soup.json after GPU model is freed
    ckpt_upd = torch.load(soup_path, map_location="cpu", weights_only=False)
    ckpt_upd["threshold"] = float(soup_thr)
    if isinstance(ckpt_upd.get("soup"), dict):
        ckpt_upd["soup"]["threshold_source"] = "explicit_select_split"
    manifest_upd = json.loads((run_dir / "soup.json").read_text(encoding="utf-8"))
    manifest_upd["threshold"] = float(soup_thr)
    manifest_upd["threshold_source"] = "explicit_select_split"
    write_soup(ckpt_upd, manifest_upd, soup_path, run_dir / "soup.json")
    del ckpt_upd, manifest_upd
    gc.collect()

    save_json(
        eval_out / "metrics.json",
        {
            "checkpoint": str(soup_path),
            "checkpoint_sha256": sha256_file(soup_path),
            "threshold": soup_thr,
            "threshold_source": "soup_select_split",
            "device": str(device),
            "splits": eval_results,
        },
    )
    return soup_path, soup_lock


@torch.no_grad()
def diagnose_split(
    model: torch.nn.Module,
    dataset: rna_data.RNAStructureDataset,
    split_name: str,
    threshold: float,
    device: torch.device,
    *,
    dp_workers: int = 4,
    dp_max_len: int = 600,
    export_case_dir: Path | None = None,
) -> dict:
    t0 = time.time()
    amp = device.type == "cuda"
    loader = rna_data.make_dataloader(dataset, batch_size=1, shuffle=False, bucket_size=1, num_workers=0)
    data_channels = model.data_channels()
    bpp_ch_idx = data_channels.index("bpp") if "bpp" in data_channels else None

    acc_greedy = MetricAccumulator()
    acc_nolp = MetricAccumulator()
    acc_s0 = MetricAccumulator()
    acc_seq = MetricAccumulator()
    seq_pos_logits: List[float] = []
    seq_neg_logits: List[float] = []
    s0_pos_logits: List[float] = []
    s0_neg_logits: List[float] = []
    stress_accs = {sh: MetricAccumulator() for sh in STRESS_SHIFTS}
    stress_gate_all = {sh: [] for sh in STRESS_SHIFTS}
    stress_gate_hbpp = {sh: [] for sh in STRESS_SHIFTS}

    cal_probs_final, cal_probs_s0, cal_targets = [], [], []
    gate_all_list, gate_hbpp_list, gate_lbpp_list = [], [], []
    dp_tasks: List[Tuple[np.ndarray, str, float, int]] = []
    meta_rows: List[dict] = []

    len_bins = {"<=100": [], "101-200": [], "201-400": [], ">400": []}
    span_counts = {"short_4_24": [0, 0, 0], "mid_25_99": [0, 0, 0], "long_100p": [0, 0, 0]}
    nested_f1s, pk_f1s = [], []
    cross_tp, cross_ref = 0, 0
    nested_tp, nested_ref = 0, 0
    non_nested_greedy = 0
    non_nested_nolp = 0

    best_case = None
    best_case_score = float("-inf")

    for batch in loader:
        batch_dev = batch_to_device(batch, device)
        tokens = batch_dev["tokens"]
        lengths = batch_dev["lengths"]
        padding_mask = batch_dev["padding_mask"]
        pair_mask = batch_dev["pair_mask"]
        eligible = batch_dev["eligible"]
        channels = batch_dev.get("channels")

        features = None
        if channels is not None:
            features = {name: channels[:, idx] for idx, name in enumerate(data_channels)}

        with autocast_context(device, amp):
            rep = model.backbone(tokens, padding_mask=padding_mask)
            emb = model._sequence_embeddings(rep, tokens, lengths, padding_mask)

            shift_diags: Dict[float, Dict[str, torch.Tensor]] = {}
            for sh in STRESS_SHIFTS:
                if isinstance(model.head, Wide2DHead):
                    shift_diags[sh] = model.head.forward_with_diagnostics(
                        emb,
                        features=features,
                        pair_mask=pair_mask,
                        eligible_mask=eligible,
                        s0_bias_shift=sh,
                    )
                else:
                    bl = model.head(emb)
                    if sh != 0.0:
                        bl = symmetrize_logits(bl + float(sh))
                    zs = bl.new_zeros(bl.shape)
                    shift_diags[sh] = {
                        "logits": bl,
                        "base_logits": bl,
                        "prior_logits": zs,
                        "gate": zs,
                        "residual": zs,
                    }

        L = int(batch["lengths"][0].item())
        seq = batch["sequences"][0]
        rid = str(batch["ids"][0])
        fam = str(batch["families"][0])
        ref = [(min(int(a), int(b)), max(int(a), int(b))) for a, b in batch["pairs"][0]]
        ref_set = set(ref)
        elig_np = batch["eligible"][0, :L, :L].numpy()
        tgt_np = batch["target"][0, :L, :L].numpy()
        triu = np.triu(np.ones((L, L), dtype=bool), k=1)
        cand = triu & elig_np
        bpp_np = (
            batch["channels"][0, bpp_ch_idx, :L, :L].numpy()
            if (bpp_ch_idx is not None and "channels" in batch)
            else None
        )

        diag0 = shift_diags[0.0]
        logits0 = diag0["logits"][0, :L, :L].float().cpu().numpy()
        s0_0 = diag0["base_logits"][0, :L, :L].float().cpu().numpy()
        seq_0 = (diag0["seq_logits"] if "seq_logits" in diag0 else diag0["base_logits"])[0, :L, :L].float().cpu().numpy()
        gate0 = diag0["gate"][0, :L, :L].float().cpu().numpy()

        pred_g = decode(logits0, seq, threshold)
        pred_nl = decode_nolp(logits0, seq, threshold)
        pred_s0 = decode(s0_0, seq, threshold)
        pred_seq = decode(seq_0, seq, threshold)

        rg = acc_greedy.add(rid, fam, ref, pred_g, length=L)
        rnl = acc_nolp.add(rid, fam, ref, pred_nl, length=L)
        rs0 = acc_s0.add(rid, fam, ref, pred_s0, length=L)
        acc_seq.add(rid, fam, ref, pred_seq, length=L)
        if cand.any():
            pm_np = cand & (tgt_np > 0.5)
            nm_np = cand & (tgt_np <= 0.5)
            if pm_np.any():
                seq_pos_logits.append(float(np.mean(seq_0[pm_np])))
                s0_pos_logits.append(float(np.mean(s0_0[pm_np])))
            if nm_np.any():
                seq_neg_logits.append(float(np.mean(seq_0[nm_np])))
                s0_neg_logits.append(float(np.mean(s0_0[nm_np])))

        if has_pseudoknot(pred_g):
            non_nested_greedy += 1
        if has_pseudoknot(pred_nl):
            non_nested_nolp += 1

        dp_tasks.append((logits0.copy(), seq, threshold, dp_max_len))
        meta_rows.append({"id": rid, "family": fam, "length": L, "ref": ref, "exact_f1": rg["exact_f1"]})

        # Length stratification
        if L <= 100:
            len_bins["<=100"].append(rg["exact_f1"])
        elif L <= 200:
            len_bins["101-200"].append(rg["exact_f1"])
        elif L <= 400:
            len_bins["201-400"].append(rg["exact_f1"])
        else:
            len_bins[">400"].append(rg["exact_f1"])

        # Span micro stratification
        pred_g_set = set(pred_g)
        for p in ref_set:
            d = p[1] - p[0]
            k = "short_4_24" if d < 25 else ("mid_25_99" if d < 100 else "long_100p")
            span_counts[k][1] += 1
            if p in pred_g_set:
                span_counts[k][0] += 1
        for p in pred_g_set:
            d = p[1] - p[0]
            k = "short_4_24" if d < 25 else ("mid_25_99" if d < 100 else "long_100p")
            span_counts[k][2] += 1

        # Pseudoknot / crossing analysis
        n_ref_p, c_ref_p = split_crossing_pairs(ref_set)
        if c_ref_p:
            pk_f1s.append(rg["exact_f1"])
        else:
            nested_f1s.append(rg["exact_f1"])
        nested_ref += len(n_ref_p)
        nested_tp += len(set(n_ref_p) & pred_g_set)
        cross_ref += len(c_ref_p)
        cross_tp += len(set(c_ref_p) & pred_g_set)

        # Calibration & Gate stats on eligible upper-triangle candidates
        if cand.any():
            p_fin = 1.0 / (1.0 + np.exp(-np.clip(logits0[cand], -30.0, 30.0)))
            p_base = 1.0 / (1.0 + np.exp(-np.clip(s0_0[cand], -30.0, 30.0)))
            cal_probs_final.append(p_fin.astype(np.float32))
            cal_probs_s0.append(p_base.astype(np.float32))
            cal_targets.append(tgt_np[cand].astype(np.float32))

            g_cand = gate0[cand]
            gate_all_list.append(float(np.mean(g_cand)))
            if bpp_np is not None:
                hb = bpp_np[cand] >= 0.5
                lb = bpp_np[cand] < 0.1
                if np.any(hb):
                    gate_hbpp_list.append(float(np.mean(g_cand[hb])))
                if np.any(lb):
                    gate_lbpp_list.append(float(np.mean(g_cand[lb])))

        # 5-point stress curve
        for sh in STRESS_SHIFTS:
            if sh == 0.0:
                stress_accs[sh].add(rid, fam, ref, pred_g, length=L)
                if cand.any():
                    stress_gate_all[sh].append(float(np.mean(gate0[cand])))
                    if bpp_np is not None and np.any(bpp_np[cand] >= 0.5):
                        stress_gate_hbpp[sh].append(float(np.mean(gate0[cand][bpp_np[cand] >= 0.5])))
            else:
                l_sh = shift_diags[sh]["logits"][0, :L, :L].float().cpu().numpy()
                g_sh = shift_diags[sh]["gate"][0, :L, :L].float().cpu().numpy()
                pr_sh = decode(l_sh, seq, threshold)
                stress_accs[sh].add(rid, fam, ref, pr_sh, length=L)
                if cand.any():
                    stress_gate_all[sh].append(float(np.mean(g_sh[cand])))
                    if bpp_np is not None and np.any(bpp_np[cand] >= 0.5):
                        stress_gate_hbpp[sh].append(float(np.mean(g_sh[cand][bpp_np[cand] >= 0.5])))

        # Case-study selection (Telomerase OOD rescue or tmRNA pseudoknot preservation)
        if export_case_dir is not None and bpp_np is not None:
            bpp_c = np.clip(bpp_np, 1e-4, 1.0 - 1e-4)
            prior_l = np.log(bpp_c) - np.log1p(-bpp_c)
            pred_bpp = decode(prior_l, seq, 0.50)
            f1_bpp = pair_prf(ref, pred_bpp)[2]
            if c_ref_p:
                # Prefer strong crossing-pair preservation and F1 gain over BPP
                score = (1.0 if has_pseudoknot(pred_g) else 0.0) + (rg["exact_f1"] - f1_bpp) + 0.5 * rg["exact_f1"]
            else:
                score = (rg["exact_f1"] - rs0["exact_f1"]) + 0.5 * rg["exact_f1"]
            if score > best_case_score:
                best_case_score = score
                best_case = {
                    "id": rid,
                    "family": fam,
                    "length": L,
                    "true_pairs": np.array(ref, dtype=np.int32) if ref else np.zeros((0, 2), dtype=np.int32),
                    "crossing_pairs": np.array(c_ref_p, dtype=np.int32) if c_ref_p else np.zeros((0, 2), dtype=np.int32),
                    "p_s0": (1.0 / (1.0 + np.exp(-np.clip(s0_0, -30.0, 30.0)))).astype(np.float16),
                    "bpp": bpp_np.astype(np.float16),
                    "gate": gate0.astype(np.float16),
                    "p_c2tf": (1.0 / (1.0 + np.exp(-np.clip(logits0, -30.0, 30.0)))).astype(np.float16),
                    "f1_s0": float(rs0["exact_f1"]),
                    "f1_bpp": float(f1_bpp),
                    "f1_c2tf": float(rg["exact_f1"]),
                    "pred_crossing": bool(has_pseudoknot(pred_g)),
                }

    # Parallel Exact Nussinov DP decoding
    acc_dp = MetricAccumulator()
    non_nested_dp = 0
    if dp_workers > 1 and len(dp_tasks) >= 8:
        tmp_base = export_case_dir.parent if export_case_dir is not None else (ROOT / "runs")
        tmp_base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(tmp_base)) as tmpd:
            in_pkl = Path(tmpd) / "dp_in.pkl"
            out_pkl = Path(tmpd) / "dp_out.pkl"
            with open(in_pkl, "wb") as fh:
                pickle.dump(dp_tasks, fh, protocol=pickle.HIGHEST_PROTOCOL)
            dp_env = dict(os.environ)
            dp_env["OPENBLAS_NUM_THREADS"] = "1"
            dp_env["OMP_NUM_THREADS"] = "1"
            dp_env["MKL_NUM_THREADS"] = "1"
            subprocess.run(
                [sys.executable, str(ROOT / "src" / "dp_worker.py"), str(in_pkl), str(out_pkl), str(dp_workers)],
                cwd=str(ROOT),
                env=dp_env,
                check=True,
            )
            with open(out_pkl, "rb") as fh:
                dp_preds = pickle.load(fh)
    else:
        dp_preds = [dp_decode_worker(t) for t in dp_tasks]

    for mrow, p_dp in zip(meta_rows, dp_preds):
        acc_dp.add(mrow["id"], mrow["family"], mrow["ref"], p_dp, length=mrow["length"])
        if has_pseudoknot(p_dp):
            non_nested_dp += 1

    if export_case_dir is not None and best_case is not None:
        export_case_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(export_case_dir / f"case_study_{split_name}.npz", **best_case)

    span_summary = {}
    for k, (tp_c, r_c, p_c) in span_counts.items():
        prec = tp_c / p_c if p_c else 0.0
        rec = tp_c / r_c if r_c else 0.0
        f1_c = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        span_summary[k] = {"tp": tp_c, "ref": r_c, "pred": p_c, "precision": prec, "recall": rec, "f1": f1_c}

    n_total = max(len(meta_rows), 1)
    y_cat = np.concatenate(cal_targets) if cal_targets else np.zeros(0, dtype=np.float32)
    cal_final = (
        binary_calibration_metrics(np.concatenate(cal_probs_final), y_cat, n_bins=15)
        if cal_probs_final
        else {}
    )
    cal_s0 = (
        binary_calibration_metrics(np.concatenate(cal_probs_s0), y_cat, n_bins=15)
        if cal_probs_s0
        else {}
    )

    stress_summary = {}
    for sh in STRESS_SHIFTS:
        s_sum = stress_accs[sh].summary()
        stress_summary[str(sh)] = {
            "rna_macro_exact_f1": s_sum["rna_macro_exact_f1"],
            "rna_macro_flexible_f1": s_sum["rna_macro_flexible_f1"],
            "family_macro_exact_f1": s_sum["family_macro_exact_f1"],
            "rna_macro_exact_precision": s_sum["rna_macro_exact_precision"],
            "rna_macro_exact_recall": s_sum["rna_macro_exact_recall"],
            "mean_gate": float(np.mean(stress_gate_all[sh])) if stress_gate_all[sh] else 0.0,
            "mean_gate_high_bpp": float(np.mean(stress_gate_hbpp[sh])) if stress_gate_hbpp[sh] else 0.0,
        }

    return {
        "split": split_name,
        "n_rna": len(meta_rows),
        "threshold": threshold,
        "elapsed_seconds": round(time.time() - t0, 2),
        "decoders": {
            "greedy": acc_greedy.summary(),
            "greedy_nolp": acc_nolp.summary(),
            "nussinov_dp": acc_dp.summary(),
            "base_s0_greedy": acc_s0.summary(),
            "seq_stream_greedy": acc_seq.summary(),
        },
        "logit_decomposition": {
            "base_s0_pos_mean": float(np.mean(s0_pos_logits)) if s0_pos_logits else None,
            "base_s0_neg_mean": float(np.mean(s0_neg_logits)) if s0_neg_logits else None,
            "seq_stream_pos_mean": float(np.mean(seq_pos_logits)) if seq_pos_logits else None,
            "seq_stream_neg_mean": float(np.mean(seq_neg_logits)) if seq_neg_logits else None,
        },
        "calibration": {
            "final_logits": cal_final,
            "base_s0_logits": cal_s0,
        },
        "gate_stats": {
            "mean_gate_all": float(np.mean(gate_all_list)) if gate_all_list else 0.0,
            "mean_gate_high_bpp_ge_050": float(np.mean(gate_hbpp_list)) if gate_hbpp_list else 0.0,
            "mean_gate_low_bpp_lt_010": float(np.mean(gate_lbpp_list)) if gate_lbpp_list else 0.0,
        },
        "pseudoknot": {
            "nested_only_n": len(nested_f1s),
            "nested_only_f1": float(np.mean(nested_f1s)) if nested_f1s else None,
            "has_pk_n": len(pk_f1s),
            "has_pk_f1": float(np.mean(pk_f1s)) if pk_f1s else None,
            "nested_pair_recall": (nested_tp / nested_ref) if nested_ref else None,
            "crossing_pair_recall": (cross_tp / cross_ref) if cross_ref else None,
            "crossing_pairs_total": cross_ref,
            "pred_non_nested_rate_greedy": non_nested_greedy / n_total,
            "pred_non_nested_rate_nolp": non_nested_nolp / n_total,
            "pred_non_nested_rate_dp": non_nested_dp / n_total,
        },
        "length_bins": {
            k: {"n": len(v), "exact_f1": float(np.mean(v)) if v else None} for k, v in len_bins.items()
        },
        "span_micro": span_summary,
        "stress_curve": stress_summary,
        "case_study_exported": best_case["id"] if (export_case_dir is not None and best_case is not None) else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--primary", choices=["best", "soup"], required=True)
    ap.add_argument("--make-soup", action="store_true")
    ap.add_argument("--soup-epochs", nargs="+", type=int, default=[13, 14, 15])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dp-workers", type=int, default=4)
    ap.add_argument("--dp-max-len", type=int, default=600)
    ap.add_argument("--max-records", type=int, default=None)
    ap.add_argument("--export-cases", action="store_true")
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    config_path = Path(args.config).resolve()
    device = resolve_device(args.device)

    soup_lock = None
    if args.make_soup:
        existing_soup = run_dir / "soup.pt"
        existing_lock = run_dir / "soup_selection_lock.json"
        existing_eval = run_dir / "eval_soup" / "metrics.json"
        if existing_soup.exists() and existing_lock.exists() and existing_eval.exists() and args.max_records is None:
            soup_lock = json.loads(existing_lock.read_text(encoding="utf-8"))
            print(f"[POSTPROCESS] Reusing existing validated soup.pt (thr={soup_lock.get('threshold')})", flush=True)
        else:
            _, soup_lock = build_and_eval_soup(
                run_dir, config_path, args.soup_epochs, device, max_records=args.max_records
            )

    primary_ckpt = (run_dir / "soup.pt") if args.primary == "soup" else (run_dir / "best.pt")
    if not primary_ckpt.exists():
        raise FileNotFoundError(f"Primary checkpoint not found: {primary_ckpt}")

    cfg_yaml = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    eval_specs = (cfg_yaml.get("data") or {}).get("eval") or {}

    model, cfg, ckpt = load_ckpt_model(primary_ckpt, device)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    threshold = float(ckpt.get("threshold", 0.2))
    del ckpt
    gc.collect()
    data_cfg = cfg_yaml.get("data", {})
    channels = list(model.data_channels())
    thermo = build_thermo_store(data_cfg, channels, ROOT)
    alphabet = rna_data.get_alphabet(bool(data_cfg.get("use_rinalmo_alphabet", True)))

    if args.primary == "best":
        missing_preds = [sp for sp in eval_specs if not (run_dir / f"predictions_{sp}.jsonl").exists()]
        if missing_preds:
            eval_best_out = run_dir / "eval_best"
            eval_best_out.mkdir(parents=True, exist_ok=True)
            for sp in missing_preds:
                ev_ds = rna_data.build_dataset_for_spec(
                    eval_specs[sp],
                    root=ROOT,
                    channels=channels,
                    thermo=thermo,
                    alphabet=alphabet,
                    limit=args.max_records,
                    min_sep=int(data_cfg.get("min_sep", 4)),
                    max_length=data_cfg.get("max_length"),
                    strict_sequence=bool(data_cfg.get("strict_sequence", False)),
                    strict_pairs=bool(data_cfg.get("strict_pairs", False)),
                    require_eligible=bool(data_cfg.get("require_eligible", False)),
                )
                ev_loader = rna_data.make_dataloader(
                    ev_ds, batch_size=1, shuffle=False, bucket_size=1, num_workers=0
                )
                evaluate_split(
                    model,
                    ev_loader,
                    threshold,
                    device,
                    amp=(device.type == "cuda"),
                    prediction_path=eval_best_out / f"predictions_{sp}.jsonl",
                    split_name=sp,
                )

    use_flash = False
    if hasattr(model.backbone, "model"):
        use_flash = bool(model.backbone.model.config.model.transformer.use_flash_attn)

    prior_calib = {
        "fusion_mode": getattr(model.head, "fusion_mode", "outer_product"),
        "prior_scale": (
            float(model.head.prior_scale.detach().cpu().item())
            if getattr(model.head, "prior_scale", None) is not None
            else None
        ),
        "prior_bias": (
            float(model.head.prior_bias.detach().cpu().item())
            if getattr(model.head, "prior_bias", None) is not None
            else None
        ),
    }

    splits_diag = {}
    for sp_name, sp_spec in eval_specs.items():
        ds = rna_data.build_dataset_for_spec(
            sp_spec,
            root=ROOT,
            channels=channels,
            thermo=thermo,
            alphabet=alphabet,
            limit=args.max_records,
            min_sep=int(data_cfg.get("min_sep", 4)),
            max_length=data_cfg.get("max_length"),
            strict_sequence=bool(data_cfg.get("strict_sequence", False)),
            strict_pairs=bool(data_cfg.get("strict_pairs", False)),
            require_eligible=bool(data_cfg.get("require_eligible", False)),
        )
        diag_sp = diagnose_split(
            model,
            ds,
            sp_name,
            threshold,
            device,
            dp_workers=int(args.dp_workers),
            dp_max_len=int(args.dp_max_len),
            export_case_dir=(run_dir / "cases") if args.export_cases else None,
        )
        splits_diag[sp_name] = diag_sp
        g_ex = diag_sp["decoders"]["greedy"]["rna_macro_exact_f1"]
        dp_ex = diag_sp["decoders"]["nussinov_dp"]["rna_macro_exact_f1"]
        sh8 = diag_sp["stress_curve"]["-8.0"]["rna_macro_exact_f1"]
        ece = diag_sp["calibration"]["final_logits"].get("ece", 0.0)
        print(
            f"DIAG run={run_dir.name} split={sp_name} n={diag_sp['n_rna']} thr={threshold:.2f} "
            f"Greedy_F1={g_ex:.4f} DP_F1={dp_ex:.4f} Shift-8={sh8:.4f} ECE={ece:.4f}",
            flush=True,
        )

    out_payload = {
        "run_name": run_dir.name,
        "primary_checkpoint_type": args.primary,
        "primary_checkpoint_path": str(primary_ckpt),
        "primary_checkpoint_sha256": sha256_file(primary_ckpt),
        "threshold": threshold,
        "flash_attn_enabled": use_flash,
        "attention_kernel": "flash_attn_2" if use_flash else "pytorch_native_sdpa",
        "torch_version": torch.__version__,
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        "parameter_counts": model.parameter_counts(),
        "prior_calibration": prior_calib,
        "soup_selection_lock": soup_lock,
        "splits": splits_diag,
    }
    save_json(run_dir / "icml2027_diagnostics.json", out_payload)
    print(f"POSTPROCESS_COMPLETED {run_dir / 'icml2027_diagnostics.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
