#!/usr/bin/env python
"""Fault-tolerant Slurm GPU worker queue for ICML 2027 C2TF-v2, multi-seed bpRNA, and ArchiveII."""
from __future__ import annotations

import argparse
import datetime
import fcntl
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch

ROOT = Path(__file__).resolve().parents[2]

# (run_name, config_rel_path, primary_ckpt, make_soup, export_cases)
V2_CORE_TASKS: List[Tuple[str, str, str, bool, bool]] = [
    # Flagship bpRNA 3-seed C2TF-v2
    ("c2tf_v2_bprna_s17", "configs/c2tf_v2/c2tf_v2_bprna_s17.yaml", "best", True, True),
    ("c2tf_v2_bprna_s42", "configs/c2tf_v2/c2tf_v2_bprna_s42.yaml", "best", True, False),
    ("c2tf_v2_bprna_s73", "configs/c2tf_v2/c2tf_v2_bprna_s73.yaml", "best", True, False),
    # ArchiveII polar folds 3-seed & remaining folds (s17 telomerase runs locally first)
    ("c2tf_v2_arch_tmRNA_s17", "configs/c2tf_v2/c2tf_v2_arch_tmRNA_s17.yaml", "soup", True, True),
    ("c2tf_v2_arch_telomerase_s42", "configs/c2tf_v2/c2tf_v2_arch_telomerase_s42.yaml", "soup", True, False),
    ("c2tf_v2_arch_telomerase_s73", "configs/c2tf_v2/c2tf_v2_arch_telomerase_s73.yaml", "soup", True, False),
    ("c2tf_v2_arch_tmRNA_s42", "configs/c2tf_v2/c2tf_v2_arch_tmRNA_s42.yaml", "soup", True, False),
    ("c2tf_v2_arch_tmRNA_s73", "configs/c2tf_v2/c2tf_v2_arch_tmRNA_s73.yaml", "soup", True, False),
    ("c2tf_v2_arch_16s_s17", "configs/c2tf_v2/c2tf_v2_arch_16s_s17.yaml", "soup", True, False),
    ("c2tf_v2_arch_23s_s17", "configs/c2tf_v2/c2tf_v2_arch_23s_s17.yaml", "soup", True, False),
    ("c2tf_v2_arch_RNaseP_s17", "configs/c2tf_v2/c2tf_v2_arch_RNaseP_s17.yaml", "soup", True, False),
    ("c2tf_v2_arch_grp1_s17", "configs/c2tf_v2/c2tf_v2_arch_grp1_s17.yaml", "soup", True, False),
    ("c2tf_v2_arch_srp_s17", "configs/c2tf_v2/c2tf_v2_arch_srp_s17.yaml", "soup", True, False),
    ("c2tf_v2_arch_tRNA_s17", "configs/c2tf_v2/c2tf_v2_arch_tRNA_s17.yaml", "soup", True, False),
    ("c2tf_v2_arch_5s_s17", "configs/c2tf_v2/c2tf_v2_arch_5s_s17.yaml", "soup", True, False),
    ("c2tf_v2_arch_telomerase_s17", "configs/c2tf_v2/c2tf_v2_arch_telomerase_s17.yaml", "soup", True, True),
    # Controlled bpRNA ablations & multi-seed comparisons
    ("c2tf_v2_wo_aux_bce_bprna_s17", "configs/c2tf_v2/c2tf_v2_wo_aux_bce_bprna_s17.yaml", "best", False, False),
    ("c2tf_v2_wo_phys_bound_bprna_s17", "configs/c2tf_v2/c2tf_v2_wo_phys_bound_bprna_s17.yaml", "best", False, False),
    ("bprna_c2tf_full_s42", "configs/c2tf_v2/bprna_c2tf_full_s42.yaml", "best", True, False),
    ("bprna_c2tf_full_s73", "configs/c2tf_v2/bprna_c2tf_full_s73.yaml", "best", True, False),
    ("bprna_c2tf_wo_convex_gate_s42", "configs/c2tf_v2/bprna_c2tf_wo_convex_gate_s42.yaml", "best", False, False),
    ("bprna_c2tf_wo_convex_gate_s73", "configs/c2tf_v2/bprna_c2tf_wo_convex_gate_s73.yaml", "best", False, False),
]


def update_progress_board(runs_dir: Path) -> None:
    lock_path = runs_dir / ".progress_board_v2.lock"
    runs_dir.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
        try:
            entries = {}
            done_n = 0
            for rname, cfg_rel, prim, _, _ in V2_CORE_TASKS:
                rdir = runs_dir / rname
                comp = rdir / "COMPLETE.ok"
                met = rdir / "metrics.json"
                if comp.exists():
                    info = json.loads(comp.read_text(encoding="utf-8"))
                    entries[rname] = {"status": "completed", **info}
                    done_n += 1
                elif met.exists():
                    try:
                        m = json.loads(met.read_text(encoding="utf-8"))
                        entries[rname] = {
                            "status": m.get("status", "running"),
                            "epochs_completed": m.get("epochs_completed", 0),
                            "best_epoch": m.get("best_epoch"),
                            "best_score": m.get("best_score"),
                        }
                    except Exception:
                        entries[rname] = {"status": "in_progress"}
                else:
                    entries[rname] = {"status": "pending", "config": cfg_rel, "primary": prim}

            board = {
                "updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "completed": done_n,
                "total": len(V2_CORE_TASKS),
                "runs": entries,
            }
            tmp = runs_dir / "v2_suite_progress.json.tmp"
            tmp.write_text(json.dumps(board, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            tmp.replace(runs_dir / "v2_suite_progress.json")
        finally:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)


def run_task(
    run_name: str,
    config_rel: str,
    primary: str,
    make_soup: bool,
    export_cases: bool,
    runs_dir: Path,
    dp_workers: int,
) -> None:
    run_dir = runs_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = ROOT / config_rel

    metrics_path = run_dir / "metrics.json"
    need_train = True
    if metrics_path.exists():
        try:
            m = json.loads(metrics_path.read_text(encoding="utf-8"))
            if m.get("status") == "completed" and int(m.get("epochs_completed", 0)) >= 15 and (run_dir / "best.pt").exists():
                need_train = False
        except Exception:
            need_train = True

    env = dict(os.environ)
    env["RNA_EVAL_SKIP_PRETRAINED"] = "1"

    if need_train:
        cmd_train = [
            sys.executable,
            "-u",
            str(ROOT / "scripts" / "train.py"),
            "--config",
            str(config_path),
            "--run-name",
            run_name,
            "--output-dir",
            str(runs_dir),
            "--device",
            "cuda",
            "--resume",
            "auto",
        ]
        print(f"[WORKER] Starting/resuming training: {' '.join(cmd_train)}", flush=True)
        subprocess.run(cmd_train, cwd=str(ROOT), env=env, check=True)

    cmd_post = [
        sys.executable,
        "-u",
        str(ROOT / "scripts" / "postprocess_and_diagnose_run.py"),
        "--run-dir",
        str(run_dir),
        "--config",
        str(config_path),
        "--primary",
        primary,
        "--device",
        "cuda",
        "--dp-workers",
        str(dp_workers),
    ]
    if make_soup:
        cmd_post.append("--make-soup")
    if export_cases:
        cmd_post.append("--export-cases")
    print(f"[WORKER] Running postprocess & diagnostics: {' '.join(cmd_post)}", flush=True)
    subprocess.run(cmd_post, cwd=str(ROOT), env=env, check=True)

    diag_path = run_dir / "icml2027_diagnostics.json"
    diag = json.loads(diag_path.read_text(encoding="utf-8"))
    summary_splits = {
        sp: {
            "n_rna": d["n_rna"],
            "exact_f1": d["decoders"]["greedy"]["rna_macro_exact_f1"],
            "flexible_f1": d["decoders"]["greedy"]["rna_macro_flexible_f1"],
            "dp_exact_f1": d["decoders"]["nussinov_dp"]["rna_macro_exact_f1"],
            "shift_neg8_exact_f1": d["stress_curve"]["-8.0"]["rna_macro_exact_f1"],
            "ece": d["calibration"]["final_logits"].get("ece"),
            "auprc": d["calibration"]["final_logits"].get("auprc"),
        }
        for sp, d in diag["splits"].items()
    }
    complete_payload = {
        "completed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "primary": primary,
        "threshold": diag["threshold"],
        "logit_decomposition": diag.get("logit_decomposition"),
        "prior_calibration": diag.get("prior_calibration"),
        "splits": summary_splits,
    }
    (run_dir / "COMPLETE.ok").write_text(
        json.dumps(complete_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[WORKER] COMPLETED {run_name}: {json.dumps(summary_splits)}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--role", choices=["mixed", "long", "agile"], default="mixed")
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--dp-workers", type=int, default=6)
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU is required"
    print(
        f"[WORKER INIT] role={args.role} host={socket.gethostname()} "
        f"job={os.environ.get('SLURM_JOB_ID')} gpu={torch.cuda.get_device_name(0)}",
        flush=True,
    )

    runs_dir = Path(args.runs_dir).resolve()
    runs_dir.mkdir(parents=True, exist_ok=True)

    task_order = list(V2_CORE_TASKS)
    if args.role == "agile":
        arch = [t for t in V2_CORE_TASKS if "_arch_" in t[0]]
        other = [t for t in V2_CORE_TASKS if "_arch_" not in t[0]]
        task_order = arch + other

    while True:
        update_progress_board(runs_dir)
        claimed = False
        for skip_local_claim in (True, False):
            for run_name, config_rel, primary, make_soup, export_cases in task_order:
                comp_file = runs_dir / run_name / "COMPLETE.ok"
                if comp_file.exists():
                    continue
                if skip_local_claim and (runs_dir / run_name / "CLAIMED_LOCAL.json").exists():
                    continue
                lock_file = runs_dir / f".{run_name}.worker.lock"
                lfh = open(lock_file, "a+", encoding="utf-8")
                try:
                    fcntl.flock(lfh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    lfh.close()
                    continue

                if comp_file.exists():
                    fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
                    lfh.close()
                    continue

                claimed = True
                lfh.seek(0)
                lfh.truncate()
                lfh.write(
                    json.dumps(
                        {
                            "job_id": os.environ.get("SLURM_JOB_ID"),
                            "host": socket.gethostname(),
                            "role": args.role,
                            "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        }
                    )
                    + "\n"
                )
                lfh.flush()
                try:
                    run_task(
                        run_name,
                        config_rel,
                        primary,
                        make_soup,
                        export_cases,
                        runs_dir,
                        dp_workers=int(args.dp_workers),
                    )
                finally:
                    update_progress_board(runs_dir)
                    fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
                    lfh.close()
                break
            if claimed:
                break

        if not claimed:
            update_progress_board(runs_dir)
            print("[WORKER EXIT] No remaining unclaimed tasks. Exiting cleanly.", flush=True)
            return 0
        time.sleep(1.0)


if __name__ == "__main__":
    raise SystemExit(main())
