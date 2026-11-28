#!/usr/bin/env python
"""CPU runtime benchmark across L in {64..1024} for ViennaRNA, MXfold2, sincFold, and RNA-FM."""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
import time
from argparse import Namespace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.slurm_icml2027.export_ext_dl_baselines import _stub_grakel_if_missing, fast_prob_mat  # noqa: E402

LENGTHS = [64, 128, 256, 384, 512, 768, 1024]
HOME = Path.home()
MX_PYTHON = os.environ.get("MX_PYTHON", str(HOME / ".conda" / "envs" / "mxfold2" / "bin" / "python"))
MX_ROOT = os.environ.get("MX_ROOT", str(HOME / "projects" / "vendor" / "MXfold2"))
MX_PARAM = os.environ.get("MX_PARAM", str(Path(MX_ROOT) / "mxfold2" / "models" / "TrainSetAB.pth"))
MX_CONF = os.environ.get("MX_CONF", str(Path(MX_ROOT) / "mxfold2" / "models" / "TrainSetAB.conf"))


def random_rna(length: int, seed: int) -> str:
    rng = random.Random(seed)
    return "".join(rng.choice("ACGU") for _ in range(length))


def main() -> int:
    torch.set_num_threads(4)
    out = {"threads": 4, "lengths": LENGTHS, "models": {}}

    # 1) ViennaRNA Centroid
    import RNA  # type: ignore

    v_res = {}
    for L in LENGTHS:
        seq = random_rna(L, 1700 + L)
        _ = RNA.fold_compound(seq).pf()
        t0 = time.perf_counter()
        reps = 5 if L <= 512 else 2
        for _ in range(reps):
            fc = RNA.fold_compound(seq)
            fc.pf()
            _ = fc.centroid()
        v_res[str(L)] = {"ms": round((time.perf_counter() - t0) * 1000.0 / reps, 2)}
    out["models"]["viennarna_centroid_cpu"] = v_res

    # 2) MXfold2 MixC CPU
    mx_res = {}
    env = dict(os.environ)
    env["PYTHONPATH"] = MX_ROOT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["OMP_NUM_THREADS"] = "4"
    for L in LENGTHS:
        seq = random_rna(L, 1700 + L)
        with tempfile.TemporaryDirectory() as tmp:
            fa = Path(tmp) / "seq.fa"
            fa.write_text(f">s{L}\n{seq}\n", encoding="ascii")
            cmd = [MX_PYTHON, "-m", "mxfold2", "predict", str(fa), "--param", MX_PARAM, f"@{MX_CONF}", "--model", "MixC", "--gpu", "-1"]
            t0 = time.perf_counter()
            subprocess.run(cmd, capture_output=True, text=True, env=env, check=True)
            mx_res[str(L)] = {"ms": round((time.perf_counter() - t0) * 1000.0, 2)}
    out["models"]["mxfold2_cpu"] = mx_res

    # 3) sincFold CPU
    _stub_grakel_if_missing()
    from sincfold.embeddings import OneHotEmbedding
    from sincfold.model import sincfold
    from sincfold.utils import mat2bp, postprocessing

    sf = sincfold(pretrained=False, weights="weights/ext_baselines/sincFold_weights_0.16.2.pmt", device="cpu")
    sf.eval()
    sf_emb = OneHotEmbedding()
    sf_res = {}
    for L in LENGTHS:
        seq = random_rna(L, 1700 + L)
        reps = 3 if L <= 512 else 1
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(reps):
                b = {"embedding": sf_emb.seq2emb(seq).unsqueeze(0), "interaction_prior": fast_prob_mat(seq).unsqueeze(0), "canonical_mask": None}
                y = sf(b)
                if isinstance(y, tuple):
                    y = y[0]
                _ = mat2bp(postprocessing(y.cpu(), None)[0, :L, :L].squeeze())
        sf_res[str(L)] = {"ms": round((time.perf_counter() - t0) * 1000.0 / reps, 2)}
    out["models"]["sincfold_cpu"] = sf_res

    # 4) RNA-FM CPU
    import fm
    import fm.downstream.backbones as fb
    from fm.downstream.baseline import Baseline

    def _build():
        a = fm.Alphabet.from_architecture("roberta_large", "rna")
        args = Namespace(arch="roberta_large", layers=12, embed_dim=640, ffn_embed_dim=5120, attention_heads=20, max_positions=1024, emb_layer_norm_before=True)
        return fm.BioBertModel(args, a), a

    fb.rna_fm_t12 = lambda model_location=None: _build()
    fm_m = Baseline(backbone_name="rna-fm", pairwise_predictor_name="pc-resnet_1_sym_first:r-ss", backbone_frozen=1)
    fm_m.load_state_dict(torch.load("weights/ext_baselines/RNA-FM-ResNet_bpRNA.pth", map_location="cpu", weights_only=False), strict=True)
    fm_m.eval()
    bc = fm_m.backbone_alphabet.get_batch_converter()
    fm_res = {}
    for L in LENGTHS:
        if L > 1022:
            fm_res[str(L)] = {"ms": None, "note": "exceeds_1022_limit"}
            continue
        seq = random_rna(L, 1700 + L)
        _, _, toks = bc([(f"s{L}", seq)])
        reps = 3 if L <= 512 else 1
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(reps):
                _ = fm_m({"token": toks})["r-ss"]
        fm_res[str(L)] = {"ms": round((time.perf_counter() - t0) * 1000.0 / reps, 2)}
    out["models"]["rnafm_cpu"] = fm_res

    out_p = ROOT / "baseline_cache" / "ext_cpu_runtime_benchmark.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
