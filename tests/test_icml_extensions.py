"""Tests for ICML 2027 extensions, bug fixes, DP decoder, and gated fusion."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from src import data as rna_data
from src.decode import (
    decode,
    decode_nolp,
    decode_nussinov_dp,
    filter_lonely_pairs,
    has_pseudoknot,
    split_crossing_pairs,
)
from src.metrics import binary_calibration_metrics
from src.model import Wide2DHead, build_model

ROOT = Path(__file__).resolve().parents[1]


def test_root_copies_match_src():
    assert (ROOT / "model.py").read_text(encoding="utf-8") == (
        ROOT / "src" / "model.py"
    ).read_text(encoding="utf-8")
    assert (ROOT / "decode.py").read_text(encoding="utf-8") == (
        ROOT / "src" / "decode.py"
    ).read_text(encoding="utf-8")


def test_mixed_channel_order_no_index_bug(tmp_path):
    seq = "GGGCUUCGGCCC"
    digest = rna_data.sequence_sha256(seq)
    length = len(seq)
    bpp = np.zeros((length, length), dtype=np.float32)
    bpp[0, 11] = bpp[11, 0] = 0.85
    bpp[1, 10] = bpp[10, 1] = 0.75
    thermo_dir = tmp_path / "thermo"
    thermo_dir.mkdir()
    np.savez_compressed(thermo_dir / f"{digest}.npz", bpp=bpp)

    store = rna_data.ThermoFeatureStore(thermo_dir, channels=("bpp",), require_all=True)
    record = {
        "id": "r1",
        "sequence": seq,
        "pairs": [[0, 11], [1, 10]],
        "length": length,
        "split": "TS0",
        "family": "test",
        "source_id": "test",
    }
    # Put non-thermo channels BEFORE bpp and bpp_entropy
    ds = rna_data.RNAStructureDataset(
        [record],
        channels=("distance", "bpp", "bpp_entropy"),
        thermo=store,
    )
    item = ds[0]
    ch = item["channels"]
    assert ch.shape == (3, length, length)
    # Channel 0 is normalized distance (corner (0, 11) == 1.0)
    assert pytest.approx(float(ch[0, 0, 11]), abs=1e-5) == 1.0
    # Channel 1 is bpp (0.85 at (0, 11))
    assert pytest.approx(float(ch[1, 0, 11]), abs=1e-5) == 0.85
    # Channel 2 is symmetric bpp_entropy in [0, 1]
    assert torch.allclose(ch[2], ch[2].T, atol=1e-6)
    assert float(ch[2].max()) > 0.0


def test_wide2d_candidate_mask_and_uncertainty_gate_zero_init():
    model = build_model(
        {
            "backbone": {"type": "stub", "embed_dim": 64, "num_layers": 1, "num_heads": 4},
            "head": {
                "type": "wide2d",
                "kwargs": {
                    "channels": ["s0", "bpp", "bpp_entropy", "distance", "candidate_mask"],
                    "conv_dim": 16,
                    "depth": 2,
                    "base_blocks": 1,
                    "base_conv_dim": 16,
                    "zero_init": True,
                    "uncertainty_gate": True,
                },
            },
        }
    )
    tokens = torch.tensor([[0, 5, 6, 7, 8, 5, 6, 7, 8, 2]], dtype=torch.long)
    lengths = torch.tensor([8], dtype=torch.long)
    padding_mask = torch.zeros_like(tokens, dtype=torch.bool)
    pair_mask = torch.ones((1, 8, 8), dtype=torch.bool)
    eligible_mask = torch.zeros((1, 8, 8), dtype=torch.bool)
    eligible_mask[0, 0, 7] = eligible_mask[0, 7, 0] = True
    channels = torch.rand((1, 2, 8, 8), dtype=torch.float32)

    out = model(
        tokens,
        lengths=lengths,
        padding_mask=padding_mask,
        channels=channels,
        pair_mask=pair_mask,
        eligible_mask=eligible_mask,
    )
    assert out.shape == (1, 8, 8)
    # Symmetrized with zero diagonal
    assert torch.allclose(out, out.transpose(-1, -2), atol=1e-6)
    assert torch.allclose(torch.diagonal(out, dim1=-2, dim2=-1), torch.zeros(1, 8))

    # At step 0 with zero_init=True, output equals base head logits exactly
    rep = model.backbone(tokens, padding_mask=padding_mask)
    emb = model._sequence_embeddings(rep, tokens, lengths, padding_mask)
    base_out = model.head.base(emb)
    assert torch.allclose(out, base_out, atol=1e-5)

    # Gradients flow through gate_net and base after out_conv is non-zero
    with torch.no_grad():
        model.head.out_conv.weight.fill_(0.05)
    out2 = model(
        tokens,
        lengths=lengths,
        padding_mask=padding_mask,
        channels=channels,
        pair_mask=pair_mask,
        eligible_mask=eligible_mask,
    )
    loss = (out2 ** 2).mean()
    loss.backward()
    gate_grads = [p.grad for p in model.head.gate_net.parameters() if p.grad is not None]
    assert gate_grads and any(g.abs().sum().item() > 0 for g in gate_grads)


def test_nussinov_dp_and_nolp_decoding():
    # Construct sequence with crossing high-weight vs sum-of-nested preference
    seq = "AAAGGGUUUCCC"  # len 12
    L = len(seq)
    probs = np.zeros((L, L), dtype=np.float64)
    # Crossing pair (0, 6) A-U with prob 0.70 vs nested pairs (3, 11) G-C (0.60) + (4, 10) G-C (0.60)
    probs[0, 6] = probs[6, 0] = 0.70
    probs[3, 11] = probs[11, 3] = 0.60
    probs[4, 10] = probs[10, 4] = 0.60

    logits = np.log(np.clip(probs, 1e-6, 1 - 1e-6) / (1 - np.clip(probs, 1e-6, 1 - 1e-6)))
    greedy_pairs = decode(logits, seq, threshold=0.20)
    dp_pairs = decode_nussinov_dp(logits, seq, threshold=0.20)
    assert has_pseudoknot(greedy_pairs) is True
    assert has_pseudoknot(dp_pairs) is False
    assert dp_pairs == [(3, 11), (4, 10)]

    # (0, 6) and (3, 11) cross (0 < 3 < 6 < 11), while (7, 10) is nested inside (3, 11)
    nested, cross = split_crossing_pairs([(0, 6), (3, 11), (7, 10)])
    assert nested == [(7, 10)]
    assert cross == [(0, 6), (3, 11)]

    # Lonely-pair filter keeps stacked helix (3, 11)-(4, 10) and removes isolated (0, 6)
    assert filter_lonely_pairs([(0, 6), (3, 11), (4, 10)]) == [(3, 11), (4, 10)]
    assert decode_nolp(logits, seq, threshold=0.20) == [(3, 11), (4, 10)]


def test_sweep_thresholds_fixed_with_wide2d_and_bpp(tmp_path):
    seq = "GGGCUUCGGCCC"
    digest = rna_data.sequence_sha256(seq)
    L = len(seq)
    thermo_dir = tmp_path / "thermo"
    thermo_dir.mkdir()
    bpp = np.zeros((L, L), dtype=np.float32)
    bpp[0, 11] = bpp[11, 0] = 0.9
    np.savez_compressed(thermo_dir / f"{digest}.npz", bpp=bpp)

    data_path = tmp_path / "eval.jsonl"
    data_path.write_text(
        json.dumps(
            {
                "id": "s1",
                "sequence": seq,
                "pairs": [[0, 11]],
                "length": L,
                "split": "eval",
                "family": "tRNA",
                "source_id": "test",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    cfg = {
        "data": {
            "channels": ["bpp"],
            "thermo_dir": str(thermo_dir),
            "eval": {"TS0": {"glob": str(data_path)}},
            "min_sep": 4,
            "use_rinalmo_alphabet": False,
        },
        "model": {
            "backbone": {"type": "stub", "embed_dim": 64, "num_layers": 1, "num_heads": 4},
            "head": {
                "type": "wide2d",
                "kwargs": {
                    "channels": ["s0", "bpp", "distance", "candidate_mask"],
                    "conv_dim": 16,
                    "depth": 1,
                    "base_blocks": 1,
                    "base_conv_dim": 16,
                },
            },
        },
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    model = build_model(cfg["model"])
    ckpt_path = tmp_path / "ckpt.pt"
    torch.save({"model": model.state_dict(), "cfg": cfg, "threshold": 0.2}, ckpt_path)

    out_path = tmp_path / "sweep.json"
    res = subprocess.run(
        [
            sys.executable,
            "scripts/sweep_thresholds.py",
            "--checkpoint",
            str(ckpt_path),
            "--config",
            str(cfg_path),
            "--split",
            "TS0",
            "--out",
            str(out_path),
            "--thresholds",
            "0.10:0.30:0.10",
            "--device",
            "cpu",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(payload["curve"]) == 3
    assert payload["n_rna"] == 1


def test_log_distance_scale_invariance_and_convex_gate_bypass():
    model = build_model(
        {
            "backbone": {"type": "stub", "embed_dim": 64, "num_layers": 1, "num_heads": 4},
            "head": {
                "type": "wide2d",
                "kwargs": {
                    "channels": ["s0", "bpp", "bpp_entropy", "log_distance", "candidate_mask"],
                    "conv_dim": 16,
                    "depth": 2,
                    "base_blocks": 1,
                    "base_conv_dim": 16,
                    "zero_init": True,
                    "fusion_mode": "convex_gate",
                    "gate_init_bias": 2.0,  # high gate (~0.88) to test bypass
                    "s0_dropout_prob": 0.35,
                },
            },
        }
    )
    assert model.data_channels() == ["bpp", "bpp_entropy"]

    # Check exact scale invariance of log_distance across L=40 vs L=160 for span=12
    base_short = torch.zeros((1, 40, 40), dtype=torch.float32)
    base_long = torch.zeros((1, 160, 160), dtype=torch.float32)
    ld_short = model.head._channel_tensor("log_distance", base_logits=base_short, features=None, pair_mask=None)
    ld_long = model.head._channel_tensor("log_distance", base_logits=base_long, features=None, pair_mask=None)
    assert torch.allclose(ld_short[0, 0, 5, 17], ld_long[0, 0, 5, 17], atol=1e-7)

    # Check forward/backward and survival under severe OOD S0 shift (-6.0) when BPP=0.95
    tokens = torch.tensor([[0, 5, 6, 7, 8, 5, 6, 7, 8, 2]], dtype=torch.long)
    lengths = torch.tensor([8], dtype=torch.long)
    padding_mask = torch.zeros_like(tokens, dtype=torch.bool)
    pair_mask = torch.ones((1, 8, 8), dtype=torch.bool)
    eligible = torch.ones((1, 8, 8), dtype=torch.bool)
    bpp = torch.full((1, 8, 8), 0.05, dtype=torch.float32)
    bpp[0, 1, 6] = bpp[0, 6, 1] = 0.95
    ent = torch.full((1, 8, 8), 0.2, dtype=torch.float32)
    channels = torch.stack([bpp, ent], dim=1)

    model.eval()
    diag = model.forward_with_diagnostics(
        tokens,
        lengths=lengths,
        padding_mask=padding_mask,
        channels=channels,
        pair_mask=pair_mask,
        eligible_mask=eligible,
        s0_bias_shift=-6.0,
    )
    assert set(diag.keys()) == {"logits", "base_logits", "prior_logits", "gate", "residual"}
    assert torch.allclose(diag["logits"], diag["logits"].transpose(-1, -2), atol=1e-5)
    # With gate ~ sigmoid(2.0)=0.88 and BPP=0.95 (prior ~ +2.94), shifted s0 (~-6) is rescued > 0
    assert float(diag["logits"][0, 1, 6].detach()) > 0.5

    # Gradient check in training mode
    model.train()
    out = model(
        tokens,
        lengths=lengths,
        padding_mask=padding_mask,
        channels=channels,
        pair_mask=pair_mask,
        eligible_mask=eligible,
    )
    (out ** 2).mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.head.gate_net.parameters())


def test_binary_calibration_metrics():
    probs = np.array([0.9, 0.8, 0.2, 0.1], dtype=np.float64)
    targets = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    cal = binary_calibration_metrics(probs, targets, n_bins=5)
    assert cal["n"] == 4
    assert pytest.approx(cal["ece"], abs=1e-6) == 0.15
    assert pytest.approx(cal["auprc"], abs=1e-6) == 1.0
    assert cal["brier"] < 0.03


def test_convex_gate_prior_scale_bias_soup_and_zerobpp(tmp_path):
    cfg_full = {
        "backbone": {"type": "stub", "embed_dim": 64, "num_layers": 1, "num_heads": 4},
        "head": {
            "type": "wide2d",
            "kwargs": {
                "channels": ["s0", "bpp", "bpp_entropy", "log_distance", "candidate_mask"],
                "conv_dim": 16,
                "depth": 2,
                "base_blocks": 1,
                "base_conv_dim": 16,
                "zero_init": True,
                "fusion_mode": "convex_gate",
                "gate_init_bias": 0.0,
                "s0_dropout_prob": 0.35,
            },
        },
    }
    cfg_zero = {
        "backbone": {"type": "stub", "embed_dim": 64, "num_layers": 1, "num_heads": 4},
        "head": {
            "type": "wide2d",
            "kwargs": {
                **cfg_full["head"]["kwargs"],
                "zero_channels": ["bpp", "bpp_entropy"],
            },
        },
    }
    model = build_model(cfg_full)
    model_zero = build_model(cfg_zero)
    assert model.parameter_counts() == model_zero.parameter_counts()
    assert pytest.approx(float(model.head.prior_scale.item()), abs=1e-7) == 1.0
    assert pytest.approx(float(model.head.prior_bias.item()), abs=1e-7) == 0.0

    # Legacy convex_gate state_dict without prior_scale / prior_bias loads strictly
    legacy_sd = {
        k: v.clone()
        for k, v in model.state_dict().items()
        if k not in ("head.prior_scale", "head.prior_bias")
    }
    model.load_state_dict(legacy_sd, strict=True)

    tokens = torch.tensor([[0, 5, 6, 7, 8, 5, 6, 7, 8, 2]], dtype=torch.long)
    lengths = torch.tensor([8], dtype=torch.long)
    padding_mask = torch.zeros_like(tokens, dtype=torch.bool)
    pair_mask = torch.ones((1, 8, 8), dtype=torch.bool)
    eligible = torch.ones((1, 8, 8), dtype=torch.bool)
    bpp = torch.full((1, 8, 8), 0.1, dtype=torch.float32)
    bpp[0, 1, 6] = bpp[0, 6, 1] = 0.9
    ent = torch.full((1, 8, 8), 0.2, dtype=torch.float32)
    channels = torch.stack([bpp, ent], dim=1)

    model.eval()
    d1 = model.forward_with_diagnostics(
        tokens, lengths=lengths, padding_mask=padding_mask, channels=channels, pair_mask=pair_mask, eligible_mask=eligible
    )
    with torch.no_grad():
        model.head.prior_scale.fill_(1.5)
        model.head.prior_bias.fill_(0.4)
    d2 = model.forward_with_diagnostics(
        tokens, lengths=lengths, padding_mask=padding_mask, channels=channels, pair_mask=pair_mask, eligible_mask=eligible
    )
    raw_l = float(np.log(0.9 / 0.1))
    assert pytest.approx(float(d1["prior_logits"][0, 1, 6].detach()), abs=1e-4) == raw_l
    assert pytest.approx(float(d2["prior_logits"][0, 1, 6].detach()), abs=1e-4) == 1.5 * raw_l + 0.4

    # Gradients flow to both prior_scale and prior_bias
    model.train()
    model.zero_grad()
    out = model(
        tokens, lengths=lengths, padding_mask=padding_mask, channels=channels, pair_mask=pair_mask, eligible_mask=eligible
    )
    (out ** 2).mean().backward()
    assert model.head.prior_scale.grad is not None and abs(float(model.head.prior_scale.grad)) > 0.0
    assert model.head.prior_bias.grad is not None and abs(float(model.head.prior_bias.grad)) > 0.0

    # Soup averaging preserves calibrated prior_scale / prior_bias
    c1 = tmp_path / "ep1.pt"
    c2 = tmp_path / "ep2.pt"
    soup_out = tmp_path / "soup.pt"
    sd1 = {k: v.detach().clone() for k, v in model.state_dict().items()}
    sd2 = {k: v.detach().clone() for k, v in model.state_dict().items()}
    sd1["head.prior_scale"].fill_(1.2)
    sd2["head.prior_scale"].fill_(1.6)
    sd1["head.prior_bias"].fill_(-0.2)
    sd2["head.prior_bias"].fill_(0.4)
    torch.save({"model": sd1, "cfg": {"model": cfg_full}, "threshold": 0.2, "best_score": 0.5}, c1)
    torch.save({"model": sd2, "cfg": {"model": cfg_full}, "threshold": 0.2, "best_score": 0.6}, c2)
    res = subprocess.run(
        [sys.executable, "scripts/soup.py", "--checkpoints", str(c1), str(c2), "--out", str(soup_out)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    sp = torch.load(soup_out, map_location="cpu", weights_only=False)
    assert pytest.approx(float(sp["model"]["head.prior_scale"]), abs=1e-6) == 1.4
    assert pytest.approx(float(sp["model"]["head.prior_bias"]), abs=1e-6) == 0.1


def test_decoupled_convex_gate_v2_and_pdb_parser(tmp_path):
    from scripts.prepare_pdb_benchmark import parse_bpseq

    cfg_v2 = {
        "backbone": {"type": "stub", "embed_dim": 64, "num_layers": 1, "num_heads": 4},
        "head": {
            "type": "wide2d",
            "kwargs": {
                "channels": ["s0", "bpp", "bpp_entropy", "log_distance", "candidate_mask"],
                "conv_dim": 16,
                "depth": 2,
                "base_blocks": 1,
                "base_conv_dim": 16,
                "zero_init": True,
                "fusion_mode": "decoupled_convex_gate",
                "gate_init_bias": 2.0,
                "s0_dropout_prob": 0.30,
                "s0_dropout_prob_end": 0.10,
            },
        },
    }
    model = build_model(cfg_v2)
    # Sequence ResNet input_conv must receive ONLY 3 decoupled sequence/geo channels (s0, log_distance, candidate_mask)
    assert model.head.seq_channels == ("s0", "log_distance", "candidate_mask")
    assert model.head.input_conv.in_channels == 3
    assert model.data_channels() == ["bpp", "bpp_entropy"]
    assert pytest.approx(model.head.set_epoch(1, 15), abs=1e-6) == 0.30
    assert pytest.approx(model.head.set_epoch(15, 15), abs=1e-6) == 0.10

    tokens = torch.tensor([[0, 5, 6, 7, 8, 5, 6, 7, 8, 2]], dtype=torch.long)
    lengths = torch.tensor([8], dtype=torch.long)
    padding_mask = torch.zeros_like(tokens, dtype=torch.bool)
    pair_mask = torch.ones((1, 8, 8), dtype=torch.bool)
    eligible = torch.ones((1, 8, 8), dtype=torch.bool)
    bpp = torch.full((1, 8, 8), 0.05, dtype=torch.float32)
    bpp[0, 1, 6] = bpp[0, 6, 1] = 0.95
    ent = torch.full((1, 8, 8), 0.2, dtype=torch.float32)
    channels = torch.stack([bpp, ent], dim=1)

    model.eval()
    diag = model.forward_with_diagnostics(
        tokens, lengths=lengths, padding_mask=padding_mask, channels=channels, pair_mask=pair_mask, eligible_mask=eligible, s0_bias_shift=-6.0
    )
    assert {"logits", "base_logits", "seq_logits", "prior_logits", "gate", "residual"} <= set(diag.keys())
    assert torch.allclose(diag["logits"], diag["logits"].transpose(-1, -2), atol=1e-5)
    assert float(diag["logits"][0, 1, 6].detach()) > 0.5

    # Training pass with auxiliary seq_logits BCE loss drives gradients to both seq and physics branches
    model.train()
    model.zero_grad()
    diag_tr = model.forward_with_diagnostics(
        tokens, lengths=lengths, padding_mask=padding_mask, channels=channels, pair_mask=pair_mask, eligible_mask=eligible
    )
    loss = (diag_tr["logits"] ** 2).mean() + 0.25 * (diag_tr["seq_logits"] ** 2).mean()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.head.gate_net.parameters())
    assert model.head.prior_scale.grad is not None and abs(float(model.head.prior_scale.grad)) > 0.0

    # Verify 1-based bpseq conversion separates canonical eligible pairs vs noncanonical/short pairs
    bpseq_f = tmp_path / "toy.bpseq"
    bpseq_f.write_text(
        "1 G 10\n2 G 9\n3 C 8\n4 A 5\n5 C 4\n6 A 0\n7 U 0\n8 G 3\n9 U 2\n10 C 1\n",
        encoding="utf-8",
    )
    seq, canon, all_p = parse_bpseq(bpseq_f)
    assert seq == "GGCACAUGUC"
    assert [0, 9] in canon and [1, 8] in canon and [2, 7] in canon
    assert [3, 4] not in canon and [3, 4] in all_p


def test_convex_gate_v2_signed_discrepancy_and_silence():
    cfg_plus = {
        "backbone": {"type": "stub", "embed_dim": 64, "num_layers": 1, "num_heads": 4},
        "head": {
            "type": "wide2d",
            "kwargs": {
                "channels": ["s0", "bpp", "bpp_entropy", "log_distance", "candidate_mask"],
                "conv_dim": 16,
                "depth": 2,
                "base_blocks": 1,
                "base_conv_dim": 16,
                "zero_init": True,
                "fusion_mode": "convex_gate_v2",
                "gate_init_bias": -1.5,
                "s0_dropout_prob": 1.0,
                "s0_silence_prob": 1.0,
                "s0_shift_range": [-4.5, -1.5],
            },
        },
    }
    model = build_model(cfg_plus)
    assert model.head.gate_net[0].in_channels == 10  # 5 raw + 5 signed gate features

    tokens = torch.tensor([[0, 5, 6, 7, 8, 5, 6, 7, 8, 2]], dtype=torch.long)
    lengths = torch.tensor([8], dtype=torch.long)
    padding_mask = torch.zeros_like(tokens, dtype=torch.bool)
    pair_mask = torch.ones((1, 8, 8), dtype=torch.bool)
    eligible = torch.ones((1, 8, 8), dtype=torch.bool)
    bpp = torch.full((1, 8, 8), 0.05, dtype=torch.float32)
    bpp[0, 1, 6] = bpp[0, 6, 1] = 0.95
    ent = torch.full((1, 8, 8), 0.2, dtype=torch.float32)
    channels = torch.stack([bpp, ent], dim=1)

    model.train()
    diag_tr = model.forward_with_diagnostics(
        tokens, lengths=lengths, padding_mask=padding_mask, channels=channels, pair_mask=pair_mask, eligible_mask=eligible
    )
    assert "clean_base_logits" in diag_tr
    # With s0_dropout_prob=1.0 and s0_silence_prob=1.0, s0_used is pure negative silence + Gaussian noise
    assert float(diag_tr["base_logits"][0, 1, 6].mean().detach()) < 0.0 or float(diag_tr["base_logits"].mean().detach()) < 0.0
    loss = (diag_tr["logits"] ** 2).mean() + 0.05 * (diag_tr["clean_base_logits"] ** 2).mean()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.head.gate_net.parameters())
    assert model.head.prior_scale.grad is not None and abs(float(model.head.prior_scale.grad)) > 0.0



