# C2TF ICML 2027 Experiment Log

This log tracks the continuous execution, verification, and diagnostic milestones toward the ICML 2027 submission ([`paper/C2TF_ICML2027_Paper.pdf`](paper/C2TF_ICML2027_Paper.pdf)). All evaluation thresholds and model-selection decisions are locked strictly on validation splits (`valid` / `VL0`) with zero test-set leakage.

---

## Milestone 1: 3D Experimental PDB Benchmark (`PDB_test`) & External Baselines (Completed)

### 1.1 `PDB_test` Benchmark Standardization
- **Cohort**: $n = 116$ experimentally resolved PDB RNA crystal structures (lengths $32\text{--}355$ nt, $2{,}866$ canonical eligible base pairs and $3{,}355$ total 3D base pairs including $489$ non-canonical / short-range interactions).
- **Zero-Leakage Homology Audit against `TR0`**: `108 / 116` RNAs (`93.1%`) exhibit `< 0.80` maximum sequence identity against `bpRNA TR0`.
- **ViennaRNA BPP Caching**: `116 / 116` `.npz` partition caches verified and symmetrized (`0` failures).

### 1.2 Frozen-Threshold Multi-Benchmark Results (Including External DL Baselines)
Full table exported to [`results/tables/table10_pdb_3d_and_baselines.md`](results/tables/table10_pdb_3d_and_baselines.md):

| Model | Training Exposure | PDB Canon Exact F1 | PDB Canon Flex F1 | PDB All-3D Exact F1 | PDB ECE | RFC-CD Exact F1 | TS0 Exact F1 | bpRNA-new Exact F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ViennaRNA MFE` | Physics DP (Zero-Shot) | 0.7572 | 0.7685 | 0.6964 | — | 0.7233 | 0.4915 | 0.6166 |
| `ViennaRNA Centroid` | Physics DP (Zero-Shot) | 0.7479 | 0.7599 | 0.6863 | — | 0.7044 | 0.5091 | 0.6302 |
| `ViennaRNA BPP Greedy` | Threshold 0.20 | 0.7492 | 0.7600 | 0.6900 | 0.0047 | 0.7158 | 0.5074 | 0.6258 |
| `MXfold2 (MixC)` | TrainSetAB (Zero PDB) | **0.7898** | **0.8034** | **0.7220** | — | 0.6828 | 0.5502 | 0.6328 |
| `sincFold (v0.16.2)`* | ArchiveII+bpRNA+PDB Union | 0.8297 | 0.8354 | 0.7565 | 0.0045 | 0.5750 | 0.8429 | 0.9278 |
| `RNA-FM (bpRNA ResNet)` | bpRNA TR0 Only (Zero PDB) | 0.7533 | 0.7686 | 0.6870 | 0.0055 | **0.7148** | 0.6608 | **0.6153** |
| `RiNALMo Official (650M)` | bpRNA TR0 Only (Zero PDB) | 0.6697 | 0.6815 | 0.6101 | 0.0093 | 0.5843 | 0.6971 | 0.3996 |
| `RiNALMo Seq-Only (650M)` | bpRNA TR0 Only (Zero PDB) | 0.6485 | 0.6586 | 0.5897 | 0.0083 | 0.5761 | 0.7131 | 0.4316 |
| `C2TF-v1 Zero-BPP (650M)` | bpRNA TR0 Only (Zero PDB) | 0.6432 | 0.6634 | 0.5869 | 0.0076 | 0.5621 | 0.7082 | 0.4283 |
| `w/o ConvexGate (Additive)` | bpRNA TR0 Only (Zero PDB) | 0.7306 | 0.7485 | 0.6672 | 0.0075 | 0.6844 | 0.7115 | 0.5366 |
| `C2TF-v1 Weight Soup (650M)` | bpRNA TR0 Only (Zero PDB) | 0.7305 | 0.7458 | 0.6664 | 0.0072 | 0.6857 | **0.7156** | 0.5604 |

> *Critical Finding on Generalization vs. Memorization*: Official `sincFold (v0.16.2)` pretrained weights include bpRNA, ArchiveII, and PDB in their training corpus without clan holdout, explaining their high in-corpus scores (`0.8297` on `PDB_test`, `0.9499` on `ArchiveII`, `0.9278` on `bpRNA-new`) alongside a `-26.79 pp` collapse on strictly clan-disjoint `RFC-CD` (`0.5750`). Under matched zero-PDB `TR0` training, `C2TF-v1 Weight Soup` improves 3D `PDB_test` F1 by `+6.08 pp` over published `RiNALMo Official` (`0.7305` vs. `0.6697`) and `+8.73 pp` over capacity-matched `Zero-BPP` (`0.6432`). On ArchiveII (`3,865` RNAs), `RNA-FM (bpRNA ResNet)` achieves `0.6573` 9-family macro F1 (`telomerase=0.3303`, `16s=0.3012`, `23s=0.3285`) compared to `C2TF-v1`'s `0.7201` leave-one-family-out macro F1.

---

## Milestone 2: Mechanism Diagnosis (`Decoupled-ResNet` Failure -> `C2TF+` Signed Gate)

### 2.1 Controlled Mechanism Ablation: Why Naive Decoupling + Annealing Fails OOD (`Telomerase`, `seed=17`)
- **Experiment**: Trained a 15-epoch `650M` variant (`c2tf_v2_arch_telomerase_s17`, `fusion_mode="decoupled_convex_gate"`) that removed `bpp`/`bpp_entropy` from the 2D ResNet, applied `0.25` auxiliary BCE supervision to `L_seq`, and cosine-annealed `S0-Dropout` down from `0.30` to `0.10`.
- **Empirical Outcome (Exact Diagnostic Comparison vs. `C2TF-v1`)**:
  - `Telomerase/valid` (ID, $n=35$ sampled): `base_s0_pos_mean = +10.968`, `seq_stream_pos_mean = +10.031`, `prior_pos_mean = +2.852`, `gate_pos_mean = 0.132`, validation Official Flex-F1 = **`0.9630`**.
  - `Telomerase/test` (OOD, $n=35$): `base_s0_pos_mean = -1.412`, **`seq_stream_pos_mean = -6.419`**, `prior_pos_mean = +1.199`, `gate_pos_mean = 0.299`, yielding Exact F1 = **`0.1900`** (Recall = `0.1385`) and `Shift-8` = **`0.0185`** (vs. `C2TF-v1`: Exact F1 = **`0.3923`**, `Shift-8` = **`0.4653`**, `gate` surging from `0.389 -> 0.718`).
- **Two Root Mechanisms Identified**:
  1. Decoupling the 2D ResNet + strong `aux_seq_weight=0.25` caused the standalone sequence stream to sharpen mild OOD uncertainty (`-1.41`) into strong false-negative confidence (`-6.42`).
  2. Cosine-annealing `S0-Dropout` down to `0.10` in the fully unfrozen epochs (13–15) starved the gate of negative-logit takeover gradients (`G` peaked at `0.366` under $\Delta S_0 = -8.0$ vs. `0.780` in `C2TF-v1`).

### 2.2 `C2TF+` (`convex_gate_v2`): Signed Disagreement Gate + Pure-Silence OOD Prior Exposure
- **Architecture Upgrade**: Retains joint `BPP`-aware 2D spatial refinement $R_{ij}$ and constant `s0_dropout_prob = 0.35`, replaces unsigned discrepancy $|p_{s0} - B|$ with **signed directional discrepancy** $[\operatorname{ReLU}(B - p_{s0}),\, \operatorname{ReLU}(p_{s0} - B)]$ (separating "physics sees missed stem" from "sequence sees non-nested/pseudoknot motif"), injects `s0_silence_prob = 0.50` pure-silence OOD corruption during dropout, and anchors clean `base_logits` with lightweight `aux_seq_weight = 0.05`.
- **Next**: Validate `c2tf_plus_arch_telomerase_s17` and launch 3-seed (`{17, 42, 73}`) flagship & ablation runs across `bpRNA` and polar `ArchiveII` folds.
