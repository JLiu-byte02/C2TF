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
- **Architecture Tested**: Retains joint `BPP`-aware 2D spatial refinement $R_{ij}$ and constant `s0_dropout_prob = 0.35`, replaces unsigned discrepancy $|p_{s0} - B|$ with **signed directional discrepancy** $[\operatorname{ReLU}(B - p_{s0}),\, \operatorname{ReLU}(p_{s0} - B)]$ (separating "physics sees missed stem" from "sequence sees non-nested/pseudoknot motif"), injects `s0_silence_prob = 0.50` pure-silence OOD corruption during dropout, and anchors clean `base_logits` with lightweight `aux_seq_weight = 0.05`.

### 2.3 Controlled OOD Mechanism Comparison (`Telomerase`, `seed=17`, Weight Soup)
Comparing three end-to-end 650M formulations trained on identical ArchiveII `Telomerase` holdout splits (`n=3{,}447` train, `n=383` valid lock, `n=35` OOD test):

| Variant (`convex_gate` Family) | Valid Lock Flex-F1 | Telomerase ExF1 | Flex-F1 | Exact DP F1 | ECE | AUPRC | Stress $\Delta S_0=-8.0$ (Mean / Hi-BPP Gate) | Valid `base_s0` Pos/Neg | Valid `gate` Pos/Neg |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C2TF-v1` (`convex_gate`, canonical)** | 0.9603 | **0.3923** | **0.4161** | **0.3901** | **0.0010** | **0.3023** | **0.4653** (`0.780 / 0.718`) | `-4.883 / -9.978` | `0.4537 / 0.6029` |
| `C2TF+` (`convex_gate_v2`, `aux=0.05`) | 0.9620 | 0.2559 | 0.2738 | 0.2474 | 0.0017 | 0.1572 | 0.0853 (`0.359 / 0.327`) | `+5.260 / -11.682` | `0.0531 / 0.3572` |
| `Decoupled-ResNet` (`aux=0.25`, annealed) | **0.9659** | 0.1900 | 0.2024 | 0.1737 | 0.0020 | 0.1801 | 0.0185 (`0.346 / 0.366`) | `+10.797 / -7.317` | `0.1308 / 0.1691` |

- **Scientific Insight**: Even lightweight direct BCE supervision on `base_logits` (`aux_seq_weight = 0.05` in `C2TF+`) flips validation positive `base_s0` logits from `-4.883` (`C2TF-v1`) to `+5.260`, causing the gate on in-distribution positive pairs to collapse to `0.0531` (vs. `0.4537` in `C2TF-v1`). Consequently, while `C2TF+` recovers `+6.59 pp` over `Decoupled-ResNet` (`0.2559` vs. `0.1900`), **canonical un-pinned `C2TF-v1` (`convex_gate`) remains strictly superior on severe OOD generalization (`+13.64 pp` on `Telomerase` and `+38.00 pp` under $\Delta S_0=-8.0$)**. Because `C2TF-v1` never pins `S^{(0)}` independently to binary ground truth, its gate stays well-balanced (`0.454` ID, rising to `0.780` under suppression).

### 2.4 Two-Pole `aux_seq_weight` Ablation (`Telomerase` OOD vs. `tmRNA` PK, `seed=17`, Weight Soup)
| Holdout Fold (Pole) | Variant | `aux_seq_weight` | Valid `base_s0` Pos/Neg | Valid `gate` Pos/Neg | Test Exact F1 | Test Flex F1 | DP Exact F1 | Stress $\Delta S_0=-8.0$ | ECE | AUPRC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Telomerase` (OOD, $n=35$) | **`C2TF-v1` (`convex_gate`)** | `0.00` | `-4.883 / -9.978` | `0.4537 / 0.6029` | **0.3923** | **0.4161** | **0.3901** | **0.4653** | **0.0010** | **0.3023** |
| `Telomerase` (OOD, $n=35$) | `C2TF+` (`convex_gate_v2`) | `0.05` | `+5.260 / -11.682` | `0.0531 / 0.3572` | 0.2559 | 0.2738 | 0.2474 | 0.0853 | 0.0017 | 0.1572 |
| `Telomerase` (OOD, $n=35$) | `Decoupled-ResNet` | `0.25` | `+10.797 / -7.317` | `0.1308 / 0.1691` | 0.1900 | 0.2024 | 0.1737 | 0.0185 | 0.0020 | 0.1801 |
| `tmRNA` (PK, $n=462$) | `C2TF-v1` (`convex_gate`) | `0.00` | `-1.777 / -8.204` | `0.3582 / 0.5462` | 0.7045 | 0.7354 | 0.6171 | **0.6683** | 0.0015 | 0.6783 |
| `tmRNA` (PK, $n=462$) | **`C2TF+` (`convex_gate_v2`)** | `0.05` | `+6.082 / -11.541` | `0.0472 / 0.4337` | **0.7082** | **0.7400** | **0.6173** | 0.6380 | **0.0013** | **0.7090** |

### 2.5 Cross-Model Inference Latency & Peak VRAM Scaling ($L \in [64, 1024]$)
Exported full length-scaling benchmark to [`results/tables/table11_runtime_and_memory.md`](results/tables/table11_runtime_and_memory.md):
- At $L=256$ nt on an 8 GB BF16 GPU, `C2TF 650M + Greedy` runs in **`54.70 ms`** (`2,817.0 MB` peak VRAM; `50.42 ms` / `2,549.0 MB` for sequence-only `RiNALMo 650M`), vs. `103.21 ms` for `ViennaRNA Centroid (CPU 4T)`, `1,088.38 ms` for `RNA-FM (CPU 4T)`, `1,993.16 ms` for `sincFold (CPU 4T)`, and `2,963.69 ms` for `MXfold2 (CPU 4T)`.
- At $L=1024$ nt, `RNA-FM` fails (`>1022` nt limit) and `sincFold (CPU)` takes `32.10 s`, whereas `C2TF 650M + Greedy` fits comfortably in **`7,566.1 MB`** (`< 8 GB`) and finishes in `838.15 ms` (`1,884.60 ms` with Exact Nussinov DP).

---

## Milestone 3: Polar ArchiveII 3-Seed Completion (`seeds = 17, 42, 73`, Weight Soup)
All 6 additional Polar ArchiveII 650M runs (`Telomerase` + `tmRNA` across `seeds 42, 73`) completed with zero test-set leakage (`threshold` & `soup_selection_lock` frozen strictly on `valid`):

| Fold & Model | Exact F1 (`mean ± SD`) | Flex F1 (`mean ± SD`) | Exact DP F1 (`mean ± SD`) | Stress $\Delta S_0=-8.0$ | ECE (`mean ± SD`) | AUPRC (`mean ± SD`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Telomerase` — **`C2TF Full`** | **`0.3918 ± 0.0040`** | **`0.4166 ± 0.0073`** | **`0.3943 ± 0.0144`** | **`0.4608 ± 0.0039`** | **`0.0011 ± 0.0001`** | **`0.3009 ± 0.0073`** |
| `Telomerase` — `w/o ConvexGate` | `0.2737 ± 0.0186` | `0.2916 ± 0.0188` | `0.2758 ± 0.0173` | `0.0003 ± 0.0006` | `0.0018 ± 0.0000` | `0.2097 ± 0.0220` |
| `tmRNA` — **`C2TF Full`** | **`0.6967 ± 0.0155`** | **`0.7298 ± 0.0163`** | `0.6080 ± 0.0104` | **`0.6684 ± 0.0196`** | **`0.0015 ± 0.0001`** | **`0.6744 ± 0.0222`** |

- Across 3 independent seeds on `Telomerase`, `C2TF Full` outperforms `w/o ConvexGate` by **`+11.81 pp`** clean Exact F1 with `4.7×` lower cross-seed variance (`SD = 0.0040` vs. `0.0186`) and **`+46.05 pp`** under $\Delta S_0=-8.0$.
- **In Progress**: Completing 3-seed `bpRNA` + `PDB_test` evaluation (`bprna_c2tf_full_s{42,73}`, `bprna_c2tf_wo_convex_gate_s{42,73}`).
