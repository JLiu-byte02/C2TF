# C2TF: Calibrated Convex Thermodynamic Fusion for RNA Secondary Structure Prediction

Official code, configurations, evaluation tables, figures, and camera-ready manuscript for:

> **Beyond Negative-Logit Suppression: Calibrated Convex Thermodynamic Gating for Out-of-Distribution and Pseudoknot-Aware RNA Secondary Structure Prediction**  
> Repository: [`https://github.com/JLiu-byte02/C2TF`](https://github.com/JLiu-byte02/C2TF) · Paper PDF: [`paper/C2TF_ICML2027_Paper.pdf`](paper/C2TF_ICML2027_Paper.pdf)

---

## Overview

Large 650M RNA foundation models (e.g., **RiNALMo**) achieve strong accuracy on in-distribution RNA families (`0.6971` Exact F1 on `bpRNA TS0`), yet suffer a severe **out-of-distribution (OOD) inversion** on unseen families, clan-disjoint splits, and experimental 3D crystal structures (`0.3996` on full `bpRNA-new`, `0.1173` on ArchiveII `Telomerase`, `0.5843` on `RFC-CD`, `0.6697` on `PDB_test`), trailing parameter-free **ViennaRNA Centroid** (`0.6302`, `0.4893`, `0.7044`, `0.7479`) by `8–37 pp`.

**C2TF** resolves **Negative-Logit Suppression** and **Length-Shift Spatial Distortion** through:
1. **Calibrated Convex Thermodynamic Bypass** (`Wide2DHead(fusion_mode="convex_gate")`):
   $$S^{\text{C2TF}}_{ij} = (1 - G_{ij})\operatorname{clip}(S^{(0)}_{ij}, -C, C) + G_{ij}\big(\alpha \operatorname{logit}(B_{ij}) + \beta\big) + R_{ij}$$
   with learnable scalar prior temperature/bias $(\alpha, \beta)$ and a 7-channel uncertainty-aware spatial gate $G_{ij} \in (0, 1)$.
2. **Prior-Exposure Regularization (`S0-Dropout`) + Late-Epoch Weight Soup**: Stochastic negative shifting/scaling of $S^{(0)}$ ($p=0.35$) during training teaches $G_{ij}$ dynamic thermodynamic takeover, while averaging the last three fully unfrozen epochs (13–15) cuts cross-seed OOD variance by `4×` and boosts unseen-family accuracy at zero extra inference cost.
3. **Scale-Invariant Logarithmic Distance (`log_distance`) + Marginal Partition Entropy (`bpp_entropy`)**: Eliminates affine length scaling bias in 2D convolutional filters.

---

## Main Benchmark Results Across 5 Benchmarks (`10,797` RNAs, 33 650M Runs)

All thresholds and checkpoints were frozen strictly on holdout validation splits (`VL0` or fold `valid`, zero test leakage). Under `TR0`-only training, models also have zero exposure to `PDB_test` (`n=116`).

### 1. Cross-Benchmark Comparison Including 3D `PDB_test`, External DL Baselines, & 3-Seed Replications (`Table 2` & `Table 10`)

| Model / Published Baseline | Exposure | `TS0` ($n=1{,}305$) | `bpRNA-new` ($n=5{,}401$) | `RFC-CD` ($n=110$) | `PDB_test` Canon ($n=116$) | `PDB_test` All-3D | `ArchiveII` 9-Fold ($n=3{,}865$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ViennaRNA MFE | Physics DP (Zero-Shot) | 0.4915 | 0.6166 | **0.7233** | 0.7572 | 0.6964 | 0.5625 |
| ViennaRNA Centroid | Physics DP (Zero-Shot) | 0.5091 | 0.6302 | 0.7044 | 0.7479 | 0.6863 | 0.5867 |
| MXfold2 (MixC) | TrainSetAB (Zero PDB) | 0.5502 | **0.6328** | 0.6828 | **0.7898** | **0.7220** | 0.7057 |
| sincFold (v0.16.2)* | bpRNA+ArchII+PDB Union* | 0.8429* | 0.9278* | 0.5750 | 0.8297* | 0.7565* | 0.8791* |
| RNA-FM (`bpRNA` ResNet) | `bpRNA TR0` (Zero PDB) | 0.6608 | 0.6153 | **0.7148** | 0.7533 | 0.6870 | 0.6573 (OOR >1022 nt) |
| RiNALMo 650M Official (`s17`) | `bpRNA TR0` (Zero PDB) | 0.6971 | 0.3996 | 0.5843 | 0.6697 | 0.6101 | 0.7059 |
| RiNALMo Wide2D Seq-Only (`s17`) | `bpRNA TR0` (Zero PDB) | 0.6967 | 0.4370 | 0.5890 | 0.6485 | 0.5897 | — |
| C2TF Single-Best (`3-seed`) | `bpRNA TR0` (Zero PDB) | `0.7086 ± 0.0007` | `0.5466 ± 0.0175` | `0.6725 ± 0.0233` | `0.7207 ± 0.0008` | `0.6583 ± 0.0015` | `0.7093` (`s17`) |
| **C2TF Weight Soup (`3-seed`)** | **`bpRNA TR0` (Zero PDB)** | **`0.7171 ± 0.0014`** | **`0.5618 ± 0.0041`** | **`0.6826 ± 0.0058`** | **`0.7291 ± 0.0113`** | **`0.6665 ± 0.0100`** | **`0.7201`** (`s17`) |

*\*Note: `sincFold v0.16.2` pretrained weights include ArchiveII, bpRNA, and PDB sequences without clan holdout, explaining inflated `bpRNA-new`/`PDB_test` marks alongside its **`-26.79 pp` collapse (`0.5750` vs. `0.8429`)** on strictly clan-disjoint `RFC-CD`.*

### 2. Multi-Seed Bypass & Polar ArchiveII Robustness (`Table 12`, `seeds ∈ {17, 42, 73}`)

| Cohort | Variant | Exact F1 (`mean ± SD`) | Flex F1 (`mean ± SD`) | Stress $\Delta S_0=-8.0$ | ECE (`mean ± SD`) | AUPRC (`mean ± SD`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `bpRNA TS0` ($n=1{,}305$) | **C2TF Weight Soup** | **`0.7171 ± 0.0014`** | **`0.7792 ± 0.0004`** | **`0.6935 ± 0.0031`** | **`0.0009 ± 0.0000`** | **`0.8016 ± 0.0021`** |
| `bpRNA-new` ($n=5{,}401$) | **C2TF Weight Soup** | **`0.5618 ± 0.0041`** | **`0.5839 ± 0.0032`** | **`0.5827 ± 0.0050`** | **`0.0031 ± 0.0003`** | **`0.5388 ± 0.0093`** |
| `bpRNA-new` ($n=5{,}401$) | w/o ConvexGate (Add.) | `0.5401 ± 0.0071` | `0.5667 ± 0.0084` | `0.0301 ± 0.0174` | `0.0044 ± 0.0002` | `0.4918 ± 0.0023` |
| `RFC-CD` ($n=110$) | **C2TF Weight Soup** | **`0.6826 ± 0.0058`** | **`0.7067 ± 0.0067`** | **`0.6937 ± 0.0117`** | **`0.0057 ± 0.0005`** | **`0.7443 ± 0.0115`** |
| `PDB_test` Canon ($n=116$) | **C2TF Weight Soup** | **`0.7291 ± 0.0113`** | **`0.7461 ± 0.0081`** | **`0.7427 ± 0.0077`** | **`0.0066 ± 0.0005`** | **`0.7118 ± 0.0094`** |
| `PDB_test` Canon ($n=116$) | w/o ConvexGate (Add.) | `0.7215 ± 0.0080` | `0.7408 ± 0.0067` | `0.2161 ± 0.0802` | `0.0076 ± 0.0001` | `0.6914 ± 0.0040` |
| `ArchiveII Telomerase` ($n=35$) | **C2TF Weight Soup** | **`0.3918 ± 0.0040`** | **`0.4166 ± 0.0073`** | **`0.4608 ± 0.0039`** | **`0.0011 ± 0.0001`** | **`0.3009 ± 0.0073`** |
| `ArchiveII Telomerase` ($n=35$) | w/o ConvexGate (Add.) | `0.2737 ± 0.0186` | `0.2916 ± 0.0188` | `0.0003 ± 0.0006` | `0.0018 ± 0.0000` | `0.2097 ± 0.0220` |
| `ArchiveII tmRNA` ($n=462$) | **C2TF Weight Soup** | **`0.6967 ± 0.0155`** | **`0.7298 ± 0.0163`** | **`0.6684 ± 0.0196`** | **`0.0015 ± 0.0001`** | **`0.6744 ± 0.0222`** |

### 3. Two-Pole Mechanism & Runtime Scaling Highlights (`Tables 11 & 13`)
- **Why Un-Pinned $S^{(0)}$ Matters (`Table 13`)**: Direct auxiliary BCE supervision on $S^{(0)}$ (`aux_seq_weight = 0.05 / 0.25`) flips in-distribution `base_s0_pos` positive (`-4.88 -> +5.26 / +10.80`) and shrinks `gate_pos_mean` (`0.4537 -> 0.0531`), harming `Telomerase` OOD (`0.3923 -> 0.2559 -> 0.1900`) and $\Delta S_0=-8.0$ survival (`0.4653 -> 0.0853 -> 0.0185`).
- **Inference Efficiency (`Table 11`)**: On an 8 GB BF16 GPU, `C2TF 650M + Greedy` runs at **`54.70 ms / RNA`** (`L=256`, `2,817 MB` peak VRAM vs. `50.42 ms` / `2,549 MB` for sequence-only `RiNALMo`), and scales up to **`L=1,024 nt` in `838.15 ms` (`7,566.1 MB < 8 GB`)**, whereas `RNA-FM` exceeds its `1,022 nt` limit and `MXfold2`/`sincFold` require `21.3 s` / `32.1 s` on CPU (4 threads).

---

## Repository Structure

```text
C2TF/
├── src/                  # Core model (Wide2DHead convex_gate & v2), data, decoders, Nussinov DP, metrics
├── scripts/              # Training, soup averaging, threshold sweeping, diagnostics, PDB & runtime benchmarks
├── configs/              # Portable YAML configs: archiveii/, archiveii_ablations/, bprna/, c2tf_plus/, c2tf_v2/
├── tests/                # CPU unit & end-to-end smoke tests (pytest)
├── paper/                # ICML 2027 LaTeX manuscript (main.tex, references.bib, C2TF_ICML2027_Paper.pdf)
├── results/
│   ├── tables/           # Full CSV & Markdown result tables (Tables 1-13)
│   └── figures/          # 300-DPI publication figures (Figures 1-9)
├── EXPERIMENT_LOG.md     # Chronological Milestone 1-4 audit log across all 33 650M runs
├── LIMITATIONS.md        # Transparent disclosure of empirical boundaries & resolved mechanism ablations
└── environment.yml       # Conda/pip environment specification
```

## Quick Start & Reproducibility

```bash
# 1. Install environment and run unit/smoke tests
conda env create -f environment.yml
conda activate c2tf-rna
pytest

# 2. Precompute symmetric ViennaRNA BPP partition caches
python scripts/cache_thermo.py --datasets-dir data/datasets --out-dir data/thermo/unified

# 3. Train C2TF (650M gradual unfreezing + BF16 + PyTorch SDPA)
python scripts/train.py --config configs/bprna/bprna_c2tf_full_s17.yaml

# 4. Build Weight Soup (epochs 13-15), lock threshold on VL0, and run full diagnostics
python scripts/postprocess_and_diagnose_run.py --run-dir runs/bprna_c2tf_full_s17 --config configs/bprna/bprna_c2tf_full_s17.yaml --soup-epochs 13 14 15 --primary soup
```
