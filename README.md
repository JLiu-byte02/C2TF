# C2TF: Calibrated Convex Thermodynamic Fusion for RNA Secondary Structure Prediction

Official code, configurations, evaluation tables, figures, and manuscript for the paper:

> **Beyond Negative-Logit Suppression: Calibrated Convex Thermodynamic Gating for Out-of-Distribution and Pseudoknot-Aware RNA Secondary Structure Prediction**  
> Repository: [`https://github.com/JLiu-byte02/C2TF`](https://github.com/JLiu-byte02/C2TF) · Paper PDF: [`paper/C2TF_ICML2027_Paper.pdf`](paper/C2TF_ICML2027_Paper.pdf)

---

## Overview

Large 650M RNA foundation models (e.g., **RiNALMo**) achieve strong accuracy on in-distribution RNA families (`0.6971` Exact F1 on `bpRNA TS0`), yet suffer a severe **out-of-distribution (OOD) inversion** on unseen families and clan-disjoint test sets (`0.3996` on full `bpRNA-new`, `0.1173` on ArchiveII `Telomerase`, `0.5843` on `RFC-CD`), trailing parameter-free **ViennaRNA Centroid** (`0.6302`, `0.4893`, `0.7044`) by `12–37 pp`.

**C2TF** resolves **Negative-Logit Suppression** and **Length-Shift Spatial Distortion** through:
1. **Calibrated Convex Thermodynamic Bypass** (`Wide2DHead(fusion_mode="convex_gate")`):
   $$S^{\text{C2TF}}_{ij} = (1 - G_{ij})\operatorname{clip}(S^{(0)}_{ij}, -C, C) + G_{ij}\big(\alpha \operatorname{logit}(B_{ij}) + \beta\big) + R_{ij}$$
   with learnable scalar prior temperature/bias $(\alpha, \beta)$ and a 7-channel uncertainty-aware spatial gate $G_{ij} \in (0, 1)$.
2. **Prior-Exposure Regularization (`S0-Dropout`) + Late-Epoch Weight Soup**: Stochastic negative shifting/scaling of $S^{(0)}$ ($p=0.35$) during training teaches $G_{ij}$ dynamic thermodynamic takeover, while averaging the last three fully unfrozen epochs (13–15) cancels masking variance at zero inference overhead.
3. **Scale-Invariant Logarithmic Distance (`log_distance`) + Marginal Partition Entropy (`bpp_entropy`)**: Eliminates affine length scaling bias in 2D convolutional filters.

---

## Main Benchmark Results (Full Cohorts, `seed=17`, Zero Test Leakage)

All thresholds and early-stopping checkpoints were frozen strictly on holdout validation splits (`VL0` or fold `valid`). Metrics compare **C2TF 650M** directly against published baselines (**ViennaRNA**, **MXfold2**, **RiNALMo 650M**) across **10,681 test RNAs**:

| Model / Published Baseline | ArchiveII 9-Fold ($n=3{,}865$) | bpRNA TS0 ($n=1{,}305$) | bpRNA-new ($n=5{,}401$) | RFC-CD ($n=110$) |
| :--- | :---: | :---: | :---: | :---: |
| ViennaRNA MFE | 0.5625 | 0.4915 | 0.6166 | **0.7233** |
| ViennaRNA MEA | 0.5791 | 0.5035 | 0.6254 | 0.7136 |
| ViennaRNA Centroid | 0.5867 | 0.5091 | 0.6302 | 0.7044 |
| MXfold2 (MixC) | 0.7057 | 0.5502 | **0.6328** | 0.6828 |
| RiNALMo 650M Official-Head | 0.7059 | 0.6971 | 0.3996 | 0.5843 |
| RiNALMo 650M + Wide2D (Seq-Only) | — | 0.6967 | 0.4370 | 0.5890 |
| C2TF 650M Single-Best (Ours) | 0.7093 | 0.7079 | 0.5263 | 0.6458 |
| **C2TF 650M Weight Soup (Ours)** | **0.7201** | **0.7156** | **0.5604** | **0.6857** |

### Controlled 650M End-to-End Ablations (`TR0 -> VL0`, `seed=17`)

| Variant | TS0 ExF1 | bpRNA-new ExF1 | RFC-CD ExF1 | Shift `-8.0` (new) | ECE / AUPRC (new) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **C2TF 650M Weight Soup (Full)** | **0.7156** | **0.5604** | 0.6857 | **0.5817** | **0.0034 / 0.5354** |
| w/o Weight Soup (Single-Best) | 0.7079 | 0.5263 | 0.6458 | 0.5594 | 0.0041 / 0.4954 |
| w/o S0-Dropout ($p=0.0$) | 0.7136 | 0.5526 | 0.6688 | 0.2894 | 0.0042 / 0.5033 |
| w/o ConvexGate (Additive Residual) | 0.7136 | 0.5366 | **0.6870** | 0.0284 | 0.0046 / 0.4913 |
| w/o LogDist & Entropy | 0.7038 | 0.5289 | 0.6594 | 0.5650 | 0.0036 / 0.4995 |
| C2TF Zero-BPP (Matched Control) | 0.6880 | 0.4283 | 0.5820 | 0.4343 | 0.0045 / 0.3579 |

---

## Repository Structure

```text
C2TF/
├── src/                  # Core model (Wide2DHead convex_gate), data, decoders, Nussinov DP, metrics
├── scripts/              # Training, soup averaging, threshold sweeping, diagnostics & plotting
├── configs/              # Portable YAML configs for ArchiveII (9 folds + 6 ablations) & bpRNA (5 runs)
├── tests/                # CPU unit & end-to-end smoke tests (pytest)
├── paper/                # ICML 2027 LaTeX manuscript (main.tex, references.bib, compiled PDF)
├── results/
│   ├── tables/           # Full CSV & Markdown result tables (Tables 1-9)
│   └── figures/          # 300-DPI publication figures (Figures 1-8)
├── LIMITATIONS.md        # Detailed disclosure of open limitations & planned supplementary runs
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

## Known Limitations & Planned Supplementary Experiments

For full reviewer transparency, current experimental boundaries (single-seed `seed=17`, residual `-6.98 pp` OOD gap vs. pure physics on `<0.50` identity hairpins, precision-recall trade-off from fixed `S0-Dropout`, and planned additional baselines `UFold` / `sincFold` / `RNA-FM` / PDB structures) are documented in detail in [`LIMITATIONS.md`](LIMITATIONS.md) and Section 6 of the paper.
