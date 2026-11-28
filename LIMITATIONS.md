# Known Limitations & Planned Supplementary Experiments

In accordance with transparent scientific reporting standards for ICML 2027, this document catalogs the current empirical boundaries of our study alongside concrete supplementary experiments scheduled before final camera-ready submission.

---

## 1. Single-Seed Training Evaluation (`seed=17`)
- **Current Status**: All 20 full 650M 15-epoch end-to-end training runs (`9` ArchiveII folds, `1` bpRNA flagship, `4` bpRNA controlled ablations, and `6` ArchiveII diagnostic ablations) were executed with a fixed random seed (`seed=17`). Sequence-level sampling variance is thoroughly quantified using 10,000-iteration paired bootstrap 95% confidence intervals and two-sided Wilcoxon / Holm–Bonferroni tests (`Tables 1, 3, 6, 8, 9`).
- **Planned Addition**: Replicate the `bpRNA` flagship (`C2TF Full Soup`) and primary ablations (`w/o ConvexGate`, `w/o S0-Dropout`) across seeds `{17, 42, 73}` to report cross-seed optimization means and standard deviations.

## 2. Residual Gap vs. Pure Thermodynamics on Unseen Short Hairpins (`bpRNA-new`)
- **Current Status**: While `C2TF 650M Soup` advances unseen-family accuracy on full-cohort `bpRNA-new` ($n=5{,}401$) by `+16.08 pp` over published RiNALMo (`0.5604` vs. `0.3996`) and `+2.39 pp` over end-to-end additive fusion (`0.5366`), parameter-free `ViennaRNA Centroid` (`0.6302`) and `MXfold2` (`0.6328`) remain ahead by `+6.98` to `+7.24 pp` on sequences with `<0.50` maximum identity to `TR0`.
- **Root Diagnosis & Planned Fix**: Because Eq. (2) only bypasses clipped backbone logits $S^{(0)}_{ij}$ via $(1 - G_{ij})$ while adding the 2D ResNet refinement $R_{ij}$ un-gated, spurious OOD patterns produced by $R_{ij}$ can still shift predictions on unfamiliar folds. We plan to test gating or sequence-level perplexity damping on $R_{ij}$ directly (e.g., scaling $R_{ij}$ by $(1 - \gamma \bar{G})$ or backbone pseudo-perplexity).

## 3. Precision–Recall Conservatism & Missing Auxiliary Supervision on $S^{(0)}$
- **Current Status**: Using a constant prior-exposure rate ($p_{\mathrm{drop}} = 0.35$) yields remarkable negative-logit shift survival (`0.5817` vs. `0.0284` on `bpRNA-new` at $\Delta S_0=-8.0$; `+10.38 pp` on ArchiveII `Telomerase`), yet induces slightly conservative recall on well-represented or pseudoknot-heavy ArchiveII families (9-fold macro Precision `0.7739` vs. Recall `0.6820`; `tmRNA` `0.7045` vs. `w/o ConvexGate 0.7189`). Additionally, supervising only final fused logits $S^{\mathrm{C2TF}}$ allows $S^{(0)}$ to attenuate toward background noise in some runs (cf. `fig7`).
- **Planned Addition**: Benchmark (a) curriculum annealing of `S0-Dropout` over the gradual-unfreezing stages and (b) a lightweight auxiliary BCE loss on $S^{(0)}$ (`L_total = L(S^C2TF) + 0.1 * L(S0)`) to preserve standalone base-head sharpness without sacrificing OOD gate takeover.

## 4. Additional External Neural Baselines & Structural Benchmarks
- **Current Status**: Comparisons currently cover five ViennaRNA partition/MFE variants, MXfold2, and 650M RiNALMo under an identical 0-based evaluator (`MetricAccumulator`) across ArchiveII, bpRNA `TS0`, `bpRNA-new`, and `RFC-CD`.
- **Planned Addition**: Add identically scored evaluations of **UFold**, **sincFold**, **RNA-FM**, LinearPartition-accelerated folding on very long RNAs ($L > 600\text{ nt}$), and experimentally resolved PDB/X-ray crystal RNA benchmarks (e.g., `TS-hard`).

## 5. Multi-GPU / Homogeneous Hardware Re-Audit
- **Current Status**: Training runs executed across heterogeneous GPU nodes under a strictly locked attention kernel (`flash_attn=false`, PyTorch native SDPA, BF16 mixed precision) to avoid cross-kernel drift.
- **Planned Addition**: Re-verify timing benchmarks on a single homogeneous GPU node cluster once multi-seed runs are completed.
