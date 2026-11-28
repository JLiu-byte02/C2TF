### Table 9: Controlled ArchiveII 650M End-to-End Diagnostic Ablations (Weight Soup, seed=17)

| Diagnostic_Fold | Variant | Exact_F1 | Flex_F1 | ExactDP_F1 | Shift_-8.0_F1 | ECE | C2TF_Gain_pp_95CI | Wilcoxon_p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Telomerase (OOD, n=35) | C2TF 650M Soup (Full) | 0.3923 | 0.4161 | 0.3901 | 0.4653 | 0.0010 | Ref | — |
| Telomerase (OOD, n=35) | w/o ConvexGate (Additive Residual) | 0.2885 | 0.3074 | 0.2876 | 0.0000 | 0.0018 | +10.38 [+7.37, +13.48] | 8.63e-08 |
| Telomerase (OOD, n=35) | w/o LogDist & Entropy (RelDist+Mask) | 0.4028 | 0.4254 | 0.3931 | 0.4657 | 0.0011 | -1.05 [-3.73, +1.74] | 3.10e-01 |
| tmRNA (Pseudoknot, n=462) | C2TF 650M Soup (Full) | 0.7045 | 0.7354 | 0.6171 | 0.6683 | 0.0015 | Ref | — |
| tmRNA (Pseudoknot, n=462) | w/o ConvexGate (Additive Residual) | 0.7189 | 0.7510 | 0.6285 | 0.1722 | 0.0015 | -1.44 [-1.89, -0.97] | 7.24e-11 |
| tmRNA (Pseudoknot, n=462) | w/o LogDist & Entropy (RelDist+Mask) | 0.6890 | 0.7212 | 0.6142 | 0.6669 | 0.0016 | +1.55 [+1.10, +2.02] | 5.48e-12 |
| 16S rRNA (Long, n=67) | C2TF 650M Soup (Full) | 0.7038 | 0.7160 | 0.7150 | 0.6934 | 0.0015 | Ref | — |
| 16S rRNA (Long, n=67) | w/o ConvexGate (Additive Residual) | 0.7048 | 0.7174 | 0.7141 | 0.2694 | 0.0015 | -0.09 [-1.17, +1.01] | 6.16e-01 |
| 16S rRNA (Long, n=67) | w/o LogDist & Entropy (RelDist+Mask) | 0.7211 | 0.7351 | 0.7273 | 0.7126 | 0.0017 | -1.73 [-3.06, -0.44] | 1.36e-02 |
