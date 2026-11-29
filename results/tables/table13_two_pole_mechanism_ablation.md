### Table 13: Two-Pole Auxiliary Sequence Supervision Mechanism Ablation (Telomerase OOD vs. tmRNA Pseudoknot, seed=17)

| Holdout_Pole | Variant | aux_seq_weight | Valid_S0_Pos | Valid_S0_Neg | Valid_Gate_Pos | Test_Exact_F1 | Test_Flex_F1 | DP_Exact_F1 | Stress_-8_F1 | ECE | AUPRC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Telomerase (OOD, n=35) | C2TF (convex_gate, canonical) | 0.00 | -4.883 | -9.978 | 0.4537 | 0.3923 | 0.4161 | 0.3901 | 0.4653 | 0.0010 | 0.3023 |
| Telomerase (OOD, n=35) | C2TF+ (convex_gate_v2) | 0.05 | +5.260 | -11.682 | 0.0531 | 0.2559 | 0.2738 | 0.2474 | 0.0853 | 0.0017 | 0.1572 |
| Telomerase (OOD, n=35) | Decoupled-ResNet (annealed) | 0.25 | +10.797 | -7.317 | 0.1308 | 0.1900 | 0.2024 | 0.1737 | 0.0185 | 0.0020 | 0.1801 |
| tmRNA (Pseudoknot, n=462) | C2TF (convex_gate, canonical) | 0.00 | -1.777 | -8.204 | 0.3582 | 0.7045 | 0.7354 | 0.6171 | 0.6683 | 0.0015 | 0.6783 |
| tmRNA (Pseudoknot, n=462) | C2TF+ (convex_gate_v2) | 0.05 | +6.082 | -11.541 | 0.0472 | 0.7082 | 0.7400 | 0.6173 | 0.6380 | 0.0013 | 0.7090 |
