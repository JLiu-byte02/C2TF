### Table 5: Decoder Comparison (Greedy vs. Greedy+noLP vs. Exact Nussinov DP) & Pseudoknot Expressivity Analysis

| Cohort | Model | Greedy_ExF1 | noLP_ExF1 | ExactDP_ExF1 | Crossing_Pair_Recall | NonNested_Pred_Rate |
| --- | --- | --- | --- | --- | --- | --- |
| ArchiveII 9-Fold (n=3,865) | ViennaRNA BPP / Centroid | 0.5710 | 0.5758 | 0.5693 | 0.3427 | 0.0000 |
| ArchiveII 9-Fold (n=3,865) | MXfold2 (Nested DP) | — | — | 0.7057 | 0.4803 | 0.0000 |
| ArchiveII 9-Fold (n=3,865) | C2TF 650M Weight Soup (Ours) | 0.7201 | 0.7203 | 0.7118 | 0.6938 | 0.3974 |
| ArchiveII tmRNA PK Fold (n=462) | C2TF 650M Weight Soup (Ours) | 0.7045 | 0.7089 | 0.6171 | 0.7350 | 0.9892 |
| bpRNA TS0 (n=1,305) | C2TF 650M Weight Soup (Ours) | 0.7156 | 0.7149 | 0.7124 | 0.7144 | 0.2751 |
| bpRNA TS0 (n=1,305) | w/o Weight Soup (Single-Best) | 0.7079 | 0.7054 | 0.7058 | 0.7015 | 0.2981 |
| bpRNA TS0 (n=1,305) | w/o ConvexGate (Additive Residual) | 0.7136 | 0.7139 | 0.7136 | 0.7079 | 0.3119 |
| bpRNA-new (n=5,401) | C2TF 650M Weight Soup (Ours) | 0.5604 | 0.5628 | 0.5619 | — | 0.3992 |
| bpRNA-new (n=5,401) | w/o Weight Soup (Single-Best) | 0.5263 | 0.5278 | 0.5263 | — | 0.4208 |
| bpRNA-new (n=5,401) | w/o ConvexGate (Additive Residual) | 0.5366 | 0.5401 | 0.5412 | — | 0.4532 |
| RFC-CD (n=110) | C2TF 650M Weight Soup (Ours) | 0.6857 | 0.6823 | 0.6850 | — | 0.1182 |
| RFC-CD (n=110) | w/o Weight Soup (Single-Best) | 0.6458 | 0.6413 | 0.6375 | — | 0.1636 |
| RFC-CD (n=110) | w/o ConvexGate (Additive Residual) | 0.6870 | 0.6859 | 0.6950 | — | 0.2182 |
