### Table 4: Probability Calibration (ECE, Brier, AUPRC) & 5-Point Negative-Logit Suppression Stress Test (ΔS0 in {0, -1.5, -3, -5, -8})

| Benchmark | Model | ECE | Brier | AUPRC | Shift_0.0 | Shift_-1.5 | Shift_-3.0 | Shift_-5.0 | Shift_-8.0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ArchiveII 9-Fold Macro (n=3,865) | ViennaRNA BPP / Centroid | 0.0029 | 0.00380 | 0.5763 | 0.5867 | 0.5867 | 0.5867 | 0.5867 | 0.5867 |
| ArchiveII 9-Fold Macro (n=3,865) | C2TF 650M Weight Soup (Ours) | 0.0018 | 0.00238 | 0.7188 | 0.7201 | 0.7207 | 0.7213 | 0.7235 | 0.7271 |
| ArchiveII Telomerase (OOD, n=35) | w/o ConvexGate (Additive Residual) | 0.0018 | 0.00242 | 0.2195 | 0.2885 | 0.1798 | 0.0938 | 0.0151 | 0.0000 |
| ArchiveII Telomerase (OOD, n=35) | C2TF 650M Weight Soup (Ours) | 0.0010 | 0.00224 | 0.3023 | 0.3923 | 0.3897 | 0.3973 | 0.4189 | 0.4653 |
| bpRNA TS0 (n=1,305) | ViennaRNA BPP / Centroid | 0.0049 | 0.00520 | 0.5031 | 0.5091 | 0.5091 | 0.5091 | 0.5091 | 0.5091 |
| bpRNA TS0 (n=1,305) | RiNALMo 650M Official-Head | 0.0017 | 0.00248 | 0.7578 | 0.6971 | 0.6956 | 0.6721 | 0.6228 | 0.4972 |
| bpRNA TS0 (n=1,305) | C2TF 650M (Weight Soup, Full) | 0.0010 | 0.00223 | 0.7992 | 0.7156 | 0.7163 | 0.7140 | 0.7083 | 0.6907 |
| bpRNA TS0 (n=1,305) | w/o Weight Soup (Single-Best) | 0.0011 | 0.00232 | 0.7859 | 0.7079 | 0.7070 | 0.7035 | 0.6978 | 0.6777 |
| bpRNA TS0 (n=1,305) | w/o S0-Dropout (p_drop = 0.0) | 0.0014 | 0.00232 | 0.7909 | 0.7136 | 0.7076 | 0.6688 | 0.5555 | 0.3769 |
| bpRNA TS0 (n=1,305) | w/o ConvexGate (Additive Residual) | 0.0015 | 0.00233 | 0.7938 | 0.7136 | 0.7118 | 0.6770 | 0.5567 | 0.2868 |
| bpRNA TS0 (n=1,305) | w/o LogDist & Entropy (RelDist+Mask) | 0.0011 | 0.00235 | 0.7851 | 0.7038 | 0.7040 | 0.7021 | 0.6970 | 0.6724 |
| bpRNA TS0 (n=1,305) | C2TF Zero-BPP (Matched Control) | 0.0010 | 0.00250 | 0.7533 | 0.6880 | 0.6862 | 0.6814 | 0.6788 | 0.6633 |
| bpRNA-new OOD (n=5,401) | ViennaRNA BPP / Centroid | 0.0047 | 0.00549 | 0.6353 | 0.6302 | 0.6302 | 0.6302 | 0.6302 | 0.6302 |
| bpRNA-new OOD (n=5,401) | RiNALMo 650M Official-Head | 0.0058 | 0.00697 | 0.3104 | 0.3996 | 0.3668 | 0.3159 | 0.2325 | 0.1185 |
| bpRNA-new OOD (n=5,401) | C2TF 650M (Weight Soup, Full) | 0.0034 | 0.00537 | 0.5354 | 0.5604 | 0.5543 | 0.5507 | 0.5613 | 0.5817 |
| bpRNA-new OOD (n=5,401) | w/o Weight Soup (Single-Best) | 0.0041 | 0.00572 | 0.4954 | 0.5263 | 0.5206 | 0.5174 | 0.5376 | 0.5594 |
| bpRNA-new OOD (n=5,401) | w/o S0-Dropout (p_drop = 0.0) | 0.0042 | 0.00570 | 0.5033 | 0.5526 | 0.5207 | 0.4478 | 0.3354 | 0.2894 |
| bpRNA-new OOD (n=5,401) | w/o ConvexGate (Additive Residual) | 0.0046 | 0.00588 | 0.4913 | 0.5366 | 0.4983 | 0.4142 | 0.2261 | 0.0284 |
| bpRNA-new OOD (n=5,401) | w/o LogDist & Entropy (RelDist+Mask) | 0.0036 | 0.00569 | 0.4995 | 0.5289 | 0.5255 | 0.5240 | 0.5415 | 0.5650 |
| bpRNA-new OOD (n=5,401) | C2TF Zero-BPP (Matched Control) | 0.0045 | 0.00666 | 0.3579 | 0.4283 | 0.4229 | 0.4148 | 0.4147 | 0.4343 |
| RFC-CD Strict (n=110) | ViennaRNA BPP / Centroid | 0.0070 | 0.00861 | 0.7663 | 0.7044 | 0.7044 | 0.7044 | 0.7044 | 0.7044 |
| RFC-CD Strict (n=110) | RiNALMo 650M Official-Head | 0.0086 | 0.00995 | 0.6206 | 0.5843 | 0.5462 | 0.5072 | 0.4396 | 0.3266 |
| RFC-CD Strict (n=110) | C2TF 650M (Weight Soup, Full) | 0.0063 | 0.00834 | 0.7468 | 0.6857 | 0.6770 | 0.6680 | 0.6688 | 0.6997 |
| RFC-CD Strict (n=110) | w/o Weight Soup (Single-Best) | 0.0070 | 0.00871 | 0.7239 | 0.6458 | 0.6399 | 0.6360 | 0.6422 | 0.6631 |
| RFC-CD Strict (n=110) | w/o S0-Dropout (p_drop = 0.0) | 0.0068 | 0.00838 | 0.7387 | 0.6688 | 0.6495 | 0.6144 | 0.5418 | 0.4885 |
| RFC-CD Strict (n=110) | w/o ConvexGate (Additive Residual) | 0.0068 | 0.00827 | 0.7482 | 0.6870 | 0.6654 | 0.6136 | 0.4528 | 0.2256 |
| RFC-CD Strict (n=110) | w/o LogDist & Entropy (RelDist+Mask) | 0.0059 | 0.00826 | 0.7400 | 0.6594 | 0.6591 | 0.6535 | 0.6630 | 0.6749 |
| RFC-CD Strict (n=110) | C2TF Zero-BPP (Matched Control) | 0.0068 | 0.00935 | 0.6587 | 0.5820 | 0.5781 | 0.5683 | 0.5687 | 0.5876 |
