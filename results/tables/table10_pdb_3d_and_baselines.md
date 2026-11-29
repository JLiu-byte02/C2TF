### Table 10: 3D Experimental Crystal Structures (PDB_test, n=116), External DL Baselines, and 3-Seed Replications (seeds 17, 42, 73)

| Model | Exposure | PDB_Canon_ExF1 | PDB_Canon_FlexF1 | PDB_All3D_ExF1 | PDB_ECE | RFC_CD_ExF1 | TS0_ExF1 | bpRNA_new_ExF1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ViennaRNA MFE | Physics DP (Zero-Shot) | 0.7572 | 0.7712 | 0.6964 | — | 0.7233 | 0.4915 | 0.6166 |
| ViennaRNA MEA | Physics DP (Zero-Shot) | 0.7555 | 0.7700 | 0.6938 | — | 0.7136 | 0.5035 | 0.6254 |
| ViennaRNA Centroid | Physics DP (Zero-Shot) | 0.7479 | 0.7619 | 0.6863 | — | 0.7044 | 0.5091 | 0.6302 |
| ViennaRNA BPP Greedy (0.20) | Physics DP (Zero-Shot) | 0.7492 | 0.7655 | 0.6900 | 0.0047 | 0.7019 | 0.4930 | 0.6094 |
| MXfold2 (MixC) | TrainSetAB (Zero PDB) | 0.7898 | 0.8034 | 0.7220 | — | 0.6828 | 0.5502 | 0.6328 |
| sincFold (v0.16.2 Pretrained)* | bpRNA+ArchiveII+PDB Union* | 0.8297 | 0.8354 | 0.7565 | 0.0045 | 0.5750 | 0.8429 | 0.9278 |
| RNA-FM (bpRNA ResNet, VL0=0.35) | bpRNA TR0 Only (Zero PDB) | 0.7533 | 0.7686 | 0.6870 | 0.0055 | 0.7148 | 0.6608 | 0.6153 |
| RiNALMo Official (650M, s17) | bpRNA TR0 Only (Zero PDB) | 0.6697 | 0.6815 | 0.6101 | 0.0093 | 0.5843 | 0.6971 | 0.3996 |
| RiNALMo Seq-Only Wide2D (650M, s17) | bpRNA TR0 Only (Zero PDB) | 0.6485 | 0.6586 | 0.5897 | 0.0083 | 0.5890 | 0.6967 | 0.4370 |
| C2TF Zero-BPP Control (650M, s17) | bpRNA TR0 Only (Zero PDB) | 0.6432 | 0.6634 | 0.5869 | 0.0076 | 0.5820 | 0.6880 | 0.4283 |
| w/o LogDist & Entropy (650M, s17) | bpRNA TR0 Only (Zero PDB) | 0.7331 | 0.7439 | 0.6697 | 0.0061 | 0.6594 | 0.7038 | 0.5289 |
| w/o S0-Dropout (650M, s17) | bpRNA TR0 Only (Zero PDB) | 0.7350 | 0.7510 | 0.6712 | 0.0071 | 0.6688 | 0.7136 | 0.5526 |
| w/o ConvexGate [Additive] (3-seed) | bpRNA TR0 Only (Zero PDB) | 0.7215 ± 0.0080 | 0.7408 ± 0.0067 | 0.6589 ± 0.0072 | 0.0076 ± 0.0001 | 0.6688 ± 0.0206 | 0.7139 ± 0.0012 | 0.5401 ± 0.0071 |
| C2TF Single-Best (650M, 3-seed) | bpRNA TR0 Only (Zero PDB) | 0.7207 ± 0.0008 | 0.7400 ± 0.0024 | 0.6583 ± 0.0015 | 0.0068 ± 0.0005 | 0.6725 ± 0.0233 | 0.7086 ± 0.0007 | 0.5466 ± 0.0175 |
| C2TF Weight Soup (650M, 3-seed) | bpRNA TR0 Only (Zero PDB) | 0.7291 ± 0.0113 | 0.7461 ± 0.0081 | 0.6665 ± 0.0100 | 0.0066 ± 0.0005 | 0.6826 ± 0.0058 | 0.7171 ± 0.0014 | 0.5618 ± 0.0041 |
