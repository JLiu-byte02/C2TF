### Table 10: 3D Experimental Crystal Structures (PDB_test, n=116) & Published External DL Baselines

| Model | Training Exposure | PDB Canon Exact F1 | PDB Canon Flex F1 | PDB All-3D Exact F1 | PDB Canon ECE | RFC-CD Exact F1 | TS0 Exact F1 | bpRNA-new Exact F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ViennaRNA MFE | Physics DP (Zero-Shot) | 0.7572 | 0.7712 | 0.6964 | — | — | — | — |
| ViennaRNA MEA | Physics DP (Zero-Shot) | 0.7555 | 0.7700 | 0.6938 | — | — | — | — |
| ViennaRNA Centroid | Physics DP (Zero-Shot) | 0.7479 | 0.7619 | 0.6863 | — | — | — | — |
| ViennaRNA BPP Greedy (0.20) | Physics DP (Zero-Shot) | 0.7492 | 0.7655 | 0.6900 | 0.0047 | — | — | — |
| MXfold2 (MixC) | TrainSetAB (Zero PDB) | 0.7898 | 0.8034 | 0.7220 | — | 0.6828 | 0.5502 | 0.6328 |
| sincFold (v0.16.2 Pretrained) | bpRNA+ArchiveII+PDB Union* | 0.8297 | 0.8354 | 0.7565 | 0.0045 | 0.5750 | 0.8429 | 0.9278 |
| RNA-FM (bpRNA ResNet, thr=0.35 VL0) | bpRNA TR0 Only (Zero PDB) | 0.7533 | 0.7686 | 0.6870 | 0.0055 | 0.7148 | 0.6608 | 0.6153 |
| RiNALMo Official (650M) | bpRNA TR0 Only (Zero PDB) | 0.6697 | 0.6815 | 0.6101 | 0.0093 | 0.5843 | 0.6971 | 0.3996 |
| RiNALMo Seq-Only (650M) | bpRNA TR0 Only (Zero PDB) | 0.6485 | 0.6586 | 0.5897 | 0.0083 | 0.5761 | 0.7131 | 0.4316 |
| C2TF-v1 Zero-BPP Control (650M) | bpRNA TR0 Only (Zero PDB) | 0.6432 | 0.6634 | 0.5869 | 0.0076 | 0.5621 | 0.7082 | 0.4283 |
| w/o ConvexGate [Additive] (650M) | bpRNA TR0 Only (Zero PDB) | 0.7306 | 0.7485 | 0.6672 | 0.0075 | 0.6844 | 0.7115 | 0.5366 |
| w/o S0-Dropout (650M) | bpRNA TR0 Only (Zero PDB) | 0.7350 | 0.7510 | 0.6712 | 0.0071 | 0.6820 | 0.7145 | 0.5515 |
| w/o LogDist & Entropy (650M) | bpRNA TR0 Only (Zero PDB) | 0.7331 | 0.7439 | 0.6697 | 0.0061 | 0.6852 | 0.7084 | 0.5469 |
| C2TF-v1 Single-Best (650M) | bpRNA TR0 Only (Zero PDB) | 0.7197 | 0.7376 | 0.6566 | 0.0073 | 0.6821 | 0.7135 | 0.5561 |
| C2TF-v1 Weight Soup (650M) | bpRNA TR0 Only (Zero PDB) | 0.7305 | 0.7458 | 0.6664 | 0.0072 | 0.6857 | 0.7156 | 0.5604 |

> *Note: `sincFold (v0.16.2)` official pretrained weights include ArchiveII, bpRNA, and PDB structures during pretraining without clan/family holdout, explaining its high in-corpus `PDB_test` (`0.8297`) score alongside its `-26.79 pp` collapse (`0.5750`) on strictly clan-disjoint `RFC-CD`. All `TR0`-trained neural models (`RNA-FM-ResNet_bpRNA`, `MXfold2`, `RiNALMo`, and `C2TF`) have zero PDB training exposure (`93.1%` of `PDB_test` has `<0.80` identity to `TR0`).*
