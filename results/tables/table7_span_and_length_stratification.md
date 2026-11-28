### Table 7: Base-Pair Contact Span & Sequence Length Stratification Across bpRNA-new (n=5,401) and ArchiveII (n=3,865)

| Benchmark | Model | Short_4_24_F1 | Mid_25_99_F1 | Long_100p_F1 | Len<=100 | Len101_200 | Len201_400 | Len>400 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bpRNA-new (n=5,401) | ViennaRNA Centroid | 0.6501 | 0.6182 | 0.4727 | 0.6638 | 0.6225 | 0.4348 | 0.5141 |
| bpRNA-new (n=5,401) | MXfold2 | 0.6467 | 0.6094 | 0.4453 | 0.6666 | 0.6269 | 0.4317 | 0.4316 |
| bpRNA-new (n=5,401) | RiNALMo 650M Official-Head | 0.4323 | 0.3476 | 0.1997 | 0.4467 | 0.3709 | 0.2025 | 0.1362 |
| bpRNA-new (n=5,401) | RiNALMo Seq-Only Wide2D | 0.4734 | 0.3928 | 0.2580 | 0.4784 | 0.4139 | 0.2561 | 0.1870 |
| bpRNA-new (n=5,401) | C2TF w/o LogDist & Entropy | 0.5637 | 0.5249 | 0.3819 | 0.5633 | 0.5076 | 0.3857 | 0.3598 |
| bpRNA-new (n=5,401) | C2TF w/o ConvexGate | 0.5684 | 0.5153 | 0.3715 | 0.5738 | 0.5158 | 0.3722 | 0.3505 |
| bpRNA-new (n=5,401) | C2TF 650M Full (Ours) | 0.5966 | 0.5503 | 0.4294 | 0.5866 | 0.5529 | 0.4170 | 0.4111 |
| ArchiveII (n=3,865) | ViennaRNA Centroid | 0.5954 | 0.5244 | 0.6179 | 0.6360 | 0.6354 | 0.5394 | 0.5195 |
| ArchiveII (n=3,865) | MXfold2 | 0.7407 | 0.6546 | 0.7448 | 0.8579 | 0.7720 | 0.6780 | 0.5957 |
| ArchiveII (n=3,865) | C2TF 650M Soup (Ours) | 0.7974 | 0.7289 | 0.7033 | 0.8585 | 0.8244 | 0.7011 | 0.5997 |
