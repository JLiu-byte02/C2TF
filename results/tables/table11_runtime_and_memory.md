### Table 11: Cross-Model Inference Latency (ms/RNA) and Peak GPU Memory (MB) Scaling Across L in [64, 1024]

| Method | Hardware | L=64_ms | L=128_ms | L=256_ms | L=384_ms | L=512_ms | L=768_ms | L=1024_ms | VRAM_L=256_MB | VRAM_L=512_MB | VRAM_L=1024_MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ViennaRNA (Centroid, CPU 4T) | CPU (4 threads) | 4.93 | 20.46 | 103.21 | 290.22 | 605.40 | 1743.34 | 3784.54 | 0.0 (CPU) | 0.0 (CPU) | 0.0 (CPU) |
| MXfold2 (MixC, CPU 4T) | CPU (4 threads) | 2109.37 | 2114.13 | 2963.69 | 4304.06 | 6291.41 | 12417.45 | 21314.73 | 0.0 (CPU) | 0.0 (CPU) | 0.0 (CPU) |
| sincFold (v0.16.2, CPU 4T) | CPU (4 threads) | 116.26 | 448.53 | 1993.16 | 4494.76 | 7984.27 | 18309.56 | 32100.04 | 0.0 (CPU) | 0.0 (CPU) | 0.0 (CPU) |
| RNA-FM (bpRNA ResNet, CPU 4T) | CPU (4 threads) | 150.53 | 338.80 | 1088.38 | 2375.29 | 4388.40 | 11718.71 | OOR (>1022 nt) | 0.0 (CPU) | 0.0 (CPU) | 0.0 (CPU) |
| RiNALMo 650M + Greedy (BF16) | 8 GB GPU (BF16) | 27.68 | 33.78 | 50.42 | 80.27 | 117.58 | 221.14 | 354.05 | 2549.0 | 2702.4 | 3301.6 |
| C2TF 650M + Greedy (BF16, NN+Dec) | 8 GB GPU (BF16) | 29.68 | 35.30 | 54.70 | 88.65 | 133.64 | 257.47 | 838.15 | 2817.0 | 3768.6 | 7566.1 |
| C2TF 650M + Exact DP (BF16, NN+Dec) | 8 GB GPU (BF16) | 32.81 | 48.58 | 110.39 | 218.75 | 374.46 | 828.89 | 1884.60 | 2817.0 | 3768.6 | 7566.1 |
