# Phase 3A: Spacetime & 4D Clifford Signature Sweep (`N=2500`, seeds `[1, 2, 3]`, `steps=2000`)

| Architecture & Signature | Real Algebra | Params | `s5_seq` Test Final | `oh_pose` Test Final | Mean Time (s) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `dense-swiglu` | Diagonal (1D) | 157,556 | 0.820±0.074 | 0.873±0.103 | 6.6 |
| `geoglu[Cl(3,0) M2(C)]` | $M_2(\mathbb{C})$ (8D) | 156,392 | 0.878±0.100 | 0.891±0.097 | 9.3 |
| `geoglu[Cl(4,0) M2(H)]` | $M_2(\mathbb{H})$ (16D) | 161,048 | 0.837±0.096 | 0.818±0.088 | 7.9 |
| `geoglu[Cl(3,1) M4(R)]` | $M_4(\mathbb{R})$ (16D, Minkowski) | 161,048 | 0.967±0.037 | 0.853±0.057 | 8.6 |
| `geoglu[Cl(1,3) M2(H)]` | $M_2(\mathbb{H})$ (16D, STA) | 161,048 | 0.934±0.021 | 0.898±0.032 | 8.0 |
| `geoglu[Cl(2,2) M4(R)]` | $M_4(\mathbb{R})$ (16D, Neutral) | 161,048 | 0.933±0.031 | 0.899±0.087 | 8.4 |
| `scrambled[D=16]` | Non-associative (16D) | 161,048 | 0.711±0.126 | 0.918±0.102 | 8.3 |
| `sandwich[Cl(3,0)]` | $M_2(\mathbb{C})$ Sandwich | 156,392 | 0.599±0.065 | 0.802±0.070 | 13.2 |
| `sandwich[Cl(4,0)]` | $M_2(\mathbb{H})$ Sandwich | 161,048 | 0.495±0.028 | 0.794±0.058 | 11.6 |
| `sandwich[Cl(3,1)]` | $M_4(\mathbb{R})$ Minkowski Sandwich | 161,048 | 0.565±0.026 | 0.694±0.076 | 10.7 |
| `sandwich[Cl(1,3)]` | $M_2(\mathbb{H})$ STA Sandwich | 161,048 | 0.527±0.048 | 0.697±0.031 | 11.5 |
