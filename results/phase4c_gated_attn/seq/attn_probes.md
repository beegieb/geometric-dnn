# Attention Probe: `diag-res-gate + swiglu` on `s5_seq`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`DenseSwiGLUFFN`)
### Layer 0 Attention (`diag-res-gate`) — Live `[Q, C]` commutator ratio: mean `0.399`, weighted `0.409` (random `0.431`)
- Learned residual gates `alpha_h` (mean |α|=`0.110`, max |α|=`0.152`): `[-0.148, -0.135, +0.149, -0.027, -0.131, -0.004, +0.152, -0.133]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.123 | 0.348 | 0.347 | 0.182 | 0.470 | 0.540 |
| `k` | 0.087 | 0.444 | 0.338 | 0.132 | 0.425 | 0.590 |
| `v` | 0.146 | 0.377 | 0.356 | 0.121 | 0.502 | 0.606 |
| `context` | 0.129 | 0.366 | 0.377 | 0.128 | 0.506 | 0.592 |
| `composed` | 0.132 | 0.366 | 0.374 | 0.128 | 0.506 | 0.588 |

- Residual grade energy: `[0.088 | 0.373 | 0.351 | 0.188]`, even `0.439`, versor res `0.563`

## Layer 1 (`DenseSwiGLUFFN`)
### Layer 1 Attention (`diag-res-gate`) — Live `[Q, C]` commutator ratio: mean `0.408`, weighted `0.411` (random `0.431`)
- Learned residual gates `alpha_h` (mean |α|=`0.164`, max |α|=`0.369`): `[+0.369, -0.183, -0.150, -0.097, +0.207, +0.125, -0.101, +0.080]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.150 | 0.297 | 0.410 | 0.142 | 0.560 | 0.627 |
| `k` | 0.120 | 0.322 | 0.417 | 0.141 | 0.537 | 0.636 |
| `v` | 0.141 | 0.449 | 0.311 | 0.099 | 0.452 | 0.587 |
| `context` | 0.141 | 0.371 | 0.369 | 0.118 | 0.510 | 0.578 |
| `composed` | 0.130 | 0.373 | 0.371 | 0.126 | 0.501 | 0.571 |

- Residual grade energy: `[0.106 | 0.348 | 0.354 | 0.192]`, even `0.460`, versor res `0.581`

## Layer 2 (`DenseSwiGLUFFN`)
### Layer 2 Attention (`diag-res-gate`) — Live `[Q, C]` commutator ratio: mean `0.420`, weighted `0.420` (random `0.431`)
- Learned residual gates `alpha_h` (mean |α|=`0.172`, max |α|=`0.331`): `[-0.321, -0.009, -0.331, +0.064, -0.269, -0.054, -0.021, +0.305]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.094 | 0.376 | 0.399 | 0.131 | 0.492 | 0.556 |
| `k` | 0.124 | 0.371 | 0.363 | 0.142 | 0.487 | 0.591 |
| `v` | 0.107 | 0.319 | 0.361 | 0.213 | 0.468 | 0.541 |
| `context` | 0.107 | 0.328 | 0.363 | 0.201 | 0.471 | 0.537 |
| `composed` | 0.104 | 0.332 | 0.366 | 0.198 | 0.470 | 0.525 |

- Residual grade energy: `[0.066 | 0.415 | 0.420 | 0.098]`, even `0.486`, versor res `0.522`


# Attention Probe: `geo-gate[Cl(3,0)] + swiglu` on `s5_seq`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`DenseSwiGLUFFN`)
### Layer 0 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.401`, weighted `0.409` (random `0.431`)
- Learned residual gates `alpha_h` (mean |α|=`0.126`, max |α|=`0.260`): `[-0.145, +0.172, -0.260, -0.001, +0.240, +0.029, -0.111, -0.051]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.198 | 0.436 | 0.231 | 0.135 | 0.429 | 0.608 |
| `k` | 0.104 | 0.480 | 0.270 | 0.145 | 0.375 | 0.564 |
| `v` | 0.123 | 0.372 | 0.391 | 0.115 | 0.513 | 0.596 |
| `context` | 0.136 | 0.374 | 0.374 | 0.116 | 0.510 | 0.588 |
| `composed` | 0.133 | 0.373 | 0.377 | 0.117 | 0.510 | 0.591 |

- Residual grade energy: `[0.106 | 0.413 | 0.335 | 0.146]`, even `0.442`, versor res `0.578`

## Layer 1 (`DenseSwiGLUFFN`)
### Layer 1 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.410`, weighted `0.405` (random `0.431`)
- Learned residual gates `alpha_h` (mean |α|=`0.196`, max |α|=`0.357`): `[+0.048, -0.357, +0.042, -0.234, -0.224, +0.194, +0.285, +0.185]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.148 | 0.302 | 0.425 | 0.125 | 0.573 | 0.607 |
| `k` | 0.117 | 0.337 | 0.418 | 0.129 | 0.535 | 0.604 |
| `v` | 0.145 | 0.325 | 0.399 | 0.130 | 0.545 | 0.582 |
| `context` | 0.141 | 0.327 | 0.405 | 0.127 | 0.546 | 0.583 |
| `composed` | 0.141 | 0.323 | 0.409 | 0.127 | 0.550 | 0.588 |

- Residual grade energy: `[0.113 | 0.405 | 0.349 | 0.133]`, even `0.463`, versor res `0.582`

## Layer 2 (`DenseSwiGLUFFN`)
### Layer 2 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.406`, weighted `0.403` (random `0.431`)
- Learned residual gates `alpha_h` (mean |α|=`0.344`, max |α|=`0.463`): `[+0.429, +0.227, +0.229, +0.433, +0.348, +0.209, +0.463, -0.417]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.128 | 0.337 | 0.382 | 0.153 | 0.510 | 0.613 |
| `k` | 0.098 | 0.346 | 0.428 | 0.127 | 0.527 | 0.647 |
| `v` | 0.106 | 0.369 | 0.373 | 0.153 | 0.478 | 0.597 |
| `context` | 0.107 | 0.372 | 0.353 | 0.168 | 0.460 | 0.592 |
| `composed` | 0.110 | 0.375 | 0.357 | 0.159 | 0.466 | 0.604 |

- Residual grade energy: `[0.083 | 0.405 | 0.414 | 0.097]`, even `0.498`, versor res `0.550`


# Attention Probe: `sandwich-gate[Cl(3,0)] + swiglu` on `s5_seq`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`DenseSwiGLUFFN`)
### Layer 0 Attention (`sandwich-gate`) — Live `[Q, C]` commutator ratio: mean `0.426`, weighted `0.416` (random `0.431`)
- Learned residual gates `alpha_h` (mean |α|=`0.133`, max |α|=`0.284`): `[-0.198, -0.173, -0.116, -0.284, -0.012, +0.221, +0.043, +0.019]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.112 | 0.382 | 0.370 | 0.137 | 0.482 | 0.573 |
| `k` | 0.103 | 0.458 | 0.303 | 0.137 | 0.406 | 0.563 |
| `v` | 0.100 | 0.368 | 0.419 | 0.113 | 0.518 | 0.589 |
| `context` | 0.111 | 0.358 | 0.413 | 0.117 | 0.525 | 0.594 |
| `composed` | 0.096 | 0.369 | 0.431 | 0.103 | 0.527 | 0.585 |

- Residual grade energy: `[0.104 | 0.408 | 0.370 | 0.117]`, even `0.475`, versor res `0.582`

## Layer 1 (`DenseSwiGLUFFN`)
### Layer 1 Attention (`sandwich-gate`) — Live `[Q, C]` commutator ratio: mean `0.391`, weighted `0.409` (random `0.431`)
- Learned residual gates `alpha_h` (mean |α|=`0.217`, max |α|=`0.381`): `[-0.381, -0.078, -0.286, +0.085, -0.362, -0.272, +0.210, -0.062]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.159 | 0.366 | 0.310 | 0.165 | 0.470 | 0.586 |
| `k` | 0.086 | 0.391 | 0.411 | 0.111 | 0.498 | 0.581 |
| `v` | 0.141 | 0.311 | 0.431 | 0.117 | 0.572 | 0.570 |
| `context` | 0.147 | 0.302 | 0.416 | 0.136 | 0.563 | 0.577 |
| `composed` | 0.129 | 0.318 | 0.435 | 0.118 | 0.564 | 0.575 |

- Residual grade energy: `[0.116 | 0.394 | 0.363 | 0.127]`, even `0.479`, versor res `0.581`

## Layer 2 (`DenseSwiGLUFFN`)
### Layer 2 Attention (`sandwich-gate`) — Live `[Q, C]` commutator ratio: mean `0.369`, weighted `0.369` (random `0.431`)
- Learned residual gates `alpha_h` (mean |α|=`0.382`, max |α|=`0.435`): `[-0.314, -0.396, -0.343, -0.403, -0.388, -0.366, -0.435, -0.408]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.203 | 0.347 | 0.290 | 0.160 | 0.494 | 0.587 |
| `k` | 0.177 | 0.413 | 0.257 | 0.153 | 0.434 | 0.608 |
| `v` | 0.169 | 0.357 | 0.300 | 0.174 | 0.469 | 0.589 |
| `context` | 0.157 | 0.365 | 0.302 | 0.176 | 0.459 | 0.585 |
| `composed` | 0.091 | 0.430 | 0.368 | 0.111 | 0.459 | 0.581 |

- Residual grade energy: `[0.075 | 0.381 | 0.442 | 0.102]`, even `0.517`, versor res `0.564`


# Attention Probe: `geo-gate[Cl(3,1)] + swiglu` on `s5_seq`

- Random Gaussian baselines (`Cl(3, 1)`): versor residual `0.907`, commutator ratio `0.485`

## Layer 0 (`DenseSwiGLUFFN`)
### Layer 0 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.448`, weighted `0.456` (random `0.485`)
- Learned residual gates `alpha_h` (mean |α|=`0.166`, max |α|=`0.254`): `[-0.254, -0.206, +0.070, -0.134]`
| Attn Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.111 | 0.266 | 0.337 | 0.216 | 0.071 | 0.518 | 0.943 | 0.171 | 0.120 | 0.305 | 0.600 |
| `k` | 0.066 | 0.254 | 0.360 | 0.258 | 0.062 | 0.488 | 0.940 | 0.170 | 0.071 | 0.321 | 0.571 |
| `v` | 0.057 | 0.243 | 0.329 | 0.320 | 0.051 | 0.437 | 0.890 | 0.245 | 0.180 | 0.385 | 0.535 |
| `context` | 0.069 | 0.236 | 0.327 | 0.316 | 0.051 | 0.447 | 0.888 | 0.221 | 0.155 | 0.357 | 0.560 |
| `composed` | 0.069 | 0.237 | 0.329 | 0.316 | 0.050 | 0.448 | 0.886 | 0.218 | 0.139 | 0.362 | 0.558 |

- Residual grade energy: `[0.047 | 0.249 | 0.402 | 0.252 | 0.049]`, even `0.499`, versor res `0.910`

## Layer 1 (`DenseSwiGLUFFN`)
### Layer 1 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.484`, weighted `0.484` (random `0.485`)
- Learned residual gates `alpha_h` (mean |α|=`0.277`, max |α|=`0.386`): `[-0.360, +0.386, -0.199, +0.163]`
| Attn Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.083 | 0.214 | 0.384 | 0.216 | 0.103 | 0.570 | 0.936 | 0.451 | 0.421 | 0.551 | 0.439 |
| `k` | 0.036 | 0.216 | 0.386 | 0.247 | 0.115 | 0.537 | 0.947 | 0.375 | 0.330 | 0.469 | 0.445 |
| `v` | 0.051 | 0.213 | 0.406 | 0.277 | 0.052 | 0.510 | 0.917 | 0.240 | 0.165 | 0.366 | 0.546 |
| `context` | 0.050 | 0.229 | 0.375 | 0.288 | 0.059 | 0.484 | 0.911 | 0.222 | 0.150 | 0.337 | 0.521 |
| `composed` | 0.049 | 0.229 | 0.385 | 0.278 | 0.058 | 0.492 | 0.913 | 0.217 | 0.147 | 0.328 | 0.516 |

- Residual grade energy: `[0.049 | 0.241 | 0.381 | 0.264 | 0.065]`, even `0.495`, versor res `0.915`

## Layer 2 (`DenseSwiGLUFFN`)
### Layer 2 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.466`, weighted `0.472` (random `0.485`)
- Learned residual gates `alpha_h` (mean |α|=`0.468`, max |α|=`0.523`): `[-0.498, -0.523, +0.432, +0.419]`
| Attn Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.143 | 0.228 | 0.367 | 0.203 | 0.060 | 0.569 | 0.889 | 0.329 | 0.272 | 0.441 | 0.439 |
| `k` | 0.089 | 0.271 | 0.354 | 0.216 | 0.071 | 0.513 | 0.933 | 0.284 | 0.156 | 0.485 | 0.484 |
| `v` | 0.045 | 0.232 | 0.404 | 0.274 | 0.045 | 0.493 | 0.911 | 0.240 | 0.139 | 0.377 | 0.486 |
| `context` | 0.048 | 0.236 | 0.396 | 0.278 | 0.043 | 0.487 | 0.909 | 0.212 | 0.108 | 0.354 | 0.520 |
| `composed` | 0.049 | 0.236 | 0.390 | 0.273 | 0.052 | 0.490 | 0.909 | 0.211 | 0.124 | 0.358 | 0.512 |

- Residual grade energy: `[0.043 | 0.272 | 0.366 | 0.279 | 0.039]`, even `0.449`, versor res `0.894`


# Attention Probe: `geo-gate[Cl(3,1)] + geoglu[Cl(3,1)]` on `s5_seq`

- Random Gaussian baselines (`Cl(3, 1)`): versor residual `0.907`, commutator ratio `0.485`

## Layer 0 (`GeoGLUFFN`)
### Layer 0 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.444`, weighted `0.450` (random `0.485`)
- Learned residual gates `alpha_h` (mean |α|=`0.124`, max |α|=`0.215`): `[-0.056, -0.136, -0.088, -0.215]`
| Attn Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.142 | 0.221 | 0.355 | 0.196 | 0.086 | 0.583 | 0.943 | 0.172 | 0.093 | 0.299 | 0.572 |
| `k` | 0.031 | 0.267 | 0.462 | 0.165 | 0.075 | 0.568 | 0.923 | 0.180 | 0.000 | 0.360 | 0.575 |
| `v` | 0.048 | 0.262 | 0.378 | 0.265 | 0.047 | 0.473 | 0.901 | 0.284 | 0.273 | 0.320 | 0.513 |
| `context` | 0.047 | 0.243 | 0.367 | 0.295 | 0.048 | 0.461 | 0.904 | 0.229 | 0.159 | 0.355 | 0.470 |
| `composed` | 0.047 | 0.244 | 0.368 | 0.293 | 0.048 | 0.463 | 0.902 | 0.233 | 0.171 | 0.361 | 0.471 |

- Live `GeoGLU` commutator ratio: mean `0.484`, energy-weighted `0.486` (random baseline `0.485`)
| Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.051 | 0.256 | 0.379 | 0.265 | 0.050 | 0.479 | 0.907 | 0.261 | 0.194 | 0.408 | 0.488 |
| `v` | 0.068 | 0.267 | 0.366 | 0.240 | 0.060 | 0.493 | 0.910 | 0.272 | 0.219 | 0.393 | 0.520 |
| `product` | 0.067 | 0.243 | 0.370 | 0.258 | 0.062 | 0.499 | 0.913 | 0.218 | 0.088 | 0.391 | 0.502 |
| `residual` | 0.065 | 0.203 | 0.350 | 0.317 | 0.065 | 0.480 | 0.904 | 0.278 | 0.223 | 0.387 | 0.503 |

### Layer 0 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | G4 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.050 | 0.246 | 0.360 | 0.289 | 0.056 | 0.465 | 0.920 |
| `3_cycles` | 0.044 | 0.260 | 0.356 | 0.279 | 0.061 | 0.462 | 0.866 |
| `5_cycles` | 0.034 | 0.284 | 0.352 | 0.274 | 0.056 | 0.442 | 0.916 |
| `double_swap` | 0.033 | 0.283 | 0.416 | 0.250 | 0.018 | 0.467 | 0.893 |

### Layer 0 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | G4 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.064 | 0.274 | 0.360 | 0.239 | 0.064 | 0.487 | 0.930 |
| `3_cycles` | 0.102 | 0.241 | 0.390 | 0.217 | 0.051 | 0.542 | 0.918 |
| `5_cycles` | 0.079 | 0.262 | 0.333 | 0.272 | 0.053 | 0.466 | 0.895 |
| `double_swap` | 0.055 | 0.176 | 0.341 | 0.338 | 0.090 | 0.486 | 0.939 |

## Layer 1 (`GeoGLUFFN`)
### Layer 1 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.463`, weighted `0.442` (random `0.485`)
- Learned residual gates `alpha_h` (mean |α|=`0.242`, max |α|=`0.367`): `[-0.268, +0.127, -0.208, +0.367]`
| Attn Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.122 | 0.278 | 0.346 | 0.199 | 0.055 | 0.523 | 0.943 | 0.281 | 0.070 | 0.510 | 0.480 |
| `k` | 0.053 | 0.253 | 0.373 | 0.237 | 0.084 | 0.510 | 0.952 | 0.359 | 0.069 | 0.692 | 0.594 |
| `v` | 0.074 | 0.239 | 0.357 | 0.279 | 0.051 | 0.481 | 0.914 | 0.278 | 0.214 | 0.423 | 0.517 |
| `context` | 0.068 | 0.246 | 0.354 | 0.278 | 0.055 | 0.476 | 0.908 | 0.317 | 0.262 | 0.435 | 0.549 |
| `composed` | 0.065 | 0.244 | 0.355 | 0.282 | 0.053 | 0.474 | 0.907 | 0.319 | 0.268 | 0.440 | 0.563 |

- Live `GeoGLU` commutator ratio: mean `0.486`, energy-weighted `0.485` (random baseline `0.485`)
| Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.070 | 0.263 | 0.349 | 0.243 | 0.075 | 0.494 | 0.901 | 0.229 | 0.146 | 0.343 | 0.480 |
| `v` | 0.048 | 0.238 | 0.410 | 0.246 | 0.059 | 0.516 | 0.899 | 0.274 | 0.213 | 0.390 | 0.524 |
| `product` | 0.063 | 0.259 | 0.367 | 0.249 | 0.062 | 0.492 | 0.908 | 0.242 | 0.145 | 0.388 | 0.480 |
| `residual` | 0.062 | 0.210 | 0.357 | 0.314 | 0.057 | 0.476 | 0.899 | 0.304 | 0.263 | 0.395 | 0.499 |

### Layer 1 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | G4 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.058 | 0.242 | 0.340 | 0.277 | 0.083 | 0.481 | 0.932 |
| `3_cycles` | 0.059 | 0.303 | 0.293 | 0.257 | 0.088 | 0.440 | 0.900 |
| `5_cycles` | 0.069 | 0.297 | 0.308 | 0.252 | 0.074 | 0.450 | 0.902 |
| `double_swap` | 0.059 | 0.221 | 0.334 | 0.309 | 0.078 | 0.470 | 0.889 |

### Layer 1 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | G4 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.038 | 0.228 | 0.413 | 0.267 | 0.054 | 0.505 | 0.915 |
| `3_cycles` | 0.042 | 0.229 | 0.444 | 0.229 | 0.056 | 0.542 | 0.908 |
| `5_cycles` | 0.046 | 0.241 | 0.424 | 0.230 | 0.058 | 0.529 | 0.918 |
| `double_swap` | 0.016 | 0.279 | 0.422 | 0.209 | 0.074 | 0.512 | 0.941 |

## Layer 2 (`GeoGLUFFN`)
### Layer 2 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.492`, weighted `0.496` (random `0.485`)
- Learned residual gates `alpha_h` (mean |α|=`0.304`, max |α|=`0.355`): `[-0.345, -0.355, -0.298, -0.220]`
| Attn Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.091 | 0.198 | 0.433 | 0.212 | 0.065 | 0.590 | 0.901 | 0.352 | 0.319 | 0.469 | 0.527 |
| `k` | 0.056 | 0.238 | 0.486 | 0.168 | 0.051 | 0.593 | 0.944 | 0.279 | 0.207 | 0.541 | 0.584 |
| `v` | 0.053 | 0.203 | 0.445 | 0.233 | 0.066 | 0.564 | 0.924 | 0.207 | 0.133 | 0.331 | 0.480 |
| `context` | 0.035 | 0.220 | 0.417 | 0.264 | 0.064 | 0.517 | 0.914 | 0.222 | 0.154 | 0.330 | 0.496 |
| `composed` | 0.037 | 0.217 | 0.416 | 0.267 | 0.063 | 0.516 | 0.911 | 0.228 | 0.181 | 0.330 | 0.501 |

- Live `GeoGLU` commutator ratio: mean `0.485`, energy-weighted `0.485` (random baseline `0.485`)
| Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.067 | 0.238 | 0.380 | 0.255 | 0.060 | 0.507 | 0.911 | 0.245 | 0.173 | 0.361 | 0.463 |
| `v` | 0.059 | 0.255 | 0.378 | 0.261 | 0.048 | 0.484 | 0.898 | 0.264 | 0.192 | 0.369 | 0.536 |
| `product` | 0.065 | 0.247 | 0.377 | 0.248 | 0.063 | 0.505 | 0.911 | 0.233 | 0.145 | 0.366 | 0.498 |
| `residual` | 0.055 | 0.332 | 0.390 | 0.208 | 0.015 | 0.460 | 0.838 | 0.231 | 0.182 | 0.280 | 0.535 |

### Layer 2 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | G4 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.087 | 0.229 | 0.365 | 0.252 | 0.066 | 0.519 | 0.887 |
| `3_cycles` | 0.096 | 0.236 | 0.380 | 0.214 | 0.074 | 0.549 | 0.918 |
| `5_cycles` | 0.084 | 0.206 | 0.372 | 0.244 | 0.093 | 0.549 | 0.961 |
| `double_swap` | 0.054 | 0.229 | 0.414 | 0.235 | 0.068 | 0.536 | 0.929 |

### Layer 2 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | G4 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.055 | 0.239 | 0.420 | 0.248 | 0.039 | 0.514 | 0.897 |
| `3_cycles` | 0.061 | 0.265 | 0.401 | 0.252 | 0.021 | 0.482 | 0.885 |
| `5_cycles` | 0.068 | 0.247 | 0.375 | 0.271 | 0.039 | 0.482 | 0.888 |
| `double_swap` | 0.045 | 0.258 | 0.390 | 0.287 | 0.019 | 0.455 | 0.881 |


# Attention Probe: `diag-res-gate + swiglu` on `oh_pose`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`DenseSwiGLUFFN`)
### Layer 0 Attention (`diag-res-gate`) — Live `[Q, C]` commutator ratio: mean `0.396`, weighted `0.418` (random `0.431`)
- Learned residual gates `alpha_h` (mean |α|=`0.126`, max |α|=`0.214`): `[+0.160, +0.038, +0.138, +0.205, +0.050, +0.178, -0.023, -0.214]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.202 | 0.269 | 0.404 | 0.126 | 0.605 | 0.581 |
| `k` | 0.169 | 0.349 | 0.374 | 0.108 | 0.543 | 0.587 |
| `v` | 0.167 | 0.327 | 0.392 | 0.114 | 0.558 | 0.584 |
| `context` | 0.149 | 0.326 | 0.397 | 0.127 | 0.546 | 0.566 |
| `composed` | 0.152 | 0.323 | 0.397 | 0.128 | 0.549 | 0.558 |

- Residual grade energy: `[0.128 | 0.363 | 0.370 | 0.139]`, even `0.498`, versor res `0.597`

## Layer 1 (`DenseSwiGLUFFN`)
### Layer 1 Attention (`diag-res-gate`) — Live `[Q, C]` commutator ratio: mean `0.406`, weighted `0.410` (random `0.431`)
- Learned residual gates `alpha_h` (mean |α|=`0.322`, max |α|=`0.438`): `[-0.316, +0.187, +0.417, +0.183, +0.317, +0.438, -0.364, -0.356]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.106 | 0.357 | 0.419 | 0.118 | 0.525 | 0.595 |
| `k` | 0.068 | 0.350 | 0.430 | 0.152 | 0.498 | 0.588 |
| `v` | 0.158 | 0.270 | 0.478 | 0.094 | 0.636 | 0.542 |
| `context` | 0.169 | 0.254 | 0.490 | 0.087 | 0.659 | 0.519 |
| `composed` | 0.182 | 0.265 | 0.467 | 0.086 | 0.650 | 0.512 |

- Residual grade energy: `[0.122 | 0.371 | 0.369 | 0.137]`, even `0.491`, versor res `0.596`

## Layer 2 (`DenseSwiGLUFFN`)
### Layer 2 Attention (`diag-res-gate`) — Live `[Q, C]` commutator ratio: mean `0.418`, weighted `0.405` (random `0.431`)
- Learned residual gates `alpha_h` (mean |α|=`0.387`, max |α|=`0.705`): `[+0.535, -0.588, -0.372, +0.049, -0.087, -0.699, -0.062, +0.705]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.116 | 0.355 | 0.416 | 0.113 | 0.532 | 0.611 |
| `k` | 0.196 | 0.344 | 0.357 | 0.103 | 0.553 | 0.625 |
| `v` | 0.123 | 0.357 | 0.394 | 0.126 | 0.517 | 0.595 |
| `context` | 0.133 | 0.338 | 0.388 | 0.141 | 0.522 | 0.594 |
| `composed` | 0.138 | 0.335 | 0.386 | 0.141 | 0.524 | 0.567 |

- Residual grade energy: `[0.201 | 0.366 | 0.343 | 0.090]`, even `0.544`, versor res `0.557`


# Attention Probe: `geo-gate[Cl(3,0)] + swiglu` on `oh_pose`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`DenseSwiGLUFFN`)
### Layer 0 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.392`, weighted `0.412` (random `0.431`)
- Learned residual gates `alpha_h` (mean |α|=`0.116`, max |α|=`0.200`): `[-0.046, +0.082, -0.174, +0.170, +0.176, -0.042, +0.043, +0.200]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.286 | 0.351 | 0.306 | 0.057 | 0.592 | 0.640 |
| `k` | 0.208 | 0.372 | 0.346 | 0.075 | 0.554 | 0.623 |
| `v` | 0.120 | 0.325 | 0.418 | 0.138 | 0.537 | 0.590 |
| `context` | 0.111 | 0.326 | 0.418 | 0.145 | 0.529 | 0.585 |
| `composed` | 0.111 | 0.327 | 0.417 | 0.145 | 0.528 | 0.588 |

- Residual grade energy: `[0.116 | 0.345 | 0.396 | 0.144]`, even `0.511`, versor res `0.587`

## Layer 1 (`DenseSwiGLUFFN`)
### Layer 1 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.411`, weighted `0.441` (random `0.431`)
- Learned residual gates `alpha_h` (mean |α|=`0.239`, max |α|=`0.546`): `[+0.214, -0.353, -0.117, -0.485, +0.546, +0.019, -0.053, -0.129]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.205 | 0.347 | 0.336 | 0.112 | 0.541 | 0.607 |
| `k` | 0.147 | 0.339 | 0.381 | 0.134 | 0.528 | 0.648 |
| `v` | 0.143 | 0.351 | 0.410 | 0.096 | 0.553 | 0.587 |
| `context` | 0.148 | 0.349 | 0.417 | 0.086 | 0.565 | 0.588 |
| `composed` | 0.148 | 0.349 | 0.414 | 0.090 | 0.561 | 0.600 |

- Residual grade energy: `[0.123 | 0.334 | 0.398 | 0.145]`, even `0.521`, versor res `0.586`

## Layer 2 (`DenseSwiGLUFFN`)
### Layer 2 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.426`, weighted `0.426` (random `0.431`)
- Learned residual gates `alpha_h` (mean |α|=`0.427`, max |α|=`0.716`): `[-0.716, +0.036, -0.127, -0.331, -0.675, -0.602, -0.344, +0.583]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.170 | 0.363 | 0.338 | 0.129 | 0.508 | 0.615 |
| `k` | 0.195 | 0.342 | 0.342 | 0.121 | 0.537 | 0.617 |
| `v` | 0.114 | 0.353 | 0.384 | 0.150 | 0.497 | 0.596 |
| `context` | 0.102 | 0.375 | 0.386 | 0.136 | 0.488 | 0.596 |
| `composed` | 0.109 | 0.374 | 0.387 | 0.131 | 0.495 | 0.614 |

- Residual grade energy: `[0.156 | 0.335 | 0.399 | 0.109]`, even `0.556`, versor res `0.523`


# Attention Probe: `sandwich-gate[Cl(3,0)] + swiglu` on `oh_pose`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`DenseSwiGLUFFN`)
### Layer 0 Attention (`sandwich-gate`) — Live `[Q, C]` commutator ratio: mean `0.423`, weighted `0.451` (random `0.431`)
- Learned residual gates `alpha_h` (mean |α|=`0.094`, max |α|=`0.156`): `[+0.086, -0.051, +0.091, -0.156, -0.128, -0.093, +0.043, +0.107]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.194 | 0.345 | 0.362 | 0.099 | 0.556 | 0.569 |
| `k` | 0.163 | 0.309 | 0.428 | 0.100 | 0.591 | 0.556 |
| `v` | 0.113 | 0.425 | 0.363 | 0.098 | 0.477 | 0.604 |
| `context` | 0.120 | 0.390 | 0.392 | 0.098 | 0.512 | 0.594 |
| `composed` | 0.119 | 0.391 | 0.390 | 0.100 | 0.509 | 0.592 |

- Residual grade energy: `[0.134 | 0.326 | 0.393 | 0.147]`, even `0.527`, versor res `0.585`

## Layer 1 (`DenseSwiGLUFFN`)
### Layer 1 Attention (`sandwich-gate`) — Live `[Q, C]` commutator ratio: mean `0.326`, weighted `0.308` (random `0.431`)
- Learned residual gates `alpha_h` (mean |α|=`0.296`, max |α|=`0.458`): `[-0.275, -0.332, -0.072, +0.065, -0.398, -0.458, -0.401, -0.365]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.209 | 0.276 | 0.298 | 0.218 | 0.507 | 0.581 |
| `k` | 0.171 | 0.324 | 0.344 | 0.162 | 0.515 | 0.592 |
| `v` | 0.170 | 0.378 | 0.272 | 0.180 | 0.441 | 0.582 |
| `context` | 0.196 | 0.349 | 0.260 | 0.195 | 0.456 | 0.582 |
| `composed` | 0.138 | 0.404 | 0.315 | 0.143 | 0.453 | 0.569 |

- Residual grade energy: `[0.124 | 0.334 | 0.408 | 0.133]`, even `0.533`, versor res `0.584`

## Layer 2 (`DenseSwiGLUFFN`)
### Layer 2 Attention (`sandwich-gate`) — Live `[Q, C]` commutator ratio: mean `0.368`, weighted `0.360` (random `0.431`)
- Learned residual gates `alpha_h` (mean |α|=`0.414`, max |α|=`0.545`): `[-0.545, -0.490, -0.481, -0.114, -0.503, -0.440, -0.393, +0.346]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.193 | 0.324 | 0.337 | 0.147 | 0.529 | 0.587 |
| `k` | 0.161 | 0.309 | 0.455 | 0.075 | 0.616 | 0.593 |
| `v` | 0.166 | 0.340 | 0.334 | 0.161 | 0.500 | 0.583 |
| `context` | 0.182 | 0.336 | 0.324 | 0.158 | 0.507 | 0.581 |
| `composed` | 0.103 | 0.401 | 0.394 | 0.103 | 0.496 | 0.585 |

- Residual grade energy: `[0.151 | 0.373 | 0.400 | 0.077]`, even `0.551`, versor res `0.510`


# Attention Probe: `geo-gate[Cl(3,1)] + swiglu` on `oh_pose`

- Random Gaussian baselines (`Cl(3, 1)`): versor residual `0.907`, commutator ratio `0.485`

## Layer 0 (`DenseSwiGLUFFN`)
### Layer 0 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.476`, weighted `0.481` (random `0.485`)
- Learned residual gates `alpha_h` (mean |α|=`0.130`, max |α|=`0.201`): `[+0.046, -0.201, +0.091, +0.182]`
| Attn Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.122 | 0.221 | 0.423 | 0.195 | 0.039 | 0.584 | 0.905 | 0.238 | 0.114 | 0.395 | 0.533 |
| `k` | 0.127 | 0.217 | 0.399 | 0.213 | 0.043 | 0.570 | 0.897 | 0.203 | 0.051 | 0.379 | 0.487 |
| `v` | 0.064 | 0.255 | 0.358 | 0.270 | 0.053 | 0.475 | 0.918 | 0.296 | 0.270 | 0.391 | 0.440 |
| `context` | 0.061 | 0.246 | 0.359 | 0.281 | 0.053 | 0.474 | 0.897 | 0.267 | 0.222 | 0.371 | 0.393 |
| `composed` | 0.061 | 0.247 | 0.361 | 0.279 | 0.051 | 0.474 | 0.899 | 0.269 | 0.227 | 0.375 | 0.399 |

- Residual grade energy: `[0.068 | 0.224 | 0.405 | 0.234 | 0.070]`, even `0.543`, versor res `0.898`

## Layer 1 (`DenseSwiGLUFFN`)
### Layer 1 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.465`, weighted `0.466` (random `0.485`)
- Learned residual gates `alpha_h` (mean |α|=`0.404`, max |α|=`0.461`): `[-0.441, -0.381, +0.331, +0.461]`
| Attn Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.133 | 0.212 | 0.372 | 0.238 | 0.045 | 0.550 | 0.919 | 0.231 | 0.145 | 0.379 | 0.515 |
| `k` | 0.049 | 0.242 | 0.394 | 0.245 | 0.071 | 0.513 | 0.938 | 0.332 | 0.222 | 0.471 | 0.479 |
| `v` | 0.085 | 0.246 | 0.356 | 0.247 | 0.066 | 0.507 | 0.907 | 0.194 | 0.122 | 0.305 | 0.456 |
| `context` | 0.085 | 0.248 | 0.357 | 0.252 | 0.058 | 0.500 | 0.895 | 0.185 | 0.115 | 0.284 | 0.443 |
| `composed` | 0.082 | 0.249 | 0.361 | 0.250 | 0.058 | 0.501 | 0.898 | 0.186 | 0.120 | 0.280 | 0.454 |

- Residual grade energy: `[0.078 | 0.201 | 0.403 | 0.252 | 0.067]`, even `0.547`, versor res `0.895`

## Layer 2 (`DenseSwiGLUFFN`)
### Layer 2 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.453`, weighted `0.471` (random `0.485`)
- Learned residual gates `alpha_h` (mean |α|=`0.470`, max |α|=`0.694`): `[+0.175, +0.564, -0.694, -0.446]`
| Attn Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.190 | 0.243 | 0.329 | 0.195 | 0.044 | 0.562 | 0.879 | 0.291 | 0.226 | 0.450 | 0.453 |
| `k` | 0.186 | 0.218 | 0.332 | 0.239 | 0.024 | 0.542 | 0.852 | 0.541 | 0.575 | 0.598 | 0.335 |
| `v` | 0.050 | 0.257 | 0.341 | 0.249 | 0.102 | 0.494 | 0.931 | 0.182 | 0.101 | 0.299 | 0.543 |
| `context` | 0.051 | 0.242 | 0.360 | 0.240 | 0.107 | 0.518 | 0.929 | 0.189 | 0.106 | 0.316 | 0.518 |
| `composed` | 0.056 | 0.240 | 0.374 | 0.242 | 0.088 | 0.518 | 0.923 | 0.190 | 0.086 | 0.330 | 0.544 |

- Residual grade energy: `[0.137 | 0.215 | 0.323 | 0.302 | 0.023]`, even `0.483`, versor res `0.866`


# Attention Probe: `geo-gate[Cl(3,1)] + geoglu[Cl(3,1)]` on `oh_pose`

- Random Gaussian baselines (`Cl(3, 1)`): versor residual `0.907`, commutator ratio `0.485`

## Layer 0 (`GeoGLUFFN`)
### Layer 0 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.494`, weighted `0.508` (random `0.485`)
- Learned residual gates `alpha_h` (mean |α|=`0.102`, max |α|=`0.140`): `[+0.117, +0.028, +0.140, +0.124]`
| Attn Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.064 | 0.233 | 0.423 | 0.242 | 0.038 | 0.526 | 0.916 | 0.375 | 0.369 | 0.508 | 0.580 |
| `k` | 0.076 | 0.246 | 0.345 | 0.273 | 0.059 | 0.480 | 0.919 | 0.383 | 0.313 | 0.617 | 0.631 |
| `v` | 0.044 | 0.198 | 0.441 | 0.250 | 0.068 | 0.553 | 0.911 | 0.308 | 0.280 | 0.431 | 0.542 |
| `context` | 0.054 | 0.199 | 0.411 | 0.258 | 0.079 | 0.544 | 0.927 | 0.302 | 0.263 | 0.430 | 0.545 |
| `composed` | 0.053 | 0.201 | 0.408 | 0.257 | 0.081 | 0.542 | 0.926 | 0.300 | 0.225 | 0.432 | 0.544 |

- Live `GeoGLU` commutator ratio: mean `0.478`, energy-weighted `0.478` (random baseline `0.485`)
| Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.065 | 0.228 | 0.379 | 0.263 | 0.066 | 0.509 | 0.915 | 0.258 | 0.183 | 0.400 | 0.527 |
| `v` | 0.061 | 0.255 | 0.375 | 0.257 | 0.052 | 0.488 | 0.906 | 0.228 | 0.137 | 0.361 | 0.501 |
| `product` | 0.063 | 0.256 | 0.368 | 0.247 | 0.066 | 0.497 | 0.911 | 0.232 | 0.101 | 0.414 | 0.482 |
| `residual` | 0.060 | 0.201 | 0.414 | 0.240 | 0.086 | 0.559 | 0.889 | 0.231 | 0.152 | 0.362 | 0.515 |

### Layer 0 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | G4 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.063 | 0.267 | 0.361 | 0.246 | 0.063 | 0.487 | 0.929 |
| `reflections` | 0.072 | 0.231 | 0.367 | 0.265 | 0.064 | 0.504 | 0.893 |

### Layer 0 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | G4 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.062 | 0.281 | 0.363 | 0.241 | 0.052 | 0.478 | 0.873 |
| `reflections` | 0.074 | 0.262 | 0.387 | 0.223 | 0.056 | 0.516 | 0.882 |

## Layer 1 (`GeoGLUFFN`)
### Layer 1 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.450`, weighted `0.443` (random `0.485`)
- Learned residual gates `alpha_h` (mean |α|=`0.438`, max |α|=`0.493`): `[-0.380, +0.395, -0.483, -0.493]`
| Attn Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.176 | 0.232 | 0.345 | 0.206 | 0.042 | 0.563 | 0.884 | 0.289 | 0.232 | 0.372 | 0.434 |
| `k` | 0.064 | 0.230 | 0.399 | 0.229 | 0.078 | 0.541 | 0.912 | 0.279 | 0.205 | 0.388 | 0.427 |
| `v` | 0.068 | 0.278 | 0.357 | 0.227 | 0.071 | 0.496 | 0.915 | 0.186 | 0.096 | 0.310 | 0.484 |
| `context` | 0.062 | 0.279 | 0.354 | 0.223 | 0.082 | 0.498 | 0.913 | 0.187 | 0.097 | 0.308 | 0.502 |
| `composed` | 0.058 | 0.281 | 0.356 | 0.228 | 0.077 | 0.491 | 0.910 | 0.211 | 0.111 | 0.354 | 0.486 |

- Live `GeoGLU` commutator ratio: mean `0.482`, energy-weighted `0.482` (random baseline `0.485`)
| Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.071 | 0.246 | 0.363 | 0.253 | 0.066 | 0.501 | 0.913 | 0.222 | 0.147 | 0.341 | 0.534 |
| `v` | 0.063 | 0.241 | 0.384 | 0.251 | 0.061 | 0.508 | 0.915 | 0.250 | 0.171 | 0.378 | 0.459 |
| `product` | 0.062 | 0.239 | 0.379 | 0.260 | 0.060 | 0.501 | 0.905 | 0.242 | 0.142 | 0.391 | 0.518 |
| `residual` | 0.062 | 0.218 | 0.411 | 0.219 | 0.089 | 0.563 | 0.898 | 0.221 | 0.131 | 0.354 | 0.512 |

### Layer 1 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | G4 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.075 | 0.257 | 0.313 | 0.289 | 0.066 | 0.455 | 0.892 |
| `reflections` | 0.087 | 0.269 | 0.325 | 0.259 | 0.061 | 0.472 | 0.914 |

### Layer 1 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | G4 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.048 | 0.272 | 0.356 | 0.246 | 0.077 | 0.482 | 0.924 |
| `reflections` | 0.086 | 0.237 | 0.351 | 0.260 | 0.066 | 0.503 | 0.936 |

## Layer 2 (`GeoGLUFFN`)
### Layer 2 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.436`, weighted `0.428` (random `0.485`)
- Learned residual gates `alpha_h` (mean |α|=`0.533`, max |α|=`0.583`): `[-0.494, -0.559, -0.583, +0.495]`
| Attn Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.234 | 0.212 | 0.297 | 0.209 | 0.049 | 0.579 | 0.872 | 0.212 | 0.140 | 0.334 | 0.457 |
| `k` | 0.050 | 0.244 | 0.398 | 0.247 | 0.061 | 0.509 | 0.928 | 0.185 | 0.091 | 0.316 | 0.465 |
| `v` | 0.066 | 0.257 | 0.382 | 0.224 | 0.071 | 0.519 | 0.894 | 0.212 | 0.123 | 0.335 | 0.502 |
| `context` | 0.072 | 0.247 | 0.388 | 0.224 | 0.068 | 0.528 | 0.898 | 0.209 | 0.125 | 0.334 | 0.500 |
| `composed` | 0.068 | 0.248 | 0.383 | 0.234 | 0.068 | 0.519 | 0.889 | 0.200 | 0.113 | 0.321 | 0.505 |

- Live `GeoGLU` commutator ratio: mean `0.479`, energy-weighted `0.478` (random baseline `0.485`)
| Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.063 | 0.243 | 0.356 | 0.262 | 0.077 | 0.496 | 0.896 | 0.238 | 0.173 | 0.346 | 0.482 |
| `v` | 0.061 | 0.256 | 0.375 | 0.252 | 0.056 | 0.492 | 0.911 | 0.274 | 0.213 | 0.392 | 0.493 |
| `product` | 0.070 | 0.249 | 0.364 | 0.250 | 0.066 | 0.500 | 0.904 | 0.224 | 0.128 | 0.368 | 0.496 |
| `residual` | 0.095 | 0.226 | 0.331 | 0.218 | 0.131 | 0.556 | 0.811 | 0.264 | 0.238 | 0.312 | 0.692 |

### Layer 2 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | G4 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.059 | 0.238 | 0.323 | 0.288 | 0.091 | 0.473 | 0.885 |
| `reflections` | 0.055 | 0.238 | 0.340 | 0.299 | 0.068 | 0.463 | 0.885 |

### Layer 2 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | G4 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.063 | 0.217 | 0.397 | 0.274 | 0.049 | 0.509 | 0.906 |
| `reflections` | 0.056 | 0.271 | 0.365 | 0.255 | 0.053 | 0.474 | 0.906 |

