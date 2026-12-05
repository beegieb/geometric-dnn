# Attention Probe: `diag-res-gate + swiglu` on `s5_seq`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`DenseSwiGLUFFN`)
### Layer 0 Attention (`diag-res-gate`) — Live `[Q, C]` commutator ratio: mean `0.442`, weighted `0.439` (random `0.431`)
- Learned blend gates `g_h = σ(γ_h)` (0=copy, 1=geo; mean=`0.528`, range=`[0.511, 0.555]`): `[0.522, 0.517, 0.518, 0.511, 0.534, 0.555, 0.535, 0.530]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.148 | 0.409 | 0.373 | 0.070 | 0.520 | 0.561 |
| `k` | 0.074 | 0.332 | 0.497 | 0.097 | 0.571 | 0.566 |
| `v` | 0.121 | 0.354 | 0.388 | 0.137 | 0.508 | 0.575 |
| `context` | 0.118 | 0.386 | 0.357 | 0.139 | 0.475 | 0.563 |
| `composed` | 0.130 | 0.367 | 0.371 | 0.133 | 0.500 | 0.501 |

- Residual grade energy: `[0.090 | 0.353 | 0.366 | 0.190]`, even `0.457`, versor res `0.583`

## Layer 1 (`DenseSwiGLUFFN`)
### Layer 1 Attention (`diag-res-gate`) — Live `[Q, C]` commutator ratio: mean `0.429`, weighted `0.422` (random `0.431`)
- Learned blend gates `g_h = σ(γ_h)` (0=copy, 1=geo; mean=`0.537`, range=`[0.531, 0.546]`): `[0.539, 0.541, 0.534, 0.546, 0.534, 0.531, 0.543, 0.532]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.095 | 0.388 | 0.369 | 0.149 | 0.463 | 0.585 |
| `k` | 0.064 | 0.341 | 0.423 | 0.173 | 0.486 | 0.566 |
| `v` | 0.129 | 0.368 | 0.388 | 0.115 | 0.516 | 0.579 |
| `context` | 0.128 | 0.377 | 0.377 | 0.119 | 0.505 | 0.581 |
| `composed` | 0.107 | 0.374 | 0.393 | 0.125 | 0.500 | 0.530 |

- Residual grade energy: `[0.093 | 0.359 | 0.379 | 0.169]`, even `0.472`, versor res `0.569`

## Layer 2 (`DenseSwiGLUFFN`)
### Layer 2 Attention (`diag-res-gate`) — Live `[Q, C]` commutator ratio: mean `0.447`, weighted `0.451` (random `0.431`)
- Learned blend gates `g_h = σ(γ_h)` (0=copy, 1=geo; mean=`0.543`, range=`[0.529, 0.560]`): `[0.540, 0.557, 0.560, 0.543, 0.529, 0.540, 0.536, 0.539]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.098 | 0.320 | 0.442 | 0.139 | 0.541 | 0.584 |
| `k` | 0.045 | 0.386 | 0.404 | 0.165 | 0.449 | 0.612 |
| `v` | 0.122 | 0.355 | 0.378 | 0.145 | 0.500 | 0.584 |
| `context` | 0.121 | 0.353 | 0.398 | 0.129 | 0.518 | 0.585 |
| `composed` | 0.099 | 0.321 | 0.432 | 0.148 | 0.531 | 0.525 |

- Residual grade energy: `[0.107 | 0.370 | 0.380 | 0.143]`, even `0.487`, versor res `0.548`


# Attention Probe: `geo-gate[Cl(3,0)] + swiglu` on `s5_seq`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`DenseSwiGLUFFN`)
### Layer 0 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.377`, weighted `0.366` (random `0.431`)
- Learned blend gates `g_h = σ(γ_h)` (0=copy, 1=geo; mean=`0.526`, range=`[0.516, 0.545]`): `[0.516, 0.518, 0.521, 0.517, 0.531, 0.524, 0.540, 0.545]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.237 | 0.300 | 0.292 | 0.172 | 0.529 | 0.597 |
| `k` | 0.265 | 0.329 | 0.239 | 0.167 | 0.504 | 0.642 |
| `v` | 0.122 | 0.375 | 0.357 | 0.146 | 0.479 | 0.600 |
| `context` | 0.135 | 0.362 | 0.353 | 0.150 | 0.488 | 0.608 |
| `composed` | 0.129 | 0.353 | 0.370 | 0.147 | 0.499 | 0.645 |

- Residual grade energy: `[0.131 | 0.402 | 0.298 | 0.169]`, even `0.429`, versor res `0.569`

## Layer 1 (`DenseSwiGLUFFN`)
### Layer 1 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.415`, weighted `0.425` (random `0.431`)
- Learned blend gates `g_h = σ(γ_h)` (0=copy, 1=geo; mean=`0.531`, range=`[0.524, 0.540]`): `[0.524, 0.532, 0.527, 0.530, 0.540, 0.529, 0.532, 0.531]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.236 | 0.342 | 0.320 | 0.102 | 0.556 | 0.600 |
| `k` | 0.109 | 0.334 | 0.457 | 0.099 | 0.567 | 0.581 |
| `v` | 0.098 | 0.387 | 0.410 | 0.106 | 0.507 | 0.596 |
| `context` | 0.089 | 0.369 | 0.439 | 0.104 | 0.528 | 0.594 |
| `composed` | 0.121 | 0.382 | 0.379 | 0.118 | 0.500 | 0.661 |

- Residual grade energy: `[0.109 | 0.403 | 0.313 | 0.176]`, even `0.422`, versor res `0.575`

## Layer 2 (`DenseSwiGLUFFN`)
### Layer 2 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.386`, weighted `0.357` (random `0.431`)
- Learned blend gates `g_h = σ(γ_h)` (0=copy, 1=geo; mean=`0.563`, range=`[0.539, 0.599]`): `[0.539, 0.599, 0.553, 0.570, 0.543, 0.564, 0.581, 0.552]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.311 | 0.311 | 0.255 | 0.124 | 0.565 | 0.578 |
| `k` | 0.322 | 0.374 | 0.213 | 0.091 | 0.535 | 0.565 |
| `v` | 0.098 | 0.395 | 0.382 | 0.125 | 0.480 | 0.576 |
| `context` | 0.083 | 0.462 | 0.333 | 0.122 | 0.416 | 0.553 |
| `composed` | 0.124 | 0.412 | 0.342 | 0.122 | 0.466 | 0.649 |

- Residual grade energy: `[0.086 | 0.408 | 0.403 | 0.102]`, even `0.489`, versor res `0.565`


# Attention Probe: `sandwich-gate[Cl(3,0)] + swiglu` on `s5_seq`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`DenseSwiGLUFFN`)
### Layer 0 Attention (`sandwich-gate`) — Live `[Q, C]` commutator ratio: mean `0.472`, weighted `0.473` (random `0.431`)
- Learned blend gates `g_h = σ(γ_h)` (0=copy, 1=geo; mean=`0.527`, range=`[0.521, 0.532]`): `[0.522, 0.531, 0.526, 0.532, 0.530, 0.526, 0.521, 0.524]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.093 | 0.423 | 0.400 | 0.084 | 0.493 | 0.582 |
| `k` | 0.112 | 0.407 | 0.367 | 0.114 | 0.479 | 0.596 |
| `v` | 0.075 | 0.423 | 0.366 | 0.135 | 0.442 | 0.586 |
| `context` | 0.080 | 0.411 | 0.402 | 0.108 | 0.481 | 0.581 |
| `composed` | 0.192 | 0.302 | 0.291 | 0.215 | 0.483 | 0.576 |

- Residual grade energy: `[0.119 | 0.377 | 0.362 | 0.141]`, even `0.482`, versor res `0.589`

## Layer 1 (`DenseSwiGLUFFN`)
### Layer 1 Attention (`sandwich-gate`) — Live `[Q, C]` commutator ratio: mean `0.516`, weighted `0.531` (random `0.431`)
- Learned blend gates `g_h = σ(γ_h)` (0=copy, 1=geo; mean=`0.551`, range=`[0.548, 0.555]`): `[0.550, 0.551, 0.548, 0.549, 0.555, 0.554, 0.549, 0.552]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.085 | 0.412 | 0.431 | 0.072 | 0.516 | 0.573 |
| `k` | 0.098 | 0.432 | 0.393 | 0.077 | 0.491 | 0.569 |
| `v` | 0.057 | 0.439 | 0.446 | 0.059 | 0.502 | 0.569 |
| `context` | 0.056 | 0.449 | 0.448 | 0.047 | 0.504 | 0.566 |
| `composed` | 0.181 | 0.337 | 0.317 | 0.165 | 0.498 | 0.576 |

- Residual grade energy: `[0.120 | 0.389 | 0.358 | 0.133]`, even `0.479`, versor res `0.589`

## Layer 2 (`DenseSwiGLUFFN`)
### Layer 2 Attention (`sandwich-gate`) — Live `[Q, C]` commutator ratio: mean `0.467`, weighted `0.469` (random `0.431`)
- Learned blend gates `g_h = σ(γ_h)` (0=copy, 1=geo; mean=`0.560`, range=`[0.536, 0.614]`): `[0.540, 0.555, 0.557, 0.563, 0.550, 0.536, 0.614, 0.564]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.099 | 0.425 | 0.379 | 0.097 | 0.478 | 0.576 |
| `k` | 0.097 | 0.489 | 0.305 | 0.109 | 0.402 | 0.610 |
| `v` | 0.102 | 0.390 | 0.434 | 0.074 | 0.536 | 0.573 |
| `context` | 0.109 | 0.382 | 0.440 | 0.068 | 0.549 | 0.575 |
| `composed` | 0.224 | 0.290 | 0.320 | 0.166 | 0.544 | 0.585 |

- Residual grade energy: `[0.146 | 0.399 | 0.358 | 0.097]`, even `0.504`, versor res `0.581`


# Attention Probe: `geo-gate[Cl(3,1)] + swiglu` on `s5_seq`

- Random Gaussian baselines (`Cl(3, 1)`): versor residual `0.907`, commutator ratio `0.485`

## Layer 0 (`DenseSwiGLUFFN`)
### Layer 0 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.449`, weighted `0.435` (random `0.485`)
- Learned blend gates `g_h = σ(γ_h)` (0=copy, 1=geo; mean=`0.541`, range=`[0.526, 0.557]`): `[0.526, 0.527, 0.554, 0.557]`
| Attn Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.202 | 0.197 | 0.323 | 0.224 | 0.055 | 0.580 | 0.906 | 0.199 | 0.111 | 0.312 | 0.425 |
| `k` | 0.074 | 0.154 | 0.461 | 0.277 | 0.034 | 0.569 | 0.957 | 0.188 | 0.043 | 0.355 | 0.616 |
| `v` | 0.044 | 0.238 | 0.376 | 0.255 | 0.086 | 0.507 | 0.898 | 0.254 | 0.165 | 0.386 | 0.541 |
| `context` | 0.050 | 0.248 | 0.376 | 0.248 | 0.079 | 0.504 | 0.904 | 0.250 | 0.149 | 0.403 | 0.540 |
| `composed` | 0.059 | 0.259 | 0.367 | 0.253 | 0.063 | 0.488 | 0.904 | 0.217 | 0.131 | 0.347 | 0.520 |

- Residual grade energy: `[0.046 | 0.200 | 0.385 | 0.302 | 0.067]`, even `0.499`, versor res `0.902`

## Layer 1 (`DenseSwiGLUFFN`)
### Layer 1 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.459`, weighted `0.446` (random `0.485`)
- Learned blend gates `g_h = σ(γ_h)` (0=copy, 1=geo; mean=`0.546`, range=`[0.540, 0.556]`): `[0.541, 0.547, 0.540, 0.556]`
| Attn Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.147 | 0.215 | 0.337 | 0.244 | 0.057 | 0.540 | 0.882 | 0.220 | 0.151 | 0.326 | 0.504 |
| `k` | 0.090 | 0.290 | 0.305 | 0.243 | 0.072 | 0.467 | 0.929 | 0.171 | 0.045 | 0.314 | 0.389 |
| `v` | 0.076 | 0.241 | 0.369 | 0.249 | 0.064 | 0.509 | 0.914 | 0.214 | 0.140 | 0.321 | 0.423 |
| `context` | 0.076 | 0.239 | 0.373 | 0.243 | 0.069 | 0.518 | 0.907 | 0.246 | 0.174 | 0.353 | 0.428 |
| `composed` | 0.065 | 0.261 | 0.377 | 0.241 | 0.056 | 0.497 | 0.911 | 0.278 | 0.188 | 0.443 | 0.478 |

- Residual grade energy: `[0.051 | 0.222 | 0.377 | 0.291 | 0.059]`, even `0.486`, versor res `0.910`

## Layer 2 (`DenseSwiGLUFFN`)
### Layer 2 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.440`, weighted `0.413` (random `0.485`)
- Learned blend gates `g_h = σ(γ_h)` (0=copy, 1=geo; mean=`0.564`, range=`[0.535, 0.607]`): `[0.535, 0.607, 0.547, 0.568]`
| Attn Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.192 | 0.266 | 0.310 | 0.194 | 0.037 | 0.539 | 0.899 | 0.230 | 0.118 | 0.362 | 0.540 |
| `k` | 0.208 | 0.166 | 0.369 | 0.183 | 0.074 | 0.651 | 0.878 | 0.310 | 0.171 | 0.515 | 0.498 |
| `v` | 0.058 | 0.246 | 0.352 | 0.289 | 0.055 | 0.465 | 0.914 | 0.350 | 0.305 | 0.415 | 0.572 |
| `context` | 0.049 | 0.236 | 0.353 | 0.297 | 0.065 | 0.467 | 0.904 | 0.329 | 0.279 | 0.415 | 0.566 |
| `composed` | 0.069 | 0.228 | 0.385 | 0.260 | 0.057 | 0.512 | 0.895 | 0.274 | 0.198 | 0.418 | 0.494 |

- Residual grade energy: `[0.042 | 0.242 | 0.367 | 0.305 | 0.043]`, even `0.453`, versor res `0.903`


# Attention Probe: `geo-gate[Cl(3,1)] + geoglu[Cl(3,1)]` on `s5_seq`

- Random Gaussian baselines (`Cl(3, 1)`): versor residual `0.907`, commutator ratio `0.485`

## Layer 0 (`GeoGLUFFN`)
### Layer 0 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.474`, weighted `0.466` (random `0.485`)
- Learned blend gates `g_h = σ(γ_h)` (0=copy, 1=geo; mean=`0.533`, range=`[0.519, 0.559]`): `[0.530, 0.524, 0.519, 0.559]`
| Attn Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.090 | 0.268 | 0.384 | 0.218 | 0.040 | 0.514 | 0.941 | 0.224 | 0.117 | 0.381 | 0.480 |
| `k` | 0.030 | 0.286 | 0.378 | 0.250 | 0.056 | 0.464 | 0.947 | 0.195 | 0.077 | 0.370 | 0.561 |
| `v` | 0.059 | 0.255 | 0.348 | 0.273 | 0.065 | 0.472 | 0.894 | 0.214 | 0.128 | 0.346 | 0.562 |
| `context` | 0.068 | 0.259 | 0.348 | 0.256 | 0.070 | 0.486 | 0.911 | 0.202 | 0.124 | 0.338 | 0.546 |
| `composed` | 0.053 | 0.222 | 0.396 | 0.257 | 0.072 | 0.521 | 0.900 | 0.278 | 0.225 | 0.406 | 0.503 |

- Live `GeoGLU` commutator ratio: mean `0.482`, energy-weighted `0.476` (random baseline `0.485`)
| Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.058 | 0.232 | 0.373 | 0.268 | 0.071 | 0.501 | 0.908 | 0.276 | 0.212 | 0.401 | 0.498 |
| `v` | 0.061 | 0.229 | 0.410 | 0.243 | 0.057 | 0.528 | 0.914 | 0.225 | 0.153 | 0.336 | 0.513 |
| `product` | 0.059 | 0.239 | 0.383 | 0.259 | 0.060 | 0.502 | 0.916 | 0.236 | 0.120 | 0.401 | 0.502 |
| `residual` | 0.054 | 0.294 | 0.368 | 0.217 | 0.066 | 0.488 | 0.902 | 0.176 | 0.104 | 0.287 | 0.524 |

### Layer 0 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | G4 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.053 | 0.269 | 0.323 | 0.290 | 0.065 | 0.442 | 0.916 |
| `3_cycles` | 0.067 | 0.187 | 0.359 | 0.272 | 0.115 | 0.541 | 0.876 |
| `5_cycles` | 0.045 | 0.219 | 0.358 | 0.312 | 0.065 | 0.468 | 0.924 |
| `double_swap` | 0.014 | 0.273 | 0.399 | 0.227 | 0.087 | 0.500 | 0.870 |

### Layer 0 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | G4 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.044 | 0.272 | 0.414 | 0.233 | 0.038 | 0.496 | 0.927 |
| `3_cycles` | 0.050 | 0.237 | 0.394 | 0.246 | 0.073 | 0.517 | 0.896 |
| `5_cycles` | 0.055 | 0.198 | 0.408 | 0.262 | 0.078 | 0.540 | 0.857 |
| `double_swap` | 0.022 | 0.200 | 0.460 | 0.254 | 0.065 | 0.546 | 0.903 |

## Layer 1 (`GeoGLUFFN`)
### Layer 1 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.466`, weighted `0.464` (random `0.485`)
- Learned blend gates `g_h = σ(γ_h)` (0=copy, 1=geo; mean=`0.542`, range=`[0.535, 0.549]`): `[0.549, 0.544, 0.535, 0.541]`
| Attn Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.135 | 0.225 | 0.338 | 0.255 | 0.048 | 0.520 | 0.912 | 0.290 | 0.212 | 0.434 | 0.497 |
| `k` | 0.086 | 0.277 | 0.330 | 0.258 | 0.050 | 0.466 | 0.895 | 0.340 | 0.343 | 0.325 | 0.621 |
| `v` | 0.079 | 0.219 | 0.379 | 0.257 | 0.066 | 0.523 | 0.907 | 0.239 | 0.145 | 0.370 | 0.482 |
| `context` | 0.073 | 0.223 | 0.379 | 0.261 | 0.064 | 0.516 | 0.910 | 0.243 | 0.151 | 0.373 | 0.461 |
| `composed` | 0.072 | 0.232 | 0.372 | 0.249 | 0.075 | 0.520 | 0.908 | 0.244 | 0.153 | 0.379 | 0.486 |

- Live `GeoGLU` commutator ratio: mean `0.478`, energy-weighted `0.480` (random baseline `0.485`)
| Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.061 | 0.249 | 0.388 | 0.246 | 0.056 | 0.505 | 0.911 | 0.236 | 0.157 | 0.363 | 0.522 |
| `v` | 0.067 | 0.218 | 0.414 | 0.239 | 0.061 | 0.543 | 0.908 | 0.247 | 0.182 | 0.359 | 0.491 |
| `product` | 0.064 | 0.251 | 0.373 | 0.244 | 0.068 | 0.505 | 0.902 | 0.227 | 0.130 | 0.383 | 0.496 |
| `residual` | 0.045 | 0.343 | 0.348 | 0.212 | 0.052 | 0.444 | 0.876 | 0.142 | 0.054 | 0.248 | 0.505 |

### Layer 1 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | G4 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.054 | 0.236 | 0.400 | 0.262 | 0.049 | 0.502 | 0.925 |
| `3_cycles` | 0.046 | 0.231 | 0.416 | 0.264 | 0.043 | 0.505 | 0.925 |
| `5_cycles` | 0.064 | 0.250 | 0.392 | 0.234 | 0.060 | 0.516 | 0.952 |
| `double_swap` | 0.030 | 0.255 | 0.444 | 0.230 | 0.042 | 0.516 | 0.925 |

### Layer 1 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | G4 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.085 | 0.194 | 0.445 | 0.218 | 0.058 | 0.587 | 0.907 |
| `3_cycles` | 0.084 | 0.221 | 0.411 | 0.243 | 0.041 | 0.536 | 0.904 |
| `5_cycles` | 0.067 | 0.217 | 0.399 | 0.243 | 0.075 | 0.540 | 0.929 |
| `double_swap` | 0.048 | 0.221 | 0.456 | 0.226 | 0.049 | 0.554 | 0.872 |

## Layer 2 (`GeoGLUFFN`)
### Layer 2 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.450`, weighted `0.445` (random `0.485`)
- Learned blend gates `g_h = σ(γ_h)` (0=copy, 1=geo; mean=`0.561`, range=`[0.540, 0.590]`): `[0.565, 0.540, 0.590, 0.548]`
| Attn Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.126 | 0.229 | 0.319 | 0.280 | 0.046 | 0.491 | 0.923 | 0.230 | 0.162 | 0.368 | 0.590 |
| `k` | 0.147 | 0.155 | 0.303 | 0.380 | 0.016 | 0.466 | 0.875 | 0.265 | 0.203 | 0.482 | 0.832 |
| `v` | 0.064 | 0.224 | 0.393 | 0.276 | 0.043 | 0.500 | 0.916 | 0.234 | 0.148 | 0.362 | 0.462 |
| `context` | 0.076 | 0.200 | 0.355 | 0.324 | 0.045 | 0.475 | 0.916 | 0.224 | 0.143 | 0.350 | 0.468 |
| `composed` | 0.069 | 0.235 | 0.353 | 0.292 | 0.051 | 0.473 | 0.911 | 0.213 | 0.130 | 0.346 | 0.492 |

- Live `GeoGLU` commutator ratio: mean `0.483`, energy-weighted `0.482` (random baseline `0.485`)
| Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.053 | 0.260 | 0.374 | 0.249 | 0.064 | 0.491 | 0.899 | 0.221 | 0.147 | 0.328 | 0.536 |
| `v` | 0.069 | 0.254 | 0.386 | 0.231 | 0.060 | 0.515 | 0.917 | 0.250 | 0.176 | 0.367 | 0.531 |
| `product` | 0.062 | 0.250 | 0.380 | 0.245 | 0.063 | 0.505 | 0.910 | 0.226 | 0.131 | 0.363 | 0.512 |
| `residual` | 0.096 | 0.247 | 0.361 | 0.276 | 0.021 | 0.478 | 0.887 | 0.336 | 0.322 | 0.376 | 0.518 |

### Layer 2 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | G4 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.058 | 0.264 | 0.374 | 0.239 | 0.065 | 0.497 | 0.904 |
| `3_cycles` | 0.053 | 0.288 | 0.350 | 0.260 | 0.049 | 0.452 | 0.920 |
| `5_cycles` | 0.050 | 0.192 | 0.417 | 0.233 | 0.109 | 0.575 | 0.877 |
| `double_swap` | 0.062 | 0.265 | 0.401 | 0.177 | 0.095 | 0.557 | 0.901 |

### Layer 2 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | G4 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.054 | 0.235 | 0.417 | 0.239 | 0.055 | 0.526 | 0.925 |
| `3_cycles` | 0.063 | 0.235 | 0.411 | 0.238 | 0.054 | 0.527 | 0.953 |
| `5_cycles` | 0.078 | 0.336 | 0.353 | 0.185 | 0.048 | 0.479 | 0.939 |
| `double_swap` | 0.102 | 0.283 | 0.363 | 0.217 | 0.036 | 0.500 | 0.924 |


# Attention Probe: `diag-res-gate + swiglu` on `oh_pose`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`DenseSwiGLUFFN`)
### Layer 0 Attention (`diag-res-gate`) — Live `[Q, C]` commutator ratio: mean `0.422`, weighted `0.426` (random `0.431`)
- Learned blend gates `g_h = σ(γ_h)` (0=copy, 1=geo; mean=`0.539`, range=`[0.510, 0.561]`): `[0.513, 0.510, 0.525, 0.537, 0.551, 0.557, 0.561, 0.559]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.128 | 0.364 | 0.392 | 0.116 | 0.520 | 0.609 |
| `k` | 0.100 | 0.329 | 0.374 | 0.196 | 0.474 | 0.579 |
| `v` | 0.098 | 0.331 | 0.428 | 0.143 | 0.526 | 0.585 |
| `context` | 0.115 | 0.352 | 0.405 | 0.129 | 0.519 | 0.584 |
| `composed` | 0.115 | 0.334 | 0.370 | 0.182 | 0.485 | 0.517 |

- Residual grade energy: `[0.131 | 0.403 | 0.349 | 0.117]`, even `0.480`, versor res `0.563`

## Layer 1 (`DenseSwiGLUFFN`)
### Layer 1 Attention (`diag-res-gate`) — Live `[Q, C]` commutator ratio: mean `0.450`, weighted `0.452` (random `0.431`)
- Learned blend gates `g_h = σ(γ_h)` (0=copy, 1=geo; mean=`0.551`, range=`[0.530, 0.581]`): `[0.538, 0.554, 0.581, 0.556, 0.530, 0.557, 0.545, 0.547]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.074 | 0.375 | 0.442 | 0.110 | 0.515 | 0.584 |
| `k` | 0.053 | 0.319 | 0.549 | 0.079 | 0.603 | 0.582 |
| `v` | 0.114 | 0.395 | 0.367 | 0.125 | 0.480 | 0.590 |
| `context` | 0.137 | 0.408 | 0.345 | 0.111 | 0.481 | 0.607 |
| `composed` | 0.098 | 0.412 | 0.401 | 0.088 | 0.499 | 0.489 |

- Residual grade energy: `[0.127 | 0.394 | 0.376 | 0.103]`, even `0.503`, versor res `0.554`

## Layer 2 (`DenseSwiGLUFFN`)
### Layer 2 Attention (`diag-res-gate`) — Live `[Q, C]` commutator ratio: mean `0.387`, weighted `0.375` (random `0.431`)
- Learned blend gates `g_h = σ(γ_h)` (0=copy, 1=geo; mean=`0.558`, range=`[0.544, 0.577]`): `[0.557, 0.574, 0.548, 0.577, 0.544, 0.545, 0.546, 0.571]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.168 | 0.347 | 0.333 | 0.151 | 0.502 | 0.567 |
| `k` | 0.139 | 0.471 | 0.297 | 0.093 | 0.436 | 0.590 |
| `v` | 0.104 | 0.400 | 0.350 | 0.146 | 0.454 | 0.573 |
| `context` | 0.100 | 0.351 | 0.315 | 0.234 | 0.415 | 0.586 |
| `composed` | 0.121 | 0.293 | 0.322 | 0.264 | 0.443 | 0.538 |

- Residual grade energy: `[0.178 | 0.320 | 0.353 | 0.150]`, even `0.531`, versor res `0.522`


# Attention Probe: `geo-gate[Cl(3,0)] + swiglu` on `oh_pose`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`DenseSwiGLUFFN`)
### Layer 0 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.323`, weighted `0.328` (random `0.431`)
- Learned blend gates `g_h = σ(γ_h)` (0=copy, 1=geo; mean=`0.551`, range=`[0.508, 0.585]`): `[0.543, 0.508, 0.540, 0.543, 0.566, 0.585, 0.554, 0.568]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.474 | 0.216 | 0.241 | 0.068 | 0.716 | 0.561 |
| `k` | 0.282 | 0.269 | 0.339 | 0.110 | 0.621 | 0.574 |
| `v` | 0.156 | 0.347 | 0.350 | 0.147 | 0.506 | 0.614 |
| `context` | 0.145 | 0.350 | 0.360 | 0.144 | 0.505 | 0.624 |
| `composed` | 0.126 | 0.365 | 0.368 | 0.141 | 0.495 | 0.660 |

- Residual grade energy: `[0.123 | 0.341 | 0.381 | 0.155]`, even `0.504`, versor res `0.574`

## Layer 1 (`DenseSwiGLUFFN`)
### Layer 1 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.390`, weighted `0.392` (random `0.431`)
- Learned blend gates `g_h = σ(γ_h)` (0=copy, 1=geo; mean=`0.573`, range=`[0.534, 0.636]`): `[0.572, 0.583, 0.549, 0.620, 0.551, 0.636, 0.534, 0.537]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.285 | 0.325 | 0.287 | 0.103 | 0.572 | 0.571 |
| `k` | 0.439 | 0.285 | 0.197 | 0.079 | 0.636 | 0.598 |
| `v` | 0.147 | 0.384 | 0.362 | 0.106 | 0.510 | 0.596 |
| `context` | 0.152 | 0.387 | 0.348 | 0.113 | 0.501 | 0.590 |
| `composed` | 0.133 | 0.377 | 0.367 | 0.123 | 0.500 | 0.637 |

- Residual grade energy: `[0.128 | 0.342 | 0.377 | 0.153]`, even `0.505`, versor res `0.580`

## Layer 2 (`DenseSwiGLUFFN`)
### Layer 2 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.422`, weighted `0.426` (random `0.431`)
- Learned blend gates `g_h = σ(γ_h)` (0=copy, 1=geo; mean=`0.591`, range=`[0.557, 0.626]`): `[0.609, 0.621, 0.557, 0.558, 0.585, 0.558, 0.610, 0.626]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.177 | 0.320 | 0.384 | 0.119 | 0.561 | 0.578 |
| `k` | 0.261 | 0.258 | 0.366 | 0.115 | 0.627 | 0.587 |
| `v` | 0.119 | 0.375 | 0.362 | 0.144 | 0.481 | 0.593 |
| `context` | 0.114 | 0.347 | 0.392 | 0.147 | 0.506 | 0.592 |
| `composed` | 0.113 | 0.366 | 0.395 | 0.126 | 0.508 | 0.647 |

- Residual grade energy: `[0.151 | 0.371 | 0.392 | 0.086]`, even `0.544`, versor res `0.553`


# Attention Probe: `sandwich-gate[Cl(3,0)] + swiglu` on `oh_pose`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`DenseSwiGLUFFN`)
### Layer 0 Attention (`sandwich-gate`) — Live `[Q, C]` commutator ratio: mean `0.498`, weighted `0.485` (random `0.431`)
- Learned blend gates `g_h = σ(γ_h)` (0=copy, 1=geo; mean=`0.531`, range=`[0.505, 0.566]`): `[0.505, 0.515, 0.533, 0.538, 0.562, 0.516, 0.566, 0.510]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.085 | 0.420 | 0.385 | 0.111 | 0.470 | 0.582 |
| `k` | 0.115 | 0.416 | 0.290 | 0.179 | 0.405 | 0.587 |
| `v` | 0.056 | 0.503 | 0.384 | 0.058 | 0.439 | 0.569 |
| `context` | 0.057 | 0.495 | 0.398 | 0.050 | 0.454 | 0.566 |
| `composed` | 0.196 | 0.354 | 0.299 | 0.150 | 0.495 | 0.588 |

- Residual grade energy: `[0.132 | 0.321 | 0.405 | 0.142]`, even `0.537`, versor res `0.575`

## Layer 1 (`DenseSwiGLUFFN`)
### Layer 1 Attention (`sandwich-gate`) — Live `[Q, C]` commutator ratio: mean `0.532`, weighted `0.547` (random `0.431`)
- Learned blend gates `g_h = σ(γ_h)` (0=copy, 1=geo; mean=`0.545`, range=`[0.537, 0.554]`): `[0.554, 0.537, 0.539, 0.539, 0.546, 0.548, 0.552, 0.549]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.071 | 0.417 | 0.451 | 0.061 | 0.521 | 0.546 |
| `k` | 0.095 | 0.451 | 0.381 | 0.074 | 0.475 | 0.591 |
| `v` | 0.039 | 0.462 | 0.464 | 0.035 | 0.503 | 0.571 |
| `context` | 0.040 | 0.463 | 0.465 | 0.032 | 0.505 | 0.570 |
| `composed` | 0.152 | 0.338 | 0.360 | 0.150 | 0.511 | 0.565 |

- Residual grade energy: `[0.141 | 0.340 | 0.383 | 0.136]`, even `0.524`, versor res `0.575`

## Layer 2 (`DenseSwiGLUFFN`)
### Layer 2 Attention (`sandwich-gate`) — Live `[Q, C]` commutator ratio: mean `0.501`, weighted `0.511` (random `0.431`)
- Learned blend gates `g_h = σ(γ_h)` (0=copy, 1=geo; mean=`0.585`, range=`[0.543, 0.634]`): `[0.622, 0.584, 0.543, 0.634, 0.580, 0.571, 0.555, 0.594]`
| Attn Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.097 | 0.423 | 0.380 | 0.100 | 0.477 | 0.577 |
| `k` | 0.083 | 0.455 | 0.370 | 0.091 | 0.454 | 0.650 |
| `v` | 0.057 | 0.395 | 0.502 | 0.046 | 0.559 | 0.561 |
| `context` | 0.049 | 0.433 | 0.488 | 0.030 | 0.537 | 0.552 |
| `composed` | 0.159 | 0.324 | 0.369 | 0.148 | 0.528 | 0.597 |

- Residual grade energy: `[0.187 | 0.295 | 0.405 | 0.113]`, even `0.592`, versor res `0.526`


# Attention Probe: `geo-gate[Cl(3,1)] + swiglu` on `oh_pose`

- Random Gaussian baselines (`Cl(3, 1)`): versor residual `0.907`, commutator ratio `0.485`

## Layer 0 (`DenseSwiGLUFFN`)
### Layer 0 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.408`, weighted `0.400` (random `0.485`)
- Learned blend gates `g_h = σ(γ_h)` (0=copy, 1=geo; mean=`0.559`, range=`[0.539, 0.583]`): `[0.539, 0.559, 0.583, 0.555]`
| Attn Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.307 | 0.207 | 0.287 | 0.153 | 0.046 | 0.640 | 0.853 | 0.228 | 0.141 | 0.330 | 0.545 |
| `k` | 0.269 | 0.233 | 0.296 | 0.163 | 0.039 | 0.604 | 0.875 | 0.174 | 0.070 | 0.305 | 0.476 |
| `v` | 0.063 | 0.296 | 0.361 | 0.221 | 0.059 | 0.483 | 0.911 | 0.232 | 0.118 | 0.367 | 0.442 |
| `context` | 0.055 | 0.297 | 0.354 | 0.231 | 0.063 | 0.472 | 0.910 | 0.226 | 0.126 | 0.369 | 0.432 |
| `composed` | 0.075 | 0.261 | 0.372 | 0.236 | 0.056 | 0.503 | 0.909 | 0.211 | 0.126 | 0.358 | 0.511 |

- Residual grade energy: `[0.059 | 0.220 | 0.389 | 0.257 | 0.075]`, even `0.523`, versor res `0.902`

## Layer 1 (`DenseSwiGLUFFN`)
### Layer 1 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.426`, weighted `0.426` (random `0.485`)
- Learned blend gates `g_h = σ(γ_h)` (0=copy, 1=geo; mean=`0.583`, range=`[0.580, 0.587]`): `[0.580, 0.582, 0.584, 0.587]`
| Attn Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.239 | 0.210 | 0.320 | 0.202 | 0.028 | 0.588 | 0.855 | 0.234 | 0.174 | 0.288 | 0.533 |
| `k` | 0.321 | 0.144 | 0.321 | 0.188 | 0.027 | 0.669 | 0.885 | 0.247 | 0.121 | 0.429 | 0.582 |
| `v` | 0.075 | 0.276 | 0.360 | 0.221 | 0.067 | 0.502 | 0.907 | 0.236 | 0.166 | 0.349 | 0.510 |
| `context` | 0.074 | 0.280 | 0.354 | 0.229 | 0.063 | 0.491 | 0.906 | 0.208 | 0.129 | 0.325 | 0.518 |
| `composed` | 0.065 | 0.247 | 0.377 | 0.247 | 0.064 | 0.507 | 0.911 | 0.221 | 0.138 | 0.349 | 0.503 |

- Residual grade energy: `[0.058 | 0.234 | 0.364 | 0.277 | 0.067]`, even `0.490`, versor res `0.900`

## Layer 2 (`DenseSwiGLUFFN`)
### Layer 2 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.468`, weighted `0.465` (random `0.485`)
- Learned blend gates `g_h = σ(γ_h)` (0=copy, 1=geo; mean=`0.583`, range=`[0.551, 0.601]`): `[0.593, 0.588, 0.551, 0.601]`
| Attn Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.098 | 0.204 | 0.402 | 0.247 | 0.050 | 0.550 | 0.922 | 0.271 | 0.187 | 0.434 | 0.472 |
| `k` | 0.253 | 0.203 | 0.335 | 0.155 | 0.054 | 0.642 | 0.860 | 0.223 | 0.083 | 0.376 | 0.383 |
| `v` | 0.078 | 0.261 | 0.377 | 0.221 | 0.063 | 0.518 | 0.919 | 0.230 | 0.170 | 0.339 | 0.519 |
| `context` | 0.084 | 0.269 | 0.399 | 0.193 | 0.055 | 0.538 | 0.915 | 0.280 | 0.236 | 0.400 | 0.571 |
| `composed` | 0.063 | 0.272 | 0.396 | 0.207 | 0.062 | 0.520 | 0.910 | 0.220 | 0.095 | 0.391 | 0.558 |

- Residual grade energy: `[0.100 | 0.248 | 0.309 | 0.275 | 0.067]`, even `0.476`, versor res `0.883`


# Attention Probe: `geo-gate[Cl(3,1)] + geoglu[Cl(3,1)]` on `oh_pose`

- Random Gaussian baselines (`Cl(3, 1)`): versor residual `0.907`, commutator ratio `0.485`

## Layer 0 (`GeoGLUFFN`)
### Layer 0 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.448`, weighted `0.443` (random `0.485`)
- Learned blend gates `g_h = σ(γ_h)` (0=copy, 1=geo; mean=`0.558`, range=`[0.540, 0.572]`): `[0.559, 0.540, 0.572, 0.560]`
| Attn Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.208 | 0.216 | 0.289 | 0.222 | 0.065 | 0.562 | 0.898 | 0.220 | 0.140 | 0.375 | 0.505 |
| `k` | 0.125 | 0.236 | 0.303 | 0.274 | 0.062 | 0.490 | 0.911 | 0.281 | 0.144 | 0.485 | 0.545 |
| `v` | 0.077 | 0.244 | 0.398 | 0.234 | 0.046 | 0.521 | 0.896 | 0.221 | 0.134 | 0.353 | 0.492 |
| `context` | 0.078 | 0.259 | 0.381 | 0.235 | 0.047 | 0.506 | 0.909 | 0.231 | 0.142 | 0.362 | 0.510 |
| `composed` | 0.064 | 0.234 | 0.371 | 0.268 | 0.063 | 0.498 | 0.903 | 0.196 | 0.110 | 0.324 | 0.485 |

- Live `GeoGLU` commutator ratio: mean `0.485`, energy-weighted `0.487` (random baseline `0.485`)
| Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.068 | 0.260 | 0.360 | 0.242 | 0.071 | 0.498 | 0.916 | 0.211 | 0.118 | 0.340 | 0.454 |
| `v` | 0.058 | 0.242 | 0.381 | 0.260 | 0.059 | 0.498 | 0.903 | 0.278 | 0.204 | 0.393 | 0.502 |
| `product` | 0.060 | 0.258 | 0.372 | 0.256 | 0.054 | 0.486 | 0.909 | 0.237 | 0.123 | 0.411 | 0.487 |
| `residual` | 0.043 | 0.246 | 0.389 | 0.248 | 0.074 | 0.506 | 0.891 | 0.242 | 0.195 | 0.341 | 0.532 |

### Layer 0 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | G4 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.102 | 0.251 | 0.346 | 0.231 | 0.069 | 0.518 | 0.903 |
| `reflections` | 0.069 | 0.245 | 0.344 | 0.261 | 0.082 | 0.494 | 0.912 |

### Layer 0 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | G4 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.055 | 0.235 | 0.366 | 0.278 | 0.066 | 0.487 | 0.921 |
| `reflections` | 0.068 | 0.268 | 0.389 | 0.216 | 0.059 | 0.516 | 0.931 |

## Layer 1 (`GeoGLUFFN`)
### Layer 1 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.414`, weighted `0.434` (random `0.485`)
- Learned blend gates `g_h = σ(γ_h)` (0=copy, 1=geo; mean=`0.576`, range=`[0.550, 0.627]`): `[0.563, 0.627, 0.565, 0.550]`
| Attn Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.277 | 0.171 | 0.311 | 0.211 | 0.031 | 0.618 | 0.796 | 0.282 | 0.206 | 0.396 | 0.470 |
| `k` | 0.174 | 0.186 | 0.411 | 0.209 | 0.020 | 0.606 | 0.944 | 0.236 | 0.133 | 0.423 | 0.481 |
| `v` | 0.073 | 0.301 | 0.352 | 0.236 | 0.037 | 0.463 | 0.897 | 0.176 | 0.089 | 0.285 | 0.483 |
| `context` | 0.079 | 0.289 | 0.342 | 0.244 | 0.047 | 0.467 | 0.914 | 0.182 | 0.092 | 0.298 | 0.469 |
| `composed` | 0.056 | 0.245 | 0.387 | 0.254 | 0.058 | 0.501 | 0.914 | 0.221 | 0.126 | 0.351 | 0.477 |

- Live `GeoGLU` commutator ratio: mean `0.481`, energy-weighted `0.483` (random baseline `0.485`)
| Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.064 | 0.233 | 0.385 | 0.241 | 0.077 | 0.526 | 0.912 | 0.233 | 0.158 | 0.361 | 0.458 |
| `v` | 0.067 | 0.246 | 0.359 | 0.262 | 0.065 | 0.492 | 0.905 | 0.273 | 0.185 | 0.410 | 0.510 |
| `product` | 0.068 | 0.230 | 0.383 | 0.254 | 0.065 | 0.516 | 0.913 | 0.244 | 0.165 | 0.382 | 0.494 |
| `residual` | 0.055 | 0.250 | 0.383 | 0.243 | 0.069 | 0.507 | 0.900 | 0.216 | 0.155 | 0.318 | 0.566 |

### Layer 1 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | G4 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.075 | 0.223 | 0.348 | 0.249 | 0.104 | 0.528 | 0.897 |
| `reflections` | 0.096 | 0.219 | 0.362 | 0.205 | 0.118 | 0.576 | 0.927 |

### Layer 1 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | G4 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.059 | 0.192 | 0.380 | 0.310 | 0.059 | 0.498 | 0.899 |
| `reflections` | 0.086 | 0.259 | 0.348 | 0.257 | 0.050 | 0.484 | 0.902 |

## Layer 2 (`GeoGLUFFN`)
### Layer 2 Attention (`geo-gate`) — Live `[Q, C]` commutator ratio: mean `0.453`, weighted `0.445` (random `0.485`)
- Learned blend gates `g_h = σ(γ_h)` (0=copy, 1=geo; mean=`0.581`, range=`[0.544, 0.602]`): `[0.581, 0.544, 0.598, 0.602]`
| Attn Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q` | 0.127 | 0.219 | 0.387 | 0.202 | 0.065 | 0.578 | 0.904 | 0.246 | 0.182 | 0.369 | 0.479 |
| `k` | 0.370 | 0.175 | 0.256 | 0.119 | 0.080 | 0.706 | 0.866 | 0.252 | 0.180 | 0.398 | 0.683 |
| `v` | 0.088 | 0.283 | 0.349 | 0.226 | 0.053 | 0.491 | 0.902 | 0.272 | 0.212 | 0.374 | 0.548 |
| `context` | 0.089 | 0.272 | 0.359 | 0.231 | 0.048 | 0.496 | 0.906 | 0.334 | 0.288 | 0.413 | 0.598 |
| `composed` | 0.067 | 0.259 | 0.374 | 0.241 | 0.059 | 0.499 | 0.903 | 0.266 | 0.190 | 0.384 | 0.525 |

- Live `GeoGLU` commutator ratio: mean `0.483`, energy-weighted `0.484` (random baseline `0.485`)
| Stream | G0 | G1 | G2 | G3 | G4 | Even | Versor Res | TimeAxis | TimeCone | NullProx | BoostBiv |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.057 | 0.253 | 0.372 | 0.258 | 0.060 | 0.489 | 0.907 | 0.228 | 0.159 | 0.347 | 0.497 |
| `v` | 0.059 | 0.251 | 0.373 | 0.250 | 0.067 | 0.499 | 0.914 | 0.247 | 0.170 | 0.370 | 0.488 |
| `product` | 0.067 | 0.247 | 0.380 | 0.247 | 0.058 | 0.505 | 0.906 | 0.247 | 0.165 | 0.403 | 0.512 |
| `residual` | 0.076 | 0.213 | 0.405 | 0.223 | 0.084 | 0.565 | 0.865 | 0.327 | 0.302 | 0.384 | 0.618 |

### Layer 2 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | G4 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.062 | 0.256 | 0.372 | 0.249 | 0.062 | 0.495 | 0.904 |
| `reflections` | 0.057 | 0.316 | 0.334 | 0.237 | 0.056 | 0.447 | 0.913 |

### Layer 2 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | G4 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.059 | 0.224 | 0.383 | 0.255 | 0.080 | 0.521 | 0.915 |
| `reflections` | 0.064 | 0.266 | 0.364 | 0.243 | 0.063 | 0.490 | 0.893 |

