# Internal Multivector Probes: `s5_seq` (`Cl(3, 0)`, `N=4000`)

| Arm | n | Params (FFN) | FFN Width | Val Final | Test All | Test Final | OOD Final | Train Final | Steps->99% | Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense-gelu` | 3 | 157,688 (99,264) | 256 | 0.748 | 0.926 | 0.704 | 0.031 | 1.000 | — | 7.2 |
| `dense-swiglu` | 3 | 157,556 (99,132) | 170 | 0.568 | 0.886 | 0.547 | 0.027 | 1.000 | — | 7.2 |
| `dense-geoglu` | 3 | 156,392 (97,968) | 168 | 0.576 | 0.885 | 0.541 | 0.035 | 1.000 | — | 8.2 |
| `dense-geoglu-silu` | 3 | 156,392 (97,968) | 168 | 0.611 | 0.900 | 0.600 | 0.021 | 1.000 | — | 8.5 |
| `dense-sandwich` | 3 | 156,392 (97,968) | 168 | 0.395 | 0.836 | 0.346 | 0.035 | 1.000 | — | 11.4 |
| `scrambled-geoglu` | 3 | 156,392 (97,968) | 168 | 0.590 | 0.888 | 0.554 | 0.014 | 1.000 | — | 8.1 |
| `clifford-bladegelu` | 3 | 157,760 (99,336) | 1944 | 0.592 | 0.892 | 0.569 | 0.030 | 1.000 | — | 8.0 |
| `scrambled-bladegelu` | 3 | 157,760 (99,336) | 1944 | 0.541 | 0.885 | 0.541 | 0.039 | 1.000 | — | 8.0 |

# Internal Probe: `dense-gelu`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`DenseGELUFFN`)
- Residual grade energy: `[0.125 | 0.373 | 0.384 | 0.118]`, even `0.509`, versor res `0.590`

## Layer 1 (`DenseGELUFFN`)
- Residual grade energy: `[0.119 | 0.363 | 0.388 | 0.130]`, even `0.508`, versor res `0.585`

## Layer 2 (`DenseGELUFFN`)
- Residual grade energy: `[0.127 | 0.349 | 0.403 | 0.121]`, even `0.530`, versor res `0.596`

# Internal Probe: `dense-swiglu`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`DenseSwiGLUFFN`)
- Residual grade energy: `[0.115 | 0.383 | 0.384 | 0.119]`, even `0.498`, versor res `0.591`

## Layer 1 (`DenseSwiGLUFFN`)
- Residual grade energy: `[0.117 | 0.388 | 0.368 | 0.127]`, even `0.485`, versor res `0.590`

## Layer 2 (`DenseSwiGLUFFN`)
- Residual grade energy: `[0.118 | 0.379 | 0.381 | 0.122]`, even `0.499`, versor res `0.604`

# Internal Probe: `dense-geoglu`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.432`, energy-weighted `0.431` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.126 | 0.371 | 0.385 | 0.118 | 0.511 | 0.583 |
| `v` | 0.109 | 0.368 | 0.395 | 0.127 | 0.504 | 0.586 |
| `product` | 0.129 | 0.374 | 0.363 | 0.134 | 0.492 | 0.653 |
| `residual` | 0.112 | 0.395 | 0.374 | 0.118 | 0.487 | 0.587 |

### Layer 0 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.137 | 0.364 | 0.380 | 0.119 | 0.517 | 0.580 |
| `3_cycles` | 0.104 | 0.345 | 0.452 | 0.099 | 0.556 | 0.547 |
| `5_cycles` | 0.101 | 0.393 | 0.401 | 0.105 | 0.501 | 0.562 |
| `double_swap` | 0.100 | 0.352 | 0.348 | 0.200 | 0.447 | 0.588 |


### Layer 0 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.097 | 0.375 | 0.395 | 0.134 | 0.491 | 0.582 |
| `3_cycles` | 0.112 | 0.328 | 0.414 | 0.146 | 0.526 | 0.585 |
| `5_cycles` | 0.101 | 0.449 | 0.339 | 0.111 | 0.440 | 0.602 |
| `double_swap` | 0.142 | 0.392 | 0.349 | 0.117 | 0.490 | 0.611 |


## Layer 1 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.432`, energy-weighted `0.431` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.123 | 0.368 | 0.382 | 0.127 | 0.505 | 0.585 |
| `v` | 0.116 | 0.377 | 0.377 | 0.130 | 0.493 | 0.588 |
| `product` | 0.124 | 0.373 | 0.377 | 0.126 | 0.501 | 0.656 |
| `residual` | 0.123 | 0.384 | 0.375 | 0.117 | 0.499 | 0.591 |

### Layer 1 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.098 | 0.376 | 0.377 | 0.149 | 0.475 | 0.599 |
| `3_cycles` | 0.133 | 0.357 | 0.368 | 0.142 | 0.501 | 0.597 |
| `5_cycles` | 0.141 | 0.374 | 0.383 | 0.102 | 0.524 | 0.564 |
| `double_swap` | 0.158 | 0.326 | 0.428 | 0.089 | 0.586 | 0.589 |


### Layer 1 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.129 | 0.379 | 0.361 | 0.131 | 0.490 | 0.591 |
| `3_cycles` | 0.114 | 0.399 | 0.355 | 0.133 | 0.469 | 0.565 |
| `5_cycles` | 0.084 | 0.412 | 0.339 | 0.165 | 0.422 | 0.584 |
| `double_swap` | 0.106 | 0.513 | 0.296 | 0.085 | 0.402 | 0.611 |


## Layer 2 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.430`, energy-weighted `0.430` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.126 | 0.383 | 0.378 | 0.114 | 0.503 | 0.587 |
| `v` | 0.131 | 0.364 | 0.373 | 0.132 | 0.504 | 0.581 |
| `product` | 0.126 | 0.371 | 0.377 | 0.126 | 0.503 | 0.655 |
| `residual` | 0.133 | 0.365 | 0.387 | 0.115 | 0.519 | 0.600 |

### Layer 2 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.143 | 0.370 | 0.385 | 0.102 | 0.528 | 0.584 |
| `3_cycles` | 0.132 | 0.397 | 0.358 | 0.113 | 0.490 | 0.560 |
| `5_cycles` | 0.121 | 0.402 | 0.348 | 0.129 | 0.469 | 0.574 |
| `double_swap` | 0.095 | 0.401 | 0.388 | 0.116 | 0.483 | 0.606 |


### Layer 2 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.156 | 0.324 | 0.384 | 0.136 | 0.540 | 0.597 |
| `3_cycles` | 0.143 | 0.320 | 0.408 | 0.130 | 0.551 | 0.611 |
| `5_cycles` | 0.151 | 0.351 | 0.384 | 0.114 | 0.535 | 0.573 |
| `double_swap` | 0.130 | 0.399 | 0.275 | 0.196 | 0.405 | 0.597 |


# Internal Probe: `dense-geoglu-silu`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.428`, energy-weighted `0.428` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.117 | 0.378 | 0.362 | 0.143 | 0.479 | 0.563 |
| `v` | 0.110 | 0.399 | 0.368 | 0.123 | 0.478 | 0.585 |
| `product` | 0.127 | 0.379 | 0.369 | 0.125 | 0.496 | 0.648 |
| `residual` | 0.107 | 0.399 | 0.376 | 0.118 | 0.483 | 0.592 |

### Layer 0 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.090 | 0.416 | 0.352 | 0.143 | 0.441 | 0.523 |
| `3_cycles` | 0.069 | 0.481 | 0.342 | 0.108 | 0.411 | 0.545 |
| `5_cycles` | 0.129 | 0.304 | 0.424 | 0.143 | 0.553 | 0.560 |
| `double_swap` | 0.092 | 0.385 | 0.375 | 0.148 | 0.467 | 0.537 |


### Layer 0 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.109 | 0.398 | 0.364 | 0.129 | 0.473 | 0.566 |
| `3_cycles` | 0.105 | 0.374 | 0.377 | 0.144 | 0.481 | 0.580 |
| `5_cycles` | 0.099 | 0.461 | 0.337 | 0.103 | 0.435 | 0.596 |
| `double_swap` | 0.130 | 0.399 | 0.359 | 0.112 | 0.489 | 0.611 |


## Layer 1 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.432`, energy-weighted `0.432` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.130 | 0.365 | 0.377 | 0.128 | 0.507 | 0.562 |
| `v` | 0.113 | 0.383 | 0.385 | 0.119 | 0.498 | 0.589 |
| `product` | 0.126 | 0.373 | 0.382 | 0.120 | 0.507 | 0.649 |
| `residual` | 0.127 | 0.382 | 0.376 | 0.116 | 0.503 | 0.583 |

### Layer 1 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.114 | 0.342 | 0.357 | 0.188 | 0.471 | 0.541 |
| `3_cycles` | 0.137 | 0.382 | 0.356 | 0.125 | 0.494 | 0.570 |
| `5_cycles` | 0.151 | 0.340 | 0.439 | 0.069 | 0.591 | 0.518 |
| `double_swap` | 0.202 | 0.288 | 0.366 | 0.145 | 0.568 | 0.521 |


### Layer 1 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.115 | 0.409 | 0.359 | 0.117 | 0.475 | 0.605 |
| `3_cycles` | 0.145 | 0.352 | 0.417 | 0.087 | 0.561 | 0.543 |
| `5_cycles` | 0.145 | 0.359 | 0.334 | 0.162 | 0.478 | 0.619 |
| `double_swap` | 0.107 | 0.370 | 0.392 | 0.131 | 0.499 | 0.603 |


## Layer 2 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.420`, energy-weighted `0.415` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.140 | 0.368 | 0.376 | 0.116 | 0.516 | 0.535 |
| `v` | 0.126 | 0.389 | 0.357 | 0.128 | 0.483 | 0.588 |
| `product` | 0.136 | 0.367 | 0.373 | 0.124 | 0.509 | 0.644 |
| `residual` | 0.123 | 0.374 | 0.389 | 0.115 | 0.511 | 0.598 |

### Layer 2 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.179 | 0.310 | 0.400 | 0.112 | 0.579 | 0.533 |
| `3_cycles` | 0.199 | 0.332 | 0.350 | 0.119 | 0.549 | 0.564 |
| `5_cycles` | 0.150 | 0.381 | 0.339 | 0.130 | 0.489 | 0.552 |
| `double_swap` | 0.210 | 0.344 | 0.293 | 0.152 | 0.503 | 0.621 |


### Layer 2 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.107 | 0.373 | 0.374 | 0.146 | 0.481 | 0.576 |
| `3_cycles` | 0.147 | 0.419 | 0.338 | 0.096 | 0.485 | 0.582 |
| `5_cycles` | 0.139 | 0.383 | 0.322 | 0.156 | 0.461 | 0.646 |
| `double_swap` | 0.088 | 0.460 | 0.375 | 0.077 | 0.463 | 0.632 |


# Internal Probe: `dense-sandwich`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.455`, energy-weighted `0.458` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.116 | 0.364 | 0.396 | 0.124 | 0.512 | 0.586 |
| `v` | 0.081 | 0.411 | 0.429 | 0.078 | 0.511 | 0.581 |
| `product` | 0.161 | 0.337 | 0.344 | 0.159 | 0.504 | 0.668 |
| `residual` | 0.117 | 0.382 | 0.368 | 0.132 | 0.486 | 0.587 |

### Layer 0 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.102 | 0.349 | 0.428 | 0.121 | 0.530 | 0.621 |
| `3_cycles` | 0.107 | 0.395 | 0.414 | 0.084 | 0.521 | 0.588 |
| `5_cycles` | 0.087 | 0.387 | 0.394 | 0.133 | 0.480 | 0.588 |
| `double_swap` | 0.148 | 0.311 | 0.452 | 0.088 | 0.601 | 0.557 |


### Layer 0 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.070 | 0.421 | 0.448 | 0.061 | 0.518 | 0.574 |
| `3_cycles` | 0.093 | 0.414 | 0.431 | 0.061 | 0.524 | 0.594 |
| `5_cycles` | 0.070 | 0.415 | 0.440 | 0.075 | 0.509 | 0.583 |
| `double_swap` | 0.068 | 0.359 | 0.500 | 0.072 | 0.569 | 0.589 |


## Layer 1 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.456`, energy-weighted `0.458` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.117 | 0.394 | 0.348 | 0.142 | 0.464 | 0.586 |
| `v` | 0.080 | 0.446 | 0.396 | 0.078 | 0.476 | 0.580 |
| `product` | 0.163 | 0.358 | 0.324 | 0.155 | 0.487 | 0.664 |
| `residual` | 0.119 | 0.382 | 0.372 | 0.127 | 0.492 | 0.590 |

### Layer 1 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.095 | 0.397 | 0.313 | 0.195 | 0.408 | 0.571 |
| `3_cycles` | 0.145 | 0.412 | 0.276 | 0.167 | 0.421 | 0.587 |
| `5_cycles` | 0.079 | 0.440 | 0.301 | 0.180 | 0.380 | 0.533 |
| `double_swap` | 0.089 | 0.502 | 0.309 | 0.100 | 0.398 | 0.612 |


### Layer 1 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.087 | 0.477 | 0.369 | 0.066 | 0.457 | 0.567 |
| `3_cycles` | 0.086 | 0.447 | 0.386 | 0.081 | 0.472 | 0.559 |
| `5_cycles` | 0.050 | 0.509 | 0.377 | 0.064 | 0.427 | 0.602 |
| `double_swap` | 0.054 | 0.493 | 0.376 | 0.076 | 0.430 | 0.607 |


## Layer 2 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.451`, energy-weighted `0.454` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.133 | 0.367 | 0.381 | 0.119 | 0.514 | 0.579 |
| `v` | 0.082 | 0.425 | 0.406 | 0.087 | 0.488 | 0.582 |
| `product` | 0.164 | 0.344 | 0.331 | 0.161 | 0.495 | 0.667 |
| `residual` | 0.116 | 0.372 | 0.385 | 0.127 | 0.501 | 0.594 |

### Layer 2 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.113 | 0.384 | 0.398 | 0.105 | 0.511 | 0.583 |
| `3_cycles` | 0.163 | 0.402 | 0.328 | 0.108 | 0.491 | 0.572 |
| `5_cycles` | 0.143 | 0.398 | 0.336 | 0.123 | 0.479 | 0.608 |
| `double_swap` | 0.143 | 0.359 | 0.405 | 0.093 | 0.548 | 0.593 |


### Layer 2 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.064 | 0.451 | 0.436 | 0.049 | 0.500 | 0.591 |
| `3_cycles` | 0.060 | 0.509 | 0.349 | 0.082 | 0.409 | 0.590 |
| `5_cycles` | 0.063 | 0.459 | 0.409 | 0.068 | 0.473 | 0.585 |
| `double_swap` | 0.088 | 0.398 | 0.445 | 0.069 | 0.533 | 0.573 |


# Internal Probe: `scrambled-geoglu`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.431`, energy-weighted `0.434` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.135 | 0.376 | 0.374 | 0.115 | 0.509 | 0.581 |
| `v` | 0.116 | 0.360 | 0.383 | 0.140 | 0.500 | 0.587 |
| `product` | 0.114 | 0.374 | 0.381 | 0.131 | 0.495 | 0.592 |
| `residual` | 0.121 | 0.386 | 0.368 | 0.125 | 0.490 | 0.589 |

### Layer 0 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.154 | 0.346 | 0.368 | 0.133 | 0.521 | 0.588 |
| `3_cycles` | 0.102 | 0.466 | 0.363 | 0.069 | 0.465 | 0.594 |
| `5_cycles` | 0.150 | 0.397 | 0.327 | 0.126 | 0.477 | 0.583 |
| `double_swap` | 0.145 | 0.335 | 0.384 | 0.136 | 0.529 | 0.600 |


### Layer 0 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.139 | 0.365 | 0.376 | 0.120 | 0.514 | 0.564 |
| `3_cycles` | 0.112 | 0.373 | 0.313 | 0.203 | 0.425 | 0.560 |
| `5_cycles` | 0.116 | 0.349 | 0.394 | 0.141 | 0.510 | 0.600 |
| `double_swap` | 0.138 | 0.361 | 0.390 | 0.111 | 0.528 | 0.586 |


## Layer 1 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.433`, energy-weighted `0.433` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.127 | 0.372 | 0.371 | 0.130 | 0.498 | 0.592 |
| `v` | 0.112 | 0.370 | 0.389 | 0.129 | 0.501 | 0.583 |
| `product` | 0.123 | 0.380 | 0.380 | 0.117 | 0.503 | 0.589 |
| `residual` | 0.123 | 0.372 | 0.392 | 0.114 | 0.515 | 0.589 |

### Layer 1 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.141 | 0.361 | 0.359 | 0.139 | 0.500 | 0.585 |
| `3_cycles` | 0.131 | 0.331 | 0.365 | 0.174 | 0.495 | 0.597 |
| `5_cycles` | 0.131 | 0.356 | 0.360 | 0.154 | 0.490 | 0.607 |
| `double_swap` | 0.123 | 0.412 | 0.349 | 0.115 | 0.473 | 0.537 |


### Layer 1 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.093 | 0.388 | 0.388 | 0.131 | 0.481 | 0.597 |
| `3_cycles` | 0.053 | 0.451 | 0.406 | 0.090 | 0.460 | 0.594 |
| `5_cycles` | 0.144 | 0.385 | 0.357 | 0.113 | 0.502 | 0.583 |
| `double_swap` | 0.083 | 0.359 | 0.403 | 0.155 | 0.486 | 0.578 |


## Layer 2 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.427`, energy-weighted `0.427` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.124 | 0.359 | 0.387 | 0.131 | 0.510 | 0.590 |
| `v` | 0.120 | 0.374 | 0.368 | 0.138 | 0.488 | 0.589 |
| `product` | 0.127 | 0.373 | 0.372 | 0.129 | 0.498 | 0.589 |
| `residual` | 0.129 | 0.362 | 0.390 | 0.118 | 0.519 | 0.598 |

### Layer 2 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.130 | 0.319 | 0.412 | 0.140 | 0.541 | 0.573 |
| `3_cycles` | 0.130 | 0.372 | 0.382 | 0.116 | 0.512 | 0.613 |
| `5_cycles` | 0.117 | 0.327 | 0.452 | 0.105 | 0.569 | 0.599 |
| `double_swap` | 0.133 | 0.272 | 0.505 | 0.089 | 0.638 | 0.521 |


### Layer 2 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `transpositions` | 0.143 | 0.328 | 0.387 | 0.142 | 0.530 | 0.575 |
| `3_cycles` | 0.103 | 0.380 | 0.365 | 0.153 | 0.467 | 0.599 |
| `5_cycles` | 0.108 | 0.428 | 0.368 | 0.097 | 0.476 | 0.593 |
| `double_swap` | 0.097 | 0.337 | 0.449 | 0.116 | 0.546 | 0.557 |


# Internal Probe: `clifford-bladegelu`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`CliffordLinearFFN`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pre_act` | 0.129 | 0.378 | 0.369 | 0.123 | 0.499 | 0.601 |
| `post_act` | 0.131 | 0.381 | 0.363 | 0.124 | 0.495 | 0.591 |
| `residual` | 0.106 | 0.368 | 0.381 | 0.145 | 0.488 | 0.584 |

## Layer 1 (`CliffordLinearFFN`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pre_act` | 0.126 | 0.381 | 0.372 | 0.122 | 0.498 | 0.600 |
| `post_act` | 0.126 | 0.377 | 0.372 | 0.125 | 0.498 | 0.594 |
| `residual` | 0.095 | 0.359 | 0.390 | 0.155 | 0.486 | 0.588 |

## Layer 2 (`CliffordLinearFFN`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pre_act` | 0.130 | 0.376 | 0.369 | 0.125 | 0.498 | 0.597 |
| `post_act` | 0.119 | 0.373 | 0.381 | 0.127 | 0.500 | 0.575 |
| `residual` | 0.125 | 0.380 | 0.370 | 0.125 | 0.495 | 0.590 |

# Internal Probe: `scrambled-bladegelu`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`CliffordLinearFFN`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pre_act` | 0.119 | 0.375 | 0.375 | 0.132 | 0.493 | 0.588 |
| `post_act` | 0.127 | 0.372 | 0.371 | 0.130 | 0.498 | 0.590 |
| `residual` | 0.113 | 0.373 | 0.400 | 0.114 | 0.513 | 0.584 |

## Layer 1 (`CliffordLinearFFN`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pre_act` | 0.127 | 0.374 | 0.373 | 0.126 | 0.500 | 0.586 |
| `post_act` | 0.121 | 0.389 | 0.372 | 0.119 | 0.493 | 0.579 |
| `residual` | 0.115 | 0.396 | 0.373 | 0.116 | 0.488 | 0.584 |

## Layer 2 (`CliffordLinearFFN`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pre_act` | 0.128 | 0.373 | 0.372 | 0.127 | 0.500 | 0.589 |
| `post_act` | 0.121 | 0.377 | 0.378 | 0.124 | 0.499 | 0.554 |
| `residual` | 0.126 | 0.357 | 0.396 | 0.121 | 0.522 | 0.587 |

