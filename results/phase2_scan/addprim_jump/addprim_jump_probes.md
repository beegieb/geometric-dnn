# SCAN Probe: `dense-gelu` (`addprim_jump`, N=2000)

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`DenseGELUFFN`)
- Residual grade energy: `[0.116 | 0.371 | 0.393 | 0.120]`, even `0.509`, versor res `0.576`

## Layer 1 (`DenseGELUFFN`)
- Residual grade energy: `[0.128 | 0.376 | 0.366 | 0.131]`, even `0.494`, versor res `0.577`

## Layer 2 (`DenseGELUFFN`)
- Residual grade energy: `[0.114 | 0.402 | 0.360 | 0.125]`, even `0.474`, versor res `0.598`

### Canonical SCAN English Word 3D Angles
- `tok_emb` `vector_3d` (top head 4, norm=0.168): left↔right: 24.6°, walk↔run: 88.2°, walk↔jump: 68.7°, run↔jump: 77.9°, walk↔look: 143.8°
- `tok_emb` `bivector_axis_3d` (top head 10, norm=0.170): left↔right: 124.3°, and↔after: 74.6°, twice↔thrice: 73.7°, opposite↔around: 26.8°

# SCAN Probe: `dense-swiglu` (`addprim_jump`, N=2000)

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`DenseSwiGLUFFN`)
- Residual grade energy: `[0.119 | 0.371 | 0.394 | 0.116]`, even `0.512`, versor res `0.595`

## Layer 1 (`DenseSwiGLUFFN`)
- Residual grade energy: `[0.113 | 0.378 | 0.379 | 0.130]`, even `0.492`, versor res `0.594`

## Layer 2 (`DenseSwiGLUFFN`)
- Residual grade energy: `[0.109 | 0.390 | 0.363 | 0.138]`, even `0.472`, versor res `0.602`

### Canonical SCAN English Word 3D Angles
- `tok_emb` `vector_3d` (top head 4, norm=0.166): left↔right: 27.4°, walk↔run: 75.3°, walk↔jump: 104.2°, run↔jump: 129.2°, walk↔look: 128.7°
- `tok_emb` `bivector_axis_3d` (top head 4, norm=0.137): left↔right: 44.4°, and↔after: 57.4°, twice↔thrice: 58.8°, opposite↔around: 9.8°

# SCAN Probe: `dense-geoglu` (`addprim_jump`, N=2000)

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.428`, energy-weighted `0.424` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.127 | 0.354 | 0.392 | 0.127 | 0.520 | 0.586 |
| `v` | 0.120 | 0.374 | 0.366 | 0.140 | 0.486 | 0.590 |
| `product` | 0.123 | 0.382 | 0.374 | 0.120 | 0.497 | 0.657 |
| `residual` | 0.106 | 0.412 | 0.372 | 0.110 | 0.478 | 0.589 |

### Layer 0 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.119 | 0.272 | 0.301 | 0.108 | 0.421 | 0.470 |
| `directions` | 0.164 | 0.325 | 0.379 | 0.131 | 0.543 | 0.587 |
| `spatial_mods` | 0.128 | 0.375 | 0.345 | 0.152 | 0.473 | 0.582 |
| `repeat_mods` | 0.165 | 0.331 | 0.358 | 0.145 | 0.524 | 0.565 |
| `conjunctions` | 0.161 | 0.385 | 0.350 | 0.105 | 0.511 | 0.582 |
| `actions` | 0.107 | 0.293 | 0.322 | 0.112 | 0.429 | 0.483 |


### Layer 0 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.089 | 0.290 | 0.316 | 0.104 | 0.405 | 0.477 |
| `directions` | 0.124 | 0.367 | 0.404 | 0.105 | 0.528 | 0.591 |
| `spatial_mods` | 0.114 | 0.347 | 0.407 | 0.131 | 0.521 | 0.636 |
| `repeat_mods` | 0.199 | 0.332 | 0.377 | 0.091 | 0.577 | 0.597 |
| `conjunctions` | 0.178 | 0.349 | 0.371 | 0.102 | 0.549 | 0.608 |
| `actions` | 0.095 | 0.288 | 0.339 | 0.111 | 0.434 | 0.487 |


## Layer 1 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.454`, energy-weighted `0.462` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.117 | 0.387 | 0.395 | 0.102 | 0.511 | 0.610 |
| `v` | 0.111 | 0.365 | 0.417 | 0.106 | 0.529 | 0.594 |
| `product` | 0.133 | 0.374 | 0.380 | 0.113 | 0.513 | 0.667 |
| `residual` | 0.087 | 0.428 | 0.378 | 0.107 | 0.466 | 0.591 |

### Layer 1 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.124 | 0.308 | 0.291 | 0.077 | 0.415 | 0.484 |
| `directions` | 0.148 | 0.364 | 0.342 | 0.146 | 0.490 | 0.579 |
| `spatial_mods` | 0.147 | 0.347 | 0.384 | 0.122 | 0.531 | 0.589 |
| `repeat_mods` | 0.111 | 0.396 | 0.356 | 0.137 | 0.467 | 0.622 |
| `conjunctions` | 0.124 | 0.384 | 0.367 | 0.124 | 0.491 | 0.631 |
| `actions` | 0.133 | 0.298 | 0.312 | 0.090 | 0.445 | 0.491 |


### Layer 1 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.086 | 0.270 | 0.341 | 0.102 | 0.427 | 0.477 |
| `directions` | 0.124 | 0.355 | 0.406 | 0.116 | 0.530 | 0.601 |
| `spatial_mods` | 0.117 | 0.359 | 0.400 | 0.125 | 0.516 | 0.594 |
| `repeat_mods` | 0.182 | 0.383 | 0.338 | 0.096 | 0.521 | 0.607 |
| `conjunctions` | 0.126 | 0.331 | 0.446 | 0.097 | 0.572 | 0.588 |
| `actions` | 0.083 | 0.302 | 0.340 | 0.108 | 0.423 | 0.498 |


## Layer 2 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.427`, energy-weighted `0.430` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.117 | 0.378 | 0.376 | 0.129 | 0.493 | 0.608 |
| `v` | 0.113 | 0.388 | 0.365 | 0.134 | 0.478 | 0.606 |
| `product` | 0.119 | 0.381 | 0.372 | 0.127 | 0.492 | 0.671 |
| `residual` | 0.108 | 0.406 | 0.374 | 0.112 | 0.482 | 0.609 |

### Layer 2 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.093 | 0.299 | 0.309 | 0.098 | 0.403 | 0.474 |
| `directions` | 0.114 | 0.384 | 0.387 | 0.115 | 0.501 | 0.608 |
| `spatial_mods` | 0.101 | 0.379 | 0.397 | 0.123 | 0.498 | 0.567 |
| `repeat_mods` | 0.137 | 0.396 | 0.340 | 0.127 | 0.477 | 0.605 |
| `conjunctions` | 0.116 | 0.369 | 0.384 | 0.130 | 0.500 | 0.603 |
| `actions` | 0.096 | 0.326 | 0.314 | 0.097 | 0.410 | 0.501 |


### Layer 2 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.101 | 0.308 | 0.272 | 0.119 | 0.374 | 0.487 |
| `directions` | 0.106 | 0.437 | 0.324 | 0.134 | 0.430 | 0.597 |
| `spatial_mods` | 0.120 | 0.413 | 0.335 | 0.132 | 0.455 | 0.591 |
| `repeat_mods` | 0.122 | 0.372 | 0.374 | 0.132 | 0.496 | 0.573 |
| `conjunctions` | 0.131 | 0.425 | 0.314 | 0.130 | 0.445 | 0.594 |
| `actions` | 0.088 | 0.313 | 0.322 | 0.110 | 0.410 | 0.504 |


### Canonical SCAN English Word 3D Angles
- `tok_emb` `vector_3d` (top head 4, norm=0.153): left↔right: 16.7°, walk↔run: 71.8°, walk↔jump: 131.3°, run↔jump: 141.9°, walk↔look: 136.5°
- `tok_emb` `bivector_axis_3d` (top head 10, norm=0.154): left↔right: 136.1°, and↔after: 114.1°, twice↔thrice: 47.3°, opposite↔around: 18.0°
- `L0.u_by_token` `vector_3d` (top head 27, norm=0.407): left↔right: 72.7°, walk↔run: 12.1°, walk↔jump: 174.0°, run↔jump: 167.6°, walk↔look: 14.6°
- `L0.u_by_token` `bivector_axis_3d` (top head 9, norm=0.417): left↔right: 99.2°, and↔after: 47.8°, twice↔thrice: 49.5°, opposite↔around: 143.6°
- `L0.v_by_token` `vector_3d` (top head 0, norm=0.378): left↔right: 160.1°, walk↔run: 43.7°, walk↔jump: 157.8°, run↔jump: 114.3°, walk↔look: 18.4°
- `L0.v_by_token` `bivector_axis_3d` (top head 15, norm=0.394): left↔right: 144.4°, and↔after: 119.9°, twice↔thrice: 12.6°, opposite↔around: 151.4°
- `L1.u_by_token` `vector_3d` (top head 9, norm=0.239): left↔right: 130.9°, walk↔run: 104.3°, walk↔jump: 108.3°, run↔jump: 113.4°, walk↔look: 70.3°
- `L1.u_by_token` `bivector_axis_3d` (top head 12, norm=0.247): left↔right: 170.7°, and↔after: 14.3°, twice↔thrice: 5.1°, opposite↔around: 75.3°
- `L1.v_by_token` `vector_3d` (top head 3, norm=0.247): left↔right: 163.8°, walk↔run: 93.8°, walk↔jump: 114.3°, run↔jump: 151.6°, walk↔look: 75.0°
- `L1.v_by_token` `bivector_axis_3d` (top head 0, norm=0.269): left↔right: 116.1°, and↔after: 22.5°, twice↔thrice: 31.0°, opposite↔around: 38.3°
- `L2.u_by_token` `vector_3d` (top head 14, norm=0.390): left↔right: 160.1°, walk↔run: 18.2°, walk↔jump: 29.6°, run↔jump: 47.4°, walk↔look: 29.3°
- `L2.u_by_token` `bivector_axis_3d` (top head 14, norm=0.344): left↔right: 161.5°, and↔after: 35.0°, twice↔thrice: 6.5°, opposite↔around: 39.9°
- `L2.v_by_token` `vector_3d` (top head 14, norm=0.331): left↔right: 152.4°, walk↔run: 44.9°, walk↔jump: 126.9°, run↔jump: 89.7°, walk↔look: 23.0°
- `L2.v_by_token` `bivector_axis_3d` (top head 27, norm=0.300): left↔right: 147.1°, and↔after: 64.6°, twice↔thrice: 19.4°, opposite↔around: 104.3°

# SCAN Probe: `dense-sandwich` (`addprim_jump`, N=2000)

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.433`, energy-weighted `0.430` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.128 | 0.357 | 0.380 | 0.135 | 0.507 | 0.588 |
| `v` | 0.103 | 0.380 | 0.395 | 0.121 | 0.499 | 0.582 |
| `product` | 0.175 | 0.317 | 0.324 | 0.184 | 0.499 | 0.669 |
| `residual` | 0.121 | 0.373 | 0.403 | 0.103 | 0.524 | 0.583 |

### Layer 0 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.093 | 0.317 | 0.284 | 0.107 | 0.377 | 0.471 |
| `directions` | 0.128 | 0.408 | 0.333 | 0.130 | 0.461 | 0.593 |
| `spatial_mods` | 0.126 | 0.398 | 0.342 | 0.135 | 0.467 | 0.609 |
| `repeat_mods` | 0.115 | 0.401 | 0.362 | 0.122 | 0.477 | 0.581 |
| `conjunctions` | 0.114 | 0.394 | 0.349 | 0.143 | 0.463 | 0.586 |
| `actions` | 0.116 | 0.297 | 0.307 | 0.112 | 0.424 | 0.473 |


### Layer 0 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.093 | 0.298 | 0.296 | 0.113 | 0.389 | 0.455 |
| `directions` | 0.110 | 0.431 | 0.337 | 0.122 | 0.447 | 0.612 |
| `spatial_mods` | 0.107 | 0.481 | 0.334 | 0.079 | 0.440 | 0.592 |
| `repeat_mods` | 0.083 | 0.413 | 0.408 | 0.096 | 0.491 | 0.557 |
| `conjunctions` | 0.117 | 0.409 | 0.383 | 0.091 | 0.500 | 0.602 |
| `actions` | 0.098 | 0.287 | 0.335 | 0.113 | 0.433 | 0.501 |


## Layer 1 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.444`, energy-weighted `0.446` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.131 | 0.359 | 0.382 | 0.128 | 0.513 | 0.593 |
| `v` | 0.083 | 0.431 | 0.394 | 0.092 | 0.477 | 0.588 |
| `product` | 0.175 | 0.347 | 0.315 | 0.164 | 0.489 | 0.670 |
| `residual` | 0.116 | 0.367 | 0.415 | 0.102 | 0.531 | 0.590 |

### Layer 1 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.101 | 0.305 | 0.266 | 0.129 | 0.366 | 0.484 |
| `directions` | 0.123 | 0.394 | 0.331 | 0.152 | 0.454 | 0.557 |
| `spatial_mods` | 0.112 | 0.366 | 0.336 | 0.186 | 0.448 | 0.590 |
| `repeat_mods` | 0.099 | 0.347 | 0.383 | 0.171 | 0.481 | 0.615 |
| `conjunctions` | 0.117 | 0.349 | 0.335 | 0.199 | 0.452 | 0.595 |
| `actions` | 0.107 | 0.292 | 0.324 | 0.110 | 0.431 | 0.484 |


### Layer 1 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.058 | 0.378 | 0.312 | 0.052 | 0.370 | 0.460 |
| `directions` | 0.075 | 0.472 | 0.384 | 0.069 | 0.459 | 0.565 |
| `spatial_mods` | 0.062 | 0.507 | 0.371 | 0.060 | 0.433 | 0.550 |
| `repeat_mods` | 0.083 | 0.422 | 0.416 | 0.079 | 0.500 | 0.570 |
| `conjunctions` | 0.072 | 0.504 | 0.365 | 0.059 | 0.437 | 0.567 |
| `actions` | 0.069 | 0.375 | 0.327 | 0.062 | 0.397 | 0.483 |


## Layer 2 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.430`, energy-weighted `0.431` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.122 | 0.374 | 0.379 | 0.125 | 0.500 | 0.593 |
| `v` | 0.135 | 0.386 | 0.367 | 0.112 | 0.503 | 0.586 |
| `product` | 0.206 | 0.329 | 0.293 | 0.173 | 0.499 | 0.674 |
| `residual` | 0.115 | 0.377 | 0.413 | 0.096 | 0.528 | 0.599 |

### Layer 2 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.100 | 0.330 | 0.256 | 0.114 | 0.356 | 0.481 |
| `directions` | 0.114 | 0.401 | 0.350 | 0.135 | 0.464 | 0.567 |
| `spatial_mods` | 0.107 | 0.407 | 0.331 | 0.154 | 0.438 | 0.567 |
| `repeat_mods` | 0.123 | 0.398 | 0.363 | 0.116 | 0.486 | 0.575 |
| `conjunctions` | 0.104 | 0.386 | 0.355 | 0.155 | 0.459 | 0.575 |
| `actions` | 0.100 | 0.316 | 0.310 | 0.108 | 0.410 | 0.487 |


### Layer 2 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.108 | 0.347 | 0.248 | 0.096 | 0.357 | 0.460 |
| `directions` | 0.179 | 0.393 | 0.311 | 0.117 | 0.490 | 0.594 |
| `spatial_mods` | 0.125 | 0.479 | 0.295 | 0.101 | 0.420 | 0.588 |
| `repeat_mods` | 0.153 | 0.377 | 0.366 | 0.104 | 0.519 | 0.602 |
| `conjunctions` | 0.141 | 0.440 | 0.317 | 0.102 | 0.459 | 0.580 |
| `actions` | 0.116 | 0.333 | 0.300 | 0.085 | 0.416 | 0.494 |


### Canonical SCAN English Word 3D Angles
- `tok_emb` `vector_3d` (top head 11, norm=0.216): left↔right: 30.2°, walk↔run: 113.4°, walk↔jump: 84.2°, run↔jump: 71.2°, walk↔look: 144.9°
- `tok_emb` `bivector_axis_3d` (top head 10, norm=0.202): left↔right: 114.4°, and↔after: 110.6°, twice↔thrice: 52.3°, opposite↔around: 37.2°
- `L0.u_by_token` `vector_3d` (top head 10, norm=1.220): left↔right: 88.1°, walk↔run: 24.6°, walk↔jump: 111.7°, run↔jump: 115.8°, walk↔look: 30.0°
- `L0.u_by_token` `bivector_axis_3d` (top head 24, norm=1.279): left↔right: 59.1°, and↔after: 5.6°, twice↔thrice: 17.8°, opposite↔around: 140.3°
- `L0.v_by_token` `vector_3d` (top head 30, norm=1.013): left↔right: 66.5°, walk↔run: 19.0°, walk↔jump: 134.4°, run↔jump: 116.4°, walk↔look: 25.1°
- `L0.v_by_token` `bivector_axis_3d` (top head 15, norm=1.011): left↔right: 50.9°, and↔after: 52.3°, twice↔thrice: 4.9°, opposite↔around: 170.8°
- `L1.u_by_token` `vector_3d` (top head 7, norm=0.733): left↔right: 106.7°, walk↔run: 44.3°, walk↔jump: 153.3°, run↔jump: 162.2°, walk↔look: 51.4°
- `L1.u_by_token` `bivector_axis_3d` (top head 14, norm=0.755): left↔right: 167.4°, and↔after: 54.6°, twice↔thrice: 9.1°, opposite↔around: 167.7°
- `L1.v_by_token` `vector_3d` (top head 0, norm=0.661): left↔right: 161.6°, walk↔run: 74.8°, walk↔jump: 118.4°, run↔jump: 163.5°, walk↔look: 25.6°
- `L1.v_by_token` `bivector_axis_3d` (top head 13, norm=0.768): left↔right: 82.1°, and↔after: 14.9°, twice↔thrice: 25.6°, opposite↔around: 97.7°
- `L2.u_by_token` `vector_3d` (top head 15, norm=0.588): left↔right: 159.8°, walk↔run: 102.9°, walk↔jump: 129.2°, run↔jump: 119.9°, walk↔look: 131.4°
- `L2.u_by_token` `bivector_axis_3d` (top head 29, norm=0.546): left↔right: 129.5°, and↔after: 60.2°, twice↔thrice: 63.2°, opposite↔around: 126.4°
- `L2.v_by_token` `vector_3d` (top head 11, norm=0.576): left↔right: 177.0°, walk↔run: 72.5°, walk↔jump: 158.2°, run↔jump: 85.7°, walk↔look: 31.0°
- `L2.v_by_token` `bivector_axis_3d` (top head 26, norm=0.447): left↔right: 115.8°, and↔after: 109.8°, twice↔thrice: 70.7°, opposite↔around: 98.8°

# SCAN Probe: `scrambled-geoglu` (`addprim_jump`, N=2000)

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.430`, energy-weighted `0.430` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.136 | 0.356 | 0.382 | 0.127 | 0.517 | 0.587 |
| `v` | 0.134 | 0.367 | 0.382 | 0.117 | 0.516 | 0.592 |
| `product` | 0.115 | 0.380 | 0.379 | 0.125 | 0.495 | 0.604 |
| `residual` | 0.115 | 0.348 | 0.419 | 0.118 | 0.534 | 0.588 |

### Layer 0 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.091 | 0.254 | 0.345 | 0.110 | 0.436 | 0.460 |
| `directions` | 0.085 | 0.335 | 0.476 | 0.105 | 0.560 | 0.608 |
| `spatial_mods` | 0.091 | 0.377 | 0.403 | 0.129 | 0.494 | 0.585 |
| `repeat_mods` | 0.105 | 0.307 | 0.454 | 0.134 | 0.559 | 0.580 |
| `conjunctions` | 0.113 | 0.347 | 0.396 | 0.143 | 0.510 | 0.586 |
| `actions` | 0.135 | 0.293 | 0.313 | 0.093 | 0.448 | 0.484 |


### Layer 0 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.111 | 0.313 | 0.282 | 0.095 | 0.393 | 0.475 |
| `directions` | 0.132 | 0.386 | 0.372 | 0.110 | 0.504 | 0.607 |
| `spatial_mods` | 0.132 | 0.372 | 0.389 | 0.107 | 0.521 | 0.566 |
| `repeat_mods` | 0.132 | 0.363 | 0.354 | 0.152 | 0.486 | 0.577 |
| `conjunctions` | 0.144 | 0.419 | 0.343 | 0.094 | 0.488 | 0.584 |
| `actions` | 0.093 | 0.306 | 0.355 | 0.079 | 0.449 | 0.491 |


## Layer 1 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.423`, energy-weighted `0.420` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.123 | 0.344 | 0.404 | 0.129 | 0.527 | 0.588 |
| `v` | 0.117 | 0.372 | 0.386 | 0.125 | 0.503 | 0.589 |
| `product` | 0.124 | 0.379 | 0.383 | 0.114 | 0.507 | 0.591 |
| `residual` | 0.113 | 0.354 | 0.402 | 0.131 | 0.515 | 0.582 |

### Layer 1 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.113 | 0.261 | 0.312 | 0.115 | 0.425 | 0.475 |
| `directions` | 0.155 | 0.353 | 0.340 | 0.152 | 0.495 | 0.577 |
| `spatial_mods` | 0.132 | 0.342 | 0.386 | 0.140 | 0.518 | 0.577 |
| `repeat_mods` | 0.126 | 0.418 | 0.344 | 0.111 | 0.471 | 0.593 |
| `conjunctions` | 0.147 | 0.352 | 0.384 | 0.117 | 0.531 | 0.590 |
| `actions` | 0.090 | 0.285 | 0.349 | 0.108 | 0.440 | 0.482 |


### Layer 1 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.095 | 0.306 | 0.286 | 0.113 | 0.381 | 0.483 |
| `directions` | 0.141 | 0.383 | 0.339 | 0.137 | 0.480 | 0.609 |
| `spatial_mods` | 0.132 | 0.395 | 0.323 | 0.150 | 0.455 | 0.591 |
| `repeat_mods` | 0.127 | 0.445 | 0.290 | 0.137 | 0.418 | 0.584 |
| `conjunctions` | 0.127 | 0.406 | 0.341 | 0.126 | 0.468 | 0.604 |
| `actions` | 0.094 | 0.307 | 0.315 | 0.118 | 0.409 | 0.503 |


## Layer 2 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.408`, energy-weighted `0.403` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.128 | 0.361 | 0.378 | 0.133 | 0.506 | 0.590 |
| `v` | 0.143 | 0.358 | 0.343 | 0.156 | 0.485 | 0.577 |
| `product` | 0.136 | 0.377 | 0.363 | 0.124 | 0.499 | 0.590 |
| `residual` | 0.123 | 0.357 | 0.373 | 0.147 | 0.496 | 0.599 |

### Layer 2 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.093 | 0.298 | 0.311 | 0.098 | 0.404 | 0.467 |
| `directions` | 0.132 | 0.344 | 0.378 | 0.145 | 0.511 | 0.583 |
| `spatial_mods` | 0.121 | 0.307 | 0.423 | 0.150 | 0.544 | 0.549 |
| `repeat_mods` | 0.124 | 0.333 | 0.387 | 0.156 | 0.511 | 0.544 |
| `conjunctions` | 0.120 | 0.342 | 0.404 | 0.134 | 0.525 | 0.569 |
| `actions` | 0.096 | 0.300 | 0.307 | 0.130 | 0.403 | 0.515 |


### Layer 2 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.113 | 0.270 | 0.316 | 0.100 | 0.429 | 0.475 |
| `directions` | 0.103 | 0.380 | 0.393 | 0.124 | 0.496 | 0.604 |
| `spatial_mods` | 0.135 | 0.364 | 0.385 | 0.116 | 0.520 | 0.604 |
| `repeat_mods` | 0.125 | 0.359 | 0.298 | 0.218 | 0.423 | 0.590 |
| `conjunctions` | 0.122 | 0.396 | 0.300 | 0.182 | 0.422 | 0.586 |
| `actions` | 0.131 | 0.279 | 0.271 | 0.152 | 0.402 | 0.487 |


### Canonical SCAN English Word 3D Angles
- `tok_emb` `vector_3d` (top head 4, norm=0.158): left↔right: 12.1°, walk↔run: 73.6°, walk↔jump: 106.3°, run↔jump: 129.5°, walk↔look: 145.3°
- `tok_emb` `bivector_axis_3d` (top head 9, norm=0.143): left↔right: 142.7°, and↔after: 121.1°, twice↔thrice: 45.2°, opposite↔around: 134.8°
- `L0.u_by_token` `vector_3d` (top head 5, norm=0.344): left↔right: 152.5°, walk↔run: 100.5°, walk↔jump: 126.7°, run↔jump: 26.2°, walk↔look: 32.8°
- `L0.u_by_token` `bivector_axis_3d` (top head 0, norm=0.412): left↔right: 171.3°, and↔after: 31.9°, twice↔thrice: 17.2°, opposite↔around: 90.1°
- `L0.v_by_token` `vector_3d` (top head 3, norm=0.386): left↔right: 116.5°, walk↔run: 2.6°, walk↔jump: 158.1°, run↔jump: 158.3°, walk↔look: 18.3°
- `L0.v_by_token` `bivector_axis_3d` (top head 16, norm=0.420): left↔right: 135.5°, and↔after: 18.7°, twice↔thrice: 34.0°, opposite↔around: 90.2°
- `L1.u_by_token` `vector_3d` (top head 6, norm=0.248): left↔right: 159.8°, walk↔run: 74.5°, walk↔jump: 121.2°, run↔jump: 76.5°, walk↔look: 39.7°
- `L1.u_by_token` `bivector_axis_3d` (top head 30, norm=0.275): left↔right: 148.6°, and↔after: 21.3°, twice↔thrice: 18.3°, opposite↔around: 149.2°
- `L1.v_by_token` `vector_3d` (top head 11, norm=0.266): left↔right: 126.7°, walk↔run: 37.8°, walk↔jump: 111.8°, run↔jump: 149.0°, walk↔look: 17.8°
- `L1.v_by_token` `bivector_axis_3d` (top head 6, norm=0.258): left↔right: 169.3°, and↔after: 66.1°, twice↔thrice: 33.0°, opposite↔around: 65.4°
- `L2.u_by_token` `vector_3d` (top head 16, norm=0.346): left↔right: 166.9°, walk↔run: 2.0°, walk↔jump: 68.4°, run↔jump: 67.1°, walk↔look: 38.4°
- `L2.u_by_token` `bivector_axis_3d` (top head 18, norm=0.318): left↔right: 140.9°, and↔after: 42.2°, twice↔thrice: 36.7°, opposite↔around: 159.9°
- `L2.v_by_token` `vector_3d` (top head 16, norm=0.308): left↔right: 162.8°, walk↔run: 32.2°, walk↔jump: 73.0°, run↔jump: 40.9°, walk↔look: 59.0°
- `L2.v_by_token` `bivector_axis_3d` (top head 18, norm=0.285): left↔right: 141.8°, and↔after: 58.7°, twice↔thrice: 14.9°, opposite↔around: 87.8°

