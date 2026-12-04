# SCAN Probe: `dense-gelu` (`simple`, N=2000)

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`DenseGELUFFN`)
- Residual grade energy: `[0.110 | 0.373 | 0.415 | 0.102]`, even `0.525`, versor res `0.585`

## Layer 1 (`DenseGELUFFN`)
- Residual grade energy: `[0.151 | 0.342 | 0.390 | 0.117]`, even `0.541`, versor res `0.581`

## Layer 2 (`DenseGELUFFN`)
- Residual grade energy: `[0.136 | 0.381 | 0.372 | 0.111]`, even `0.508`, versor res `0.600`

### Canonical SCAN English Word 3D Angles
- `tok_emb` `vector_3d` (top head 4, norm=0.172): left↔right: 25.3°, walk↔run: 91.0°, walk↔jump: 69.7°, run↔jump: 102.4°, walk↔look: 143.3°
- `tok_emb` `bivector_axis_3d` (top head 10, norm=0.170): left↔right: 129.9°, and↔after: 77.1°, twice↔thrice: 65.1°, opposite↔around: 25.1°

# SCAN Probe: `dense-swiglu` (`simple`, N=2000)

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`DenseSwiGLUFFN`)
- Residual grade energy: `[0.120 | 0.362 | 0.400 | 0.117]`, even `0.520`, versor res `0.600`

## Layer 1 (`DenseSwiGLUFFN`)
- Residual grade energy: `[0.116 | 0.382 | 0.371 | 0.131]`, even `0.486`, versor res `0.599`

## Layer 2 (`DenseSwiGLUFFN`)
- Residual grade energy: `[0.126 | 0.354 | 0.377 | 0.144]`, even `0.502`, versor res `0.618`

### Canonical SCAN English Word 3D Angles
- `tok_emb` `vector_3d` (top head 6, norm=0.148): left↔right: 71.3°, walk↔run: 76.2°, walk↔jump: 56.5°, run↔jump: 31.9°, walk↔look: 86.4°
- `tok_emb` `bivector_axis_3d` (top head 3, norm=0.142): left↔right: 91.9°, and↔after: 105.5°, twice↔thrice: 84.6°, opposite↔around: 109.6°

# SCAN Probe: `dense-geoglu` (`simple`, N=2000)

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.433`, energy-weighted `0.432` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.126 | 0.379 | 0.386 | 0.109 | 0.512 | 0.596 |
| `v` | 0.129 | 0.389 | 0.361 | 0.121 | 0.490 | 0.587 |
| `product` | 0.118 | 0.374 | 0.384 | 0.124 | 0.502 | 0.662 |
| `residual` | 0.117 | 0.400 | 0.369 | 0.113 | 0.487 | 0.586 |

### Layer 0 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.143 | 0.370 | 0.351 | 0.136 | 0.494 | 0.595 |
| `directions` | 0.116 | 0.322 | 0.409 | 0.152 | 0.525 | 0.575 |
| `spatial_mods` | 0.126 | 0.354 | 0.371 | 0.149 | 0.496 | 0.594 |
| `repeat_mods` | 0.124 | 0.365 | 0.360 | 0.150 | 0.484 | 0.584 |
| `conjunctions` | 0.141 | 0.372 | 0.369 | 0.119 | 0.510 | 0.610 |
| `actions` | 0.103 | 0.354 | 0.424 | 0.119 | 0.527 | 0.595 |


### Layer 0 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.113 | 0.375 | 0.368 | 0.144 | 0.481 | 0.589 |
| `directions` | 0.113 | 0.363 | 0.410 | 0.113 | 0.524 | 0.593 |
| `spatial_mods` | 0.124 | 0.373 | 0.375 | 0.128 | 0.499 | 0.589 |
| `repeat_mods` | 0.125 | 0.351 | 0.409 | 0.114 | 0.534 | 0.578 |
| `conjunctions` | 0.161 | 0.353 | 0.346 | 0.141 | 0.506 | 0.618 |
| `actions` | 0.110 | 0.399 | 0.359 | 0.133 | 0.469 | 0.600 |


## Layer 1 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.416`, energy-weighted `0.413` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.141 | 0.378 | 0.360 | 0.120 | 0.502 | 0.604 |
| `v` | 0.118 | 0.375 | 0.364 | 0.142 | 0.482 | 0.607 |
| `product` | 0.135 | 0.359 | 0.376 | 0.130 | 0.511 | 0.670 |
| `residual` | 0.105 | 0.396 | 0.381 | 0.118 | 0.487 | 0.585 |

### Layer 1 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.127 | 0.347 | 0.403 | 0.123 | 0.529 | 0.583 |
| `directions` | 0.113 | 0.326 | 0.422 | 0.138 | 0.536 | 0.583 |
| `spatial_mods` | 0.131 | 0.404 | 0.371 | 0.094 | 0.502 | 0.576 |
| `repeat_mods` | 0.126 | 0.401 | 0.334 | 0.140 | 0.459 | 0.596 |
| `conjunctions` | 0.131 | 0.351 | 0.402 | 0.116 | 0.532 | 0.599 |
| `actions` | 0.133 | 0.359 | 0.380 | 0.128 | 0.513 | 0.578 |


### Layer 1 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.138 | 0.352 | 0.358 | 0.151 | 0.496 | 0.588 |
| `directions` | 0.153 | 0.380 | 0.336 | 0.132 | 0.488 | 0.573 |
| `spatial_mods` | 0.142 | 0.368 | 0.390 | 0.101 | 0.531 | 0.594 |
| `repeat_mods` | 0.157 | 0.371 | 0.394 | 0.079 | 0.550 | 0.578 |
| `conjunctions` | 0.126 | 0.369 | 0.381 | 0.124 | 0.507 | 0.584 |
| `actions` | 0.127 | 0.370 | 0.355 | 0.148 | 0.482 | 0.579 |


## Layer 2 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.430`, energy-weighted `0.428` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.126 | 0.364 | 0.388 | 0.122 | 0.514 | 0.607 |
| `v` | 0.126 | 0.354 | 0.403 | 0.117 | 0.529 | 0.603 |
| `product` | 0.135 | 0.377 | 0.373 | 0.116 | 0.507 | 0.676 |
| `residual` | 0.104 | 0.391 | 0.374 | 0.131 | 0.478 | 0.594 |

### Layer 2 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.129 | 0.370 | 0.391 | 0.111 | 0.519 | 0.597 |
| `directions` | 0.143 | 0.363 | 0.372 | 0.122 | 0.515 | 0.622 |
| `spatial_mods` | 0.130 | 0.359 | 0.387 | 0.124 | 0.517 | 0.587 |
| `repeat_mods` | 0.159 | 0.361 | 0.330 | 0.150 | 0.489 | 0.621 |
| `conjunctions` | 0.129 | 0.347 | 0.384 | 0.139 | 0.513 | 0.580 |
| `actions` | 0.147 | 0.375 | 0.362 | 0.116 | 0.510 | 0.584 |


### Layer 2 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.120 | 0.358 | 0.382 | 0.139 | 0.503 | 0.616 |
| `directions` | 0.107 | 0.393 | 0.407 | 0.093 | 0.514 | 0.597 |
| `spatial_mods` | 0.101 | 0.413 | 0.364 | 0.122 | 0.465 | 0.598 |
| `repeat_mods` | 0.103 | 0.378 | 0.416 | 0.102 | 0.520 | 0.583 |
| `conjunctions` | 0.094 | 0.405 | 0.400 | 0.102 | 0.493 | 0.588 |
| `actions` | 0.122 | 0.348 | 0.382 | 0.148 | 0.505 | 0.616 |


### Canonical SCAN English Word 3D Angles
- `tok_emb` `vector_3d` (top head 6, norm=0.155): left↔right: 61.0°, walk↔run: 59.3°, walk↔jump: 53.0°, run↔jump: 16.8°, walk↔look: 72.0°
- `tok_emb` `bivector_axis_3d` (top head 3, norm=0.141): left↔right: 80.7°, and↔after: 123.0°, twice↔thrice: 73.0°, opposite↔around: 110.1°
- `L0.u_by_token` `vector_3d` (top head 3, norm=0.356): left↔right: 97.5°, walk↔run: 21.9°, walk↔jump: 38.3°, run↔jump: 17.0°, walk↔look: 14.1°
- `L0.u_by_token` `bivector_axis_3d` (top head 7, norm=0.384): left↔right: 27.8°, and↔after: 25.0°, twice↔thrice: 21.1°, opposite↔around: 135.7°
- `L0.v_by_token` `vector_3d` (top head 31, norm=0.395): left↔right: 62.3°, walk↔run: 27.1°, walk↔jump: 33.4°, run↔jump: 23.9°, walk↔look: 5.3°
- `L0.v_by_token` `bivector_axis_3d` (top head 1, norm=0.356): left↔right: 39.8°, and↔after: 53.8°, twice↔thrice: 24.9°, opposite↔around: 160.5°
- `L1.u_by_token` `vector_3d` (top head 31, norm=0.259): left↔right: 122.9°, walk↔run: 62.0°, walk↔jump: 18.0°, run↔jump: 69.8°, walk↔look: 123.2°
- `L1.u_by_token` `bivector_axis_3d` (top head 21, norm=0.278): left↔right: 168.6°, and↔after: 103.2°, twice↔thrice: 5.6°, opposite↔around: 85.4°
- `L1.v_by_token` `vector_3d` (top head 3, norm=0.258): left↔right: 96.4°, walk↔run: 114.5°, walk↔jump: 26.6°, run↔jump: 89.6°, walk↔look: 97.6°
- `L1.v_by_token` `bivector_axis_3d` (top head 26, norm=0.286): left↔right: 133.9°, and↔after: 17.9°, twice↔thrice: 25.0°, opposite↔around: 164.3°
- `L2.u_by_token` `vector_3d` (top head 20, norm=0.329): left↔right: 36.6°, walk↔run: 13.3°, walk↔jump: 25.1°, run↔jump: 35.3°, walk↔look: 43.6°
- `L2.u_by_token` `bivector_axis_3d` (top head 24, norm=0.287): left↔right: 140.6°, and↔after: 109.1°, twice↔thrice: 57.7°, opposite↔around: 130.9°
- `L2.v_by_token` `vector_3d` (top head 9, norm=0.300): left↔right: 131.4°, walk↔run: 46.9°, walk↔jump: 98.9°, run↔jump: 137.3°, walk↔look: 43.1°
- `L2.v_by_token` `bivector_axis_3d` (top head 4, norm=0.398): left↔right: 166.9°, and↔after: 141.0°, twice↔thrice: 14.3°, opposite↔around: 129.6°

# SCAN Probe: `dense-sandwich` (`simple`, N=2000)

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.432`, energy-weighted `0.430` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.126 | 0.365 | 0.385 | 0.124 | 0.511 | 0.583 |
| `v` | 0.114 | 0.379 | 0.388 | 0.120 | 0.501 | 0.582 |
| `product` | 0.173 | 0.318 | 0.326 | 0.183 | 0.499 | 0.667 |
| `residual` | 0.118 | 0.356 | 0.394 | 0.132 | 0.512 | 0.591 |

### Layer 0 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.120 | 0.362 | 0.355 | 0.164 | 0.475 | 0.591 |
| `directions` | 0.105 | 0.379 | 0.394 | 0.123 | 0.499 | 0.573 |
| `spatial_mods` | 0.135 | 0.379 | 0.332 | 0.154 | 0.466 | 0.552 |
| `repeat_mods` | 0.109 | 0.341 | 0.412 | 0.138 | 0.521 | 0.578 |
| `conjunctions` | 0.098 | 0.356 | 0.395 | 0.151 | 0.493 | 0.576 |
| `actions` | 0.138 | 0.337 | 0.374 | 0.151 | 0.512 | 0.583 |


### Layer 0 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.124 | 0.347 | 0.354 | 0.175 | 0.477 | 0.584 |
| `directions` | 0.129 | 0.377 | 0.347 | 0.147 | 0.476 | 0.601 |
| `spatial_mods` | 0.100 | 0.424 | 0.343 | 0.133 | 0.443 | 0.610 |
| `repeat_mods` | 0.100 | 0.380 | 0.424 | 0.096 | 0.524 | 0.569 |
| `conjunctions` | 0.099 | 0.387 | 0.442 | 0.072 | 0.541 | 0.620 |
| `actions` | 0.130 | 0.297 | 0.437 | 0.136 | 0.567 | 0.583 |


## Layer 1 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.445`, energy-weighted `0.447` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.121 | 0.351 | 0.389 | 0.140 | 0.509 | 0.587 |
| `v` | 0.090 | 0.395 | 0.425 | 0.091 | 0.514 | 0.584 |
| `product` | 0.160 | 0.323 | 0.347 | 0.170 | 0.507 | 0.666 |
| `residual` | 0.116 | 0.358 | 0.395 | 0.131 | 0.511 | 0.591 |

### Layer 1 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.118 | 0.363 | 0.394 | 0.126 | 0.511 | 0.593 |
| `directions` | 0.097 | 0.363 | 0.403 | 0.137 | 0.500 | 0.612 |
| `spatial_mods` | 0.080 | 0.361 | 0.414 | 0.145 | 0.494 | 0.582 |
| `repeat_mods` | 0.124 | 0.367 | 0.386 | 0.122 | 0.510 | 0.558 |
| `conjunctions` | 0.127 | 0.351 | 0.405 | 0.117 | 0.532 | 0.592 |
| `actions` | 0.115 | 0.331 | 0.394 | 0.160 | 0.509 | 0.594 |


### Layer 1 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.068 | 0.372 | 0.487 | 0.073 | 0.555 | 0.573 |
| `directions` | 0.077 | 0.364 | 0.463 | 0.096 | 0.540 | 0.595 |
| `spatial_mods` | 0.060 | 0.357 | 0.489 | 0.094 | 0.549 | 0.588 |
| `repeat_mods` | 0.062 | 0.376 | 0.468 | 0.093 | 0.530 | 0.580 |
| `conjunctions` | 0.067 | 0.378 | 0.477 | 0.078 | 0.544 | 0.574 |
| `actions` | 0.069 | 0.377 | 0.460 | 0.094 | 0.529 | 0.578 |


## Layer 2 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.440`, energy-weighted `0.438` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.140 | 0.383 | 0.361 | 0.116 | 0.500 | 0.590 |
| `v` | 0.106 | 0.402 | 0.394 | 0.099 | 0.499 | 0.583 |
| `product` | 0.181 | 0.327 | 0.319 | 0.174 | 0.499 | 0.670 |
| `residual` | 0.118 | 0.364 | 0.393 | 0.125 | 0.511 | 0.591 |

### Layer 2 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.099 | 0.394 | 0.369 | 0.138 | 0.468 | 0.591 |
| `directions` | 0.116 | 0.376 | 0.360 | 0.148 | 0.476 | 0.567 |
| `spatial_mods` | 0.112 | 0.369 | 0.376 | 0.144 | 0.488 | 0.556 |
| `repeat_mods` | 0.171 | 0.329 | 0.340 | 0.160 | 0.510 | 0.592 |
| `conjunctions` | 0.126 | 0.324 | 0.385 | 0.165 | 0.511 | 0.594 |
| `actions` | 0.129 | 0.359 | 0.370 | 0.142 | 0.499 | 0.593 |


### Layer 2 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.105 | 0.399 | 0.415 | 0.080 | 0.521 | 0.576 |
| `directions` | 0.124 | 0.387 | 0.402 | 0.087 | 0.526 | 0.605 |
| `spatial_mods` | 0.093 | 0.418 | 0.426 | 0.063 | 0.519 | 0.607 |
| `repeat_mods` | 0.076 | 0.419 | 0.422 | 0.082 | 0.499 | 0.598 |
| `conjunctions` | 0.082 | 0.435 | 0.420 | 0.064 | 0.501 | 0.582 |
| `actions` | 0.081 | 0.397 | 0.424 | 0.098 | 0.505 | 0.579 |


### Canonical SCAN English Word 3D Angles
- `tok_emb` `vector_3d` (top head 6, norm=0.220): left↔right: 71.5°, walk↔run: 91.6°, walk↔jump: 73.7°, run↔jump: 18.2°, walk↔look: 60.4°
- `tok_emb` `bivector_axis_3d` (top head 4, norm=0.204): left↔right: 63.0°, and↔after: 15.1°, twice↔thrice: 66.1°, opposite↔around: 21.6°
- `L0.u_by_token` `vector_3d` (top head 2, norm=1.193): left↔right: 123.3°, walk↔run: 38.9°, walk↔jump: 39.9°, run↔jump: 31.6°, walk↔look: 31.5°
- `L0.u_by_token` `bivector_axis_3d` (top head 25, norm=1.153): left↔right: 120.3°, and↔after: 26.3°, twice↔thrice: 41.6°, opposite↔around: 149.3°
- `L0.v_by_token` `vector_3d` (top head 11, norm=1.105): left↔right: 117.1°, walk↔run: 122.1°, walk↔jump: 99.6°, run↔jump: 39.9°, walk↔look: 85.1°
- `L0.v_by_token` `bivector_axis_3d` (top head 30, norm=1.063): left↔right: 122.2°, and↔after: 39.9°, twice↔thrice: 70.5°, opposite↔around: 73.9°
- `L1.u_by_token` `vector_3d` (top head 25, norm=0.936): left↔right: 122.4°, walk↔run: 146.0°, walk↔jump: 50.4°, run↔jump: 148.9°, walk↔look: 29.1°
- `L1.u_by_token` `bivector_axis_3d` (top head 10, norm=0.763): left↔right: 133.3°, and↔after: 89.1°, twice↔thrice: 28.7°, opposite↔around: 151.4°
- `L1.v_by_token` `vector_3d` (top head 10, norm=0.653): left↔right: 101.6°, walk↔run: 122.6°, walk↔jump: 67.8°, run↔jump: 125.3°, walk↔look: 81.9°
- `L1.v_by_token` `bivector_axis_3d` (top head 10, norm=0.871): left↔right: 23.8°, and↔after: 142.9°, twice↔thrice: 43.5°, opposite↔around: 137.0°
- `L2.u_by_token` `vector_3d` (top head 0, norm=0.680): left↔right: 73.6°, walk↔run: 48.8°, walk↔jump: 34.6°, run↔jump: 38.0°, walk↔look: 82.3°
- `L2.u_by_token` `bivector_axis_3d` (top head 3, norm=0.670): left↔right: 102.8°, and↔after: 23.8°, twice↔thrice: 24.6°, opposite↔around: 127.1°
- `L2.v_by_token` `vector_3d` (top head 18, norm=0.695): left↔right: 130.1°, walk↔run: 116.1°, walk↔jump: 70.9°, run↔jump: 78.8°, walk↔look: 50.7°
- `L2.v_by_token` `bivector_axis_3d` (top head 25, norm=0.678): left↔right: 10.7°, and↔after: 99.5°, twice↔thrice: 44.7°, opposite↔around: 100.5°

# SCAN Probe: `scrambled-geoglu` (`simple`, N=2000)

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.428`, energy-weighted `0.424` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.147 | 0.362 | 0.375 | 0.115 | 0.523 | 0.585 |
| `v` | 0.130 | 0.374 | 0.371 | 0.125 | 0.501 | 0.585 |
| `product` | 0.121 | 0.373 | 0.384 | 0.122 | 0.506 | 0.604 |
| `residual` | 0.121 | 0.348 | 0.407 | 0.123 | 0.528 | 0.592 |

### Layer 0 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.175 | 0.325 | 0.368 | 0.132 | 0.543 | 0.588 |
| `directions` | 0.127 | 0.337 | 0.405 | 0.131 | 0.532 | 0.587 |
| `spatial_mods` | 0.150 | 0.374 | 0.366 | 0.110 | 0.516 | 0.600 |
| `repeat_mods` | 0.100 | 0.282 | 0.498 | 0.120 | 0.599 | 0.573 |
| `conjunctions` | 0.130 | 0.335 | 0.411 | 0.124 | 0.541 | 0.572 |
| `actions` | 0.132 | 0.410 | 0.347 | 0.110 | 0.479 | 0.587 |


### Layer 0 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.147 | 0.365 | 0.341 | 0.146 | 0.488 | 0.608 |
| `directions` | 0.157 | 0.312 | 0.385 | 0.146 | 0.541 | 0.557 |
| `spatial_mods` | 0.123 | 0.344 | 0.394 | 0.139 | 0.517 | 0.580 |
| `repeat_mods` | 0.113 | 0.352 | 0.388 | 0.147 | 0.501 | 0.585 |
| `conjunctions` | 0.113 | 0.369 | 0.374 | 0.144 | 0.486 | 0.560 |
| `actions` | 0.125 | 0.332 | 0.417 | 0.126 | 0.542 | 0.566 |


## Layer 1 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.441`, energy-weighted `0.446` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.111 | 0.396 | 0.376 | 0.117 | 0.487 | 0.582 |
| `v` | 0.104 | 0.400 | 0.360 | 0.137 | 0.464 | 0.589 |
| `product` | 0.121 | 0.397 | 0.368 | 0.113 | 0.490 | 0.585 |
| `residual` | 0.108 | 0.356 | 0.394 | 0.142 | 0.502 | 0.575 |

### Layer 1 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.098 | 0.357 | 0.413 | 0.132 | 0.511 | 0.575 |
| `directions` | 0.120 | 0.379 | 0.379 | 0.123 | 0.498 | 0.597 |
| `spatial_mods` | 0.128 | 0.392 | 0.399 | 0.081 | 0.526 | 0.578 |
| `repeat_mods` | 0.105 | 0.388 | 0.401 | 0.107 | 0.506 | 0.572 |
| `conjunctions` | 0.122 | 0.408 | 0.349 | 0.120 | 0.471 | 0.584 |
| `actions` | 0.118 | 0.401 | 0.359 | 0.121 | 0.477 | 0.586 |


### Layer 1 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.143 | 0.403 | 0.337 | 0.117 | 0.480 | 0.592 |
| `directions` | 0.130 | 0.376 | 0.373 | 0.121 | 0.503 | 0.613 |
| `spatial_mods` | 0.147 | 0.393 | 0.350 | 0.110 | 0.497 | 0.576 |
| `repeat_mods` | 0.121 | 0.366 | 0.385 | 0.128 | 0.506 | 0.582 |
| `conjunctions` | 0.085 | 0.408 | 0.370 | 0.137 | 0.455 | 0.587 |
| `actions` | 0.126 | 0.378 | 0.371 | 0.125 | 0.497 | 0.573 |


## Layer 2 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.419`, energy-weighted `0.412` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.143 | 0.368 | 0.362 | 0.127 | 0.505 | 0.600 |
| `v` | 0.123 | 0.373 | 0.372 | 0.132 | 0.495 | 0.582 |
| `product` | 0.123 | 0.371 | 0.388 | 0.118 | 0.511 | 0.601 |
| `residual` | 0.120 | 0.345 | 0.398 | 0.137 | 0.518 | 0.599 |

### Layer 2 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.162 | 0.328 | 0.380 | 0.130 | 0.542 | 0.590 |
| `directions` | 0.121 | 0.395 | 0.337 | 0.147 | 0.458 | 0.593 |
| `spatial_mods` | 0.094 | 0.416 | 0.349 | 0.140 | 0.444 | 0.585 |
| `repeat_mods` | 0.110 | 0.432 | 0.344 | 0.115 | 0.453 | 0.600 |
| `conjunctions` | 0.108 | 0.408 | 0.355 | 0.129 | 0.463 | 0.600 |
| `actions` | 0.143 | 0.368 | 0.364 | 0.125 | 0.507 | 0.608 |


### Layer 2 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `verbs` | 0.125 | 0.377 | 0.389 | 0.109 | 0.514 | 0.588 |
| `directions` | 0.119 | 0.369 | 0.377 | 0.134 | 0.497 | 0.565 |
| `spatial_mods` | 0.117 | 0.373 | 0.377 | 0.133 | 0.493 | 0.580 |
| `repeat_mods` | 0.096 | 0.370 | 0.416 | 0.118 | 0.512 | 0.587 |
| `conjunctions` | 0.117 | 0.393 | 0.379 | 0.111 | 0.496 | 0.589 |
| `actions` | 0.125 | 0.387 | 0.385 | 0.103 | 0.509 | 0.596 |


### Canonical SCAN English Word 3D Angles
- `tok_emb` `vector_3d` (top head 11, norm=0.148): left↔right: 34.7°, walk↔run: 102.8°, walk↔jump: 50.5°, run↔jump: 79.9°, walk↔look: 86.8°
- `tok_emb` `bivector_axis_3d` (top head 3, norm=0.137): left↔right: 88.0°, and↔after: 128.7°, twice↔thrice: 89.1°, opposite↔around: 128.9°
- `L0.u_by_token` `vector_3d` (top head 24, norm=0.449): left↔right: 19.4°, walk↔run: 60.6°, walk↔jump: 71.3°, run↔jump: 110.7°, walk↔look: 48.7°
- `L0.u_by_token` `bivector_axis_3d` (top head 16, norm=0.414): left↔right: 166.2°, and↔after: 33.8°, twice↔thrice: 6.8°, opposite↔around: 165.8°
- `L0.v_by_token` `vector_3d` (top head 27, norm=0.388): left↔right: 124.6°, walk↔run: 38.9°, walk↔jump: 15.7°, run↔jump: 31.6°, walk↔look: 38.9°
- `L0.v_by_token` `bivector_axis_3d` (top head 9, norm=0.416): left↔right: 134.3°, and↔after: 115.2°, twice↔thrice: 34.6°, opposite↔around: 87.5°
- `L1.u_by_token` `vector_3d` (top head 31, norm=0.297): left↔right: 125.4°, walk↔run: 115.4°, walk↔jump: 106.2°, run↔jump: 66.4°, walk↔look: 110.5°
- `L1.u_by_token` `bivector_axis_3d` (top head 13, norm=0.288): left↔right: 92.0°, and↔after: 82.8°, twice↔thrice: 3.4°, opposite↔around: 159.7°
- `L1.v_by_token` `vector_3d` (top head 26, norm=0.281): left↔right: 80.5°, walk↔run: 40.6°, walk↔jump: 47.1°, run↔jump: 43.6°, walk↔look: 28.9°
- `L1.v_by_token` `bivector_axis_3d` (top head 26, norm=0.303): left↔right: 139.5°, and↔after: 151.7°, twice↔thrice: 10.0°, opposite↔around: 146.8°
- `L2.u_by_token` `vector_3d` (top head 18, norm=0.356): left↔right: 139.9°, walk↔run: 131.2°, walk↔jump: 28.8°, run↔jump: 111.2°, walk↔look: 2.7°
- `L2.u_by_token` `bivector_axis_3d` (top head 18, norm=0.388): left↔right: 79.9°, and↔after: 75.4°, twice↔thrice: 20.9°, opposite↔around: 56.6°
- `L2.v_by_token` `vector_3d` (top head 18, norm=0.403): left↔right: 152.8°, walk↔run: 55.9°, walk↔jump: 24.1°, run↔jump: 41.5°, walk↔look: 92.6°
- `L2.v_by_token` `bivector_axis_3d` (top head 28, norm=0.368): left↔right: 94.3°, and↔after: 72.2°, twice↔thrice: 10.0°, opposite↔around: 39.1°

