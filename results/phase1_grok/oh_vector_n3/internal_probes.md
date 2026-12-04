# Internal Multivector Probes: `oh_vector` (`Cl(3, 0)`, `N=6000`)

| Arm | n | Params (FFN) | FFN Width | Val Final | Test All | Test Final | OOD Final | Train Final | Steps->99% | Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense-gelu` | 3 | 150,726 (99,264) | 256 | 0.965 | 0.991 | 0.963 | 0.180 | 0.988 | — | 13.8 |
| `dense-swiglu` | 3 | 150,594 (99,132) | 170 | 1.000 | 1.000 | 0.999 | 0.154 | 1.000 | 3000 | 14.1 |
| `dense-geoglu` | 3 | 149,430 (97,968) | 168 | 0.963 | 0.986 | 0.944 | 0.182 | 1.000 | — | 18.7 |
| `scrambled-geoglu` | 3 | 149,430 (97,968) | 168 | 1.000 | 1.000 | 1.000 | 0.197 | 1.000 | 3100 | 18.3 |
| `clifford-bladegelu` | 3 | 150,798 (99,336) | 1944 | 1.000 | 1.000 | 1.000 | 0.190 | 1.000 | 3650 | 16.2 |
| `clifford-geoglu` | 3 | 150,678 (99,408) | 1272 | 0.969 | 0.987 | 0.949 | 0.157 | 1.000 | — | 85.9 |

# Internal Probe: `dense-gelu`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`DenseGELUFFN`)
- Residual grade energy: `[0.130 | 0.376 | 0.360 | 0.134]`, even `0.491`, versor res `0.566`

## Layer 1 (`DenseGELUFFN`)
- Residual grade energy: `[0.116 | 0.405 | 0.357 | 0.122]`, even `0.473`, versor res `0.576`

## Layer 2 (`DenseGELUFFN`)
- Residual grade energy: `[0.222 | 0.337 | 0.347 | 0.093]`, even `0.570`, versor res `0.494`

# Internal Probe: `dense-swiglu`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`DenseSwiGLUFFN`)
- Residual grade energy: `[0.106 | 0.371 | 0.409 | 0.114]`, even `0.514`, versor res `0.574`

## Layer 1 (`DenseSwiGLUFFN`)
- Residual grade energy: `[0.096 | 0.397 | 0.391 | 0.116]`, even `0.487`, versor res `0.575`

## Layer 2 (`DenseSwiGLUFFN`)
- Residual grade energy: `[0.119 | 0.411 | 0.217 | 0.253]`, even `0.336`, versor res `0.483`

# Internal Probe: `dense-geoglu`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.432`, energy-weighted `0.432` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.124 | 0.384 | 0.360 | 0.132 | 0.484 | 0.630 |
| `v` | 0.109 | 0.390 | 0.380 | 0.121 | 0.489 | 0.622 |
| `product` | 0.116 | 0.374 | 0.390 | 0.120 | 0.506 | 0.685 |
| `residual` | 0.111 | 0.325 | 0.427 | 0.138 | 0.538 | 0.583 |

### Layer 0 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `states` | 0.149 | 0.407 | 0.329 | 0.115 | 0.478 | 0.662 |
| `rotations` | 0.128 | 0.425 | 0.344 | 0.103 | 0.472 | 0.646 |
| `reflections` | 0.138 | 0.389 | 0.335 | 0.138 | 0.473 | 0.651 |

- Layer 0 `u_by_token` `bivector_rot_inverse` (head 8, norm=0.152): rot_x+ vs rot_x-: 107.6°, rot_y+ vs rot_y-: 129.0°, rot_z+ vs rot_z-: 20.6°
- Layer 0 `u_by_token` `bivector_rot_orthogonal` (head 8, norm=0.152): rot_x+ vs rot_y+: 45.3°, rot_y+ vs rot_z+: 45.6°, rot_x+ vs rot_z+: 46.2°
- Layer 0 `u_by_token` `vector_flip_orthogonal` (head 1, norm=0.138): flip_x vs flip_y: 39.2°, flip_y vs flip_z: 47.7°, flip_x vs flip_z: 55.7°
- Layer 0 `u_by_token` `vector_axis_inverse` (head 4, norm=0.187): +x vs -x: 6.9°, +y vs -y: 9.3°, +z vs -z: 8.7°
- Layer 0 `u_by_token` `vector_axis_orthogonal` (head 4, norm=0.200): +x vs +y: 38.3°, +y vs +z: 50.2°, +x vs +z: 18.9°

### Layer 0 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `states` | 0.097 | 0.405 | 0.395 | 0.103 | 0.492 | 0.633 |
| `rotations` | 0.090 | 0.405 | 0.377 | 0.129 | 0.467 | 0.627 |
| `reflections` | 0.119 | 0.377 | 0.385 | 0.119 | 0.504 | 0.639 |

- Layer 0 `v_by_token` `bivector_rot_inverse` (head 18, norm=0.139): rot_x+ vs rot_x-: 21.7°, rot_y+ vs rot_y-: 1.5°, rot_z+ vs rot_z-: 5.1°
- Layer 0 `v_by_token` `bivector_rot_orthogonal` (head 18, norm=0.139): rot_x+ vs rot_y+: 127.4°, rot_y+ vs rot_z+: 68.6°, rot_x+ vs rot_z+: 159.8°
- Layer 0 `v_by_token` `vector_flip_orthogonal` (head 5, norm=0.154): flip_x vs flip_y: 96.3°, flip_y vs flip_z: 83.4°, flip_x vs flip_z: 89.5°
- Layer 0 `v_by_token` `vector_axis_inverse` (head 10, norm=0.138): +x vs -x: 28.4°, +y vs -y: 10.7°, +z vs -z: 13.4°
- Layer 0 `v_by_token` `vector_axis_orthogonal` (head 16, norm=0.139): +x vs +y: 43.9°, +y vs +z: 31.6°, +x vs +z: 16.5°

## Layer 1 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.429`, energy-weighted `0.428` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.130 | 0.386 | 0.363 | 0.121 | 0.493 | 0.621 |
| `v` | 0.115 | 0.362 | 0.396 | 0.127 | 0.511 | 0.623 |
| `product` | 0.123 | 0.380 | 0.370 | 0.127 | 0.493 | 0.681 |
| `residual` | 0.129 | 0.330 | 0.419 | 0.122 | 0.548 | 0.580 |

### Layer 1 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `states` | 0.150 | 0.415 | 0.354 | 0.081 | 0.504 | 0.646 |
| `rotations` | 0.138 | 0.390 | 0.356 | 0.116 | 0.494 | 0.613 |
| `reflections` | 0.137 | 0.404 | 0.328 | 0.131 | 0.465 | 0.624 |

- Layer 1 `u_by_token` `bivector_rot_inverse` (head 0, norm=0.149): rot_x+ vs rot_x-: 10.2°, rot_y+ vs rot_y-: 15.2°, rot_z+ vs rot_z-: 31.6°
- Layer 1 `u_by_token` `bivector_rot_orthogonal` (head 20, norm=0.151): rot_x+ vs rot_y+: 29.3°, rot_y+ vs rot_z+: 41.3°, rot_x+ vs rot_z+: 45.3°
- Layer 1 `u_by_token` `vector_flip_orthogonal` (head 12, norm=0.215): flip_x vs flip_y: 7.5°, flip_y vs flip_z: 10.5°, flip_x vs flip_z: 3.4°
- Layer 1 `u_by_token` `vector_axis_inverse` (head 2, norm=0.249): +x vs -x: 6.1°, +y vs -y: 10.8°, +z vs -z: 41.7°
- Layer 1 `u_by_token` `vector_axis_orthogonal` (head 2, norm=0.251): +x vs +y: 7.5°, +y vs +z: 39.3°, +x vs +z: 46.7°

### Layer 1 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `states` | 0.128 | 0.326 | 0.435 | 0.111 | 0.563 | 0.632 |
| `rotations` | 0.116 | 0.378 | 0.372 | 0.135 | 0.487 | 0.622 |
| `reflections` | 0.093 | 0.386 | 0.411 | 0.111 | 0.504 | 0.629 |

- Layer 1 `v_by_token` `bivector_rot_inverse` (head 19, norm=0.145): rot_x+ vs rot_x-: 120.8°, rot_y+ vs rot_y-: 142.6°, rot_z+ vs rot_z-: 138.0°
- Layer 1 `v_by_token` `bivector_rot_orthogonal` (head 12, norm=0.150): rot_x+ vs rot_y+: 37.3°, rot_y+ vs rot_z+: 65.6°, rot_x+ vs rot_z+: 33.7°
- Layer 1 `v_by_token` `vector_flip_orthogonal` (head 1, norm=0.165): flip_x vs flip_y: 10.3°, flip_y vs flip_z: 11.4°, flip_x vs flip_z: 19.5°
- Layer 1 `v_by_token` `vector_axis_inverse` (head 2, norm=0.170): +x vs -x: 10.3°, +y vs -y: 5.8°, +z vs -z: 17.4°
- Layer 1 `v_by_token` `vector_axis_orthogonal` (head 15, norm=0.196): +x vs +y: 56.7°, +y vs +z: 44.6°, +x vs +z: 12.0°

## Layer 2 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.417`, energy-weighted `0.421` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.117 | 0.359 | 0.384 | 0.140 | 0.501 | 0.643 |
| `v` | 0.142 | 0.385 | 0.351 | 0.121 | 0.493 | 0.633 |
| `product` | 0.130 | 0.353 | 0.377 | 0.139 | 0.508 | 0.687 |
| `residual` | 0.051 | 0.316 | 0.525 | 0.108 | 0.576 | 0.473 |

### Layer 2 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `states` | 0.106 | 0.383 | 0.384 | 0.126 | 0.490 | 0.652 |
| `rotations` | 0.106 | 0.358 | 0.390 | 0.145 | 0.497 | 0.655 |
| `reflections` | 0.105 | 0.365 | 0.374 | 0.156 | 0.479 | 0.647 |

- Layer 2 `u_by_token` `bivector_rot_inverse` (head 15, norm=0.309): rot_x+ vs rot_x-: 10.5°, rot_y+ vs rot_y-: 11.7°, rot_z+ vs rot_z-: 5.1°
- Layer 2 `u_by_token` `bivector_rot_orthogonal` (head 15, norm=0.312): rot_x+ vs rot_y+: 4.4°, rot_y+ vs rot_z+: 7.5°, rot_x+ vs rot_z+: 4.7°
- Layer 2 `u_by_token` `vector_flip_orthogonal` (head 3, norm=0.285): flip_x vs flip_y: 12.0°, flip_y vs flip_z: 5.6°, flip_x vs flip_z: 16.1°
- Layer 2 `u_by_token` `vector_axis_inverse` (head 12, norm=0.277): +x vs -x: 57.4°, +y vs -y: 4.9°, +z vs -z: 5.4°
- Layer 2 `u_by_token` `vector_axis_orthogonal` (head 12, norm=0.242): +x vs +y: 51.4°, +y vs +z: 26.3°, +x vs +z: 25.5°

### Layer 2 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `states` | 0.140 | 0.464 | 0.306 | 0.090 | 0.446 | 0.623 |
| `rotations` | 0.142 | 0.399 | 0.363 | 0.097 | 0.505 | 0.623 |
| `reflections` | 0.156 | 0.427 | 0.328 | 0.089 | 0.484 | 0.622 |

- Layer 2 `v_by_token` `bivector_rot_inverse` (head 14, norm=0.289): rot_x+ vs rot_x-: 3.9°, rot_y+ vs rot_y-: 18.2°, rot_z+ vs rot_z-: 6.7°
- Layer 2 `v_by_token` `bivector_rot_orthogonal` (head 14, norm=0.272): rot_x+ vs rot_y+: 5.8°, rot_y+ vs rot_z+: 10.2°, rot_x+ vs rot_z+: 10.6°
- Layer 2 `v_by_token` `vector_flip_orthogonal` (head 12, norm=0.330): flip_x vs flip_y: 19.3°, flip_y vs flip_z: 7.7°, flip_x vs flip_z: 22.3°
- Layer 2 `v_by_token` `vector_axis_inverse` (head 12, norm=0.279): +x vs -x: 8.1°, +y vs -y: 24.8°, +z vs -z: 8.4°
- Layer 2 `v_by_token` `vector_axis_orthogonal` (head 12, norm=0.276): +x vs +y: 17.9°, +y vs +z: 18.3°, +x vs +z: 32.8°

# Internal Probe: `scrambled-geoglu`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.428`, energy-weighted `0.427` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.134 | 0.358 | 0.388 | 0.120 | 0.522 | 0.595 |
| `v` | 0.136 | 0.375 | 0.375 | 0.115 | 0.510 | 0.592 |
| `product` | 0.116 | 0.381 | 0.380 | 0.123 | 0.496 | 0.591 |
| `residual` | 0.113 | 0.390 | 0.402 | 0.095 | 0.515 | 0.578 |

### Layer 0 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `states` | 0.122 | 0.334 | 0.387 | 0.157 | 0.508 | 0.606 |
| `rotations` | 0.140 | 0.327 | 0.406 | 0.127 | 0.546 | 0.597 |
| `reflections` | 0.117 | 0.364 | 0.408 | 0.111 | 0.525 | 0.618 |

- Layer 0 `u_by_token` `bivector_rot_inverse` (head 13, norm=0.192): rot_x+ vs rot_x-: 9.7°, rot_y+ vs rot_y-: 6.7°, rot_z+ vs rot_z-: 18.7°
- Layer 0 `u_by_token` `bivector_rot_orthogonal` (head 13, norm=0.193): rot_x+ vs rot_y+: 139.5°, rot_y+ vs rot_z+: 8.1°, rot_x+ vs rot_z+: 137.1°
- Layer 0 `u_by_token` `vector_flip_orthogonal` (head 10, norm=0.177): flip_x vs flip_y: 150.5°, flip_y vs flip_z: 15.1°, flip_x vs flip_z: 138.4°
- Layer 0 `u_by_token` `vector_axis_inverse` (head 11, norm=0.200): +x vs -x: 8.3°, +y vs -y: 11.7°, +z vs -z: 4.9°
- Layer 0 `u_by_token` `vector_axis_orthogonal` (head 11, norm=0.191): +x vs +y: 17.6°, +y vs +z: 15.4°, +x vs +z: 3.9°

### Layer 0 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `states` | 0.145 | 0.421 | 0.336 | 0.098 | 0.481 | 0.600 |
| `rotations` | 0.149 | 0.336 | 0.386 | 0.130 | 0.534 | 0.600 |
| `reflections` | 0.107 | 0.450 | 0.319 | 0.124 | 0.426 | 0.581 |

- Layer 0 `v_by_token` `bivector_rot_inverse` (head 8, norm=0.157): rot_x+ vs rot_x-: 19.3°, rot_y+ vs rot_y-: 21.9°, rot_z+ vs rot_z-: 13.4°
- Layer 0 `v_by_token` `bivector_rot_orthogonal` (head 6, norm=0.167): rot_x+ vs rot_y+: 38.5°, rot_y+ vs rot_z+: 73.3°, rot_x+ vs rot_z+: 70.4°
- Layer 0 `v_by_token` `vector_flip_orthogonal` (head 11, norm=0.234): flip_x vs flip_y: 115.2°, flip_y vs flip_z: 121.0°, flip_x vs flip_z: 121.0°
- Layer 0 `v_by_token` `vector_axis_inverse` (head 13, norm=0.276): +x vs -x: 11.9°, +y vs -y: 6.8°, +z vs -z: 3.4°
- Layer 0 `v_by_token` `vector_axis_orthogonal` (head 13, norm=0.276): +x vs +y: 11.4°, +y vs +z: 4.5°, +x vs +z: 12.4°

## Layer 1 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.429`, energy-weighted `0.431` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.137 | 0.365 | 0.380 | 0.118 | 0.517 | 0.589 |
| `v` | 0.120 | 0.380 | 0.374 | 0.125 | 0.495 | 0.582 |
| `product` | 0.130 | 0.368 | 0.371 | 0.131 | 0.501 | 0.583 |
| `residual` | 0.100 | 0.383 | 0.416 | 0.101 | 0.516 | 0.572 |

### Layer 1 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `states` | 0.198 | 0.353 | 0.374 | 0.074 | 0.572 | 0.562 |
| `rotations` | 0.112 | 0.360 | 0.389 | 0.139 | 0.502 | 0.598 |
| `reflections` | 0.116 | 0.386 | 0.374 | 0.124 | 0.489 | 0.593 |

- Layer 1 `u_by_token` `bivector_rot_inverse` (head 0, norm=0.172): rot_x+ vs rot_x-: 33.9°, rot_y+ vs rot_y-: 10.0°, rot_z+ vs rot_z-: 24.4°
- Layer 1 `u_by_token` `bivector_rot_orthogonal` (head 0, norm=0.190): rot_x+ vs rot_y+: 52.8°, rot_y+ vs rot_z+: 16.5°, rot_x+ vs rot_z+: 40.3°
- Layer 1 `u_by_token` `vector_flip_orthogonal` (head 13, norm=0.161): flip_x vs flip_y: 6.6°, flip_y vs flip_z: 69.5°, flip_x vs flip_z: 75.2°
- Layer 1 `u_by_token` `vector_axis_inverse` (head 14, norm=0.294): +x vs -x: 9.1°, +y vs -y: 10.5°, +z vs -z: 4.6°
- Layer 1 `u_by_token` `vector_axis_orthogonal` (head 14, norm=0.301): +x vs +y: 2.0°, +y vs +z: 2.6°, +x vs +z: 2.0°

### Layer 1 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `states` | 0.125 | 0.434 | 0.311 | 0.130 | 0.436 | 0.581 |
| `rotations` | 0.132 | 0.351 | 0.399 | 0.118 | 0.531 | 0.573 |
| `reflections` | 0.121 | 0.313 | 0.442 | 0.125 | 0.562 | 0.573 |

- Layer 1 `v_by_token` `bivector_rot_inverse` (head 5, norm=0.206): rot_x+ vs rot_x-: 59.3°, rot_y+ vs rot_y-: 22.4°, rot_z+ vs rot_z-: 137.3°
- Layer 1 `v_by_token` `bivector_rot_orthogonal` (head 5, norm=0.209): rot_x+ vs rot_y+: 57.0°, rot_y+ vs rot_z+: 67.9°, rot_x+ vs rot_z+: 23.3°
- Layer 1 `v_by_token` `vector_flip_orthogonal` (head 4, norm=0.148): flip_x vs flip_y: 137.5°, flip_y vs flip_z: 24.2°, flip_x vs flip_z: 141.8°
- Layer 1 `v_by_token` `vector_axis_inverse` (head 0, norm=0.275): +x vs -x: 7.3°, +y vs -y: 14.6°, +z vs -z: 7.0°
- Layer 1 `v_by_token` `vector_axis_orthogonal` (head 0, norm=0.289): +x vs +y: 12.4°, +y vs +z: 10.8°, +x vs +z: 4.7°

## Layer 2 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.430`, energy-weighted `0.436` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.147 | 0.356 | 0.361 | 0.136 | 0.509 | 0.573 |
| `v` | 0.133 | 0.389 | 0.352 | 0.126 | 0.485 | 0.582 |
| `product` | 0.126 | 0.380 | 0.380 | 0.114 | 0.506 | 0.606 |
| `residual` | 0.099 | 0.348 | 0.415 | 0.138 | 0.514 | 0.520 |

### Layer 2 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `states` | 0.121 | 0.304 | 0.395 | 0.180 | 0.516 | 0.562 |
| `rotations` | 0.124 | 0.384 | 0.367 | 0.126 | 0.490 | 0.550 |
| `reflections` | 0.151 | 0.387 | 0.375 | 0.087 | 0.526 | 0.552 |

- Layer 2 `u_by_token` `bivector_rot_inverse` (head 17, norm=0.275): rot_x+ vs rot_x-: 5.2°, rot_y+ vs rot_y-: 28.5°, rot_z+ vs rot_z-: 6.7°
- Layer 2 `u_by_token` `bivector_rot_orthogonal` (head 6, norm=0.296): rot_x+ vs rot_y+: 26.5°, rot_y+ vs rot_z+: 8.5°, rot_x+ vs rot_z+: 25.6°
- Layer 2 `u_by_token` `vector_flip_orthogonal` (head 8, norm=0.341): flip_x vs flip_y: 2.9°, flip_y vs flip_z: 7.9°, flip_x vs flip_z: 10.0°
- Layer 2 `u_by_token` `vector_axis_inverse` (head 7, norm=0.214): +x vs -x: 11.5°, +y vs -y: 9.2°, +z vs -z: 12.2°
- Layer 2 `u_by_token` `vector_axis_orthogonal` (head 7, norm=0.234): +x vs +y: 13.3°, +y vs +z: 20.8°, +x vs +z: 11.5°

### Layer 2 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `states` | 0.090 | 0.353 | 0.388 | 0.168 | 0.479 | 0.577 |
| `rotations` | 0.171 | 0.382 | 0.327 | 0.121 | 0.498 | 0.596 |
| `reflections` | 0.183 | 0.404 | 0.315 | 0.098 | 0.498 | 0.621 |

- Layer 2 `v_by_token` `bivector_rot_inverse` (head 6, norm=0.269): rot_x+ vs rot_x-: 42.4°, rot_y+ vs rot_y-: 16.3°, rot_z+ vs rot_z-: 20.6°
- Layer 2 `v_by_token` `bivector_rot_orthogonal` (head 6, norm=0.277): rot_x+ vs rot_y+: 12.3°, rot_y+ vs rot_z+: 4.4°, rot_x+ vs rot_z+: 14.0°
- Layer 2 `v_by_token` `vector_flip_orthogonal` (head 12, norm=0.308): flip_x vs flip_y: 5.4°, flip_y vs flip_z: 23.8°, flip_x vs flip_z: 22.9°
- Layer 2 `v_by_token` `vector_axis_inverse` (head 0, norm=0.234): +x vs -x: 2.6°, +y vs -y: 13.6°, +z vs -z: 3.6°
- Layer 2 `v_by_token` `vector_axis_orthogonal` (head 0, norm=0.232): +x vs +y: 44.5°, +y vs +z: 61.0°, +x vs +z: 19.2°

# Internal Probe: `clifford-bladegelu`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`CliffordLinearFFN`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pre_act` | 0.127 | 0.377 | 0.372 | 0.125 | 0.499 | 0.623 |
| `post_act` | 0.126 | 0.377 | 0.372 | 0.125 | 0.498 | 0.623 |
| `residual` | 0.150 | 0.354 | 0.363 | 0.132 | 0.513 | 0.607 |

## Layer 1 (`CliffordLinearFFN`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pre_act` | 0.124 | 0.376 | 0.372 | 0.127 | 0.496 | 0.632 |
| `post_act` | 0.123 | 0.376 | 0.373 | 0.128 | 0.496 | 0.633 |
| `residual` | 0.118 | 0.385 | 0.376 | 0.121 | 0.495 | 0.612 |

## Layer 2 (`CliffordLinearFFN`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pre_act` | 0.130 | 0.378 | 0.371 | 0.121 | 0.501 | 0.610 |
| `post_act` | 0.129 | 0.378 | 0.371 | 0.122 | 0.500 | 0.611 |
| `residual` | 0.086 | 0.402 | 0.372 | 0.141 | 0.458 | 0.609 |

# Internal Probe: `clifford-geoglu`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.412`, energy-weighted `0.408` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.127 | 0.374 | 0.371 | 0.128 | 0.497 | 0.622 |
| `v` | 0.143 | 0.357 | 0.354 | 0.146 | 0.497 | 0.599 |
| `product` | 0.124 | 0.378 | 0.377 | 0.121 | 0.501 | 0.673 |
| `residual` | 0.146 | 0.348 | 0.370 | 0.137 | 0.515 | 0.598 |

### Layer 0 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `states` | 0.114 | 0.370 | 0.389 | 0.127 | 0.503 | 0.631 |
| `rotations` | 0.126 | 0.372 | 0.368 | 0.135 | 0.494 | 0.627 |
| `reflections` | 0.135 | 0.377 | 0.349 | 0.139 | 0.484 | 0.630 |

- Layer 0 `u_by_token` `bivector_rot_inverse` (head 99, norm=0.143): rot_x+ vs rot_x-: 26.6°, rot_y+ vs rot_y-: 37.3°, rot_z+ vs rot_z-: 40.9°
- Layer 0 `u_by_token` `bivector_rot_orthogonal` (head 99, norm=0.142): rot_x+ vs rot_y+: 31.7°, rot_y+ vs rot_z+: 36.7°, rot_x+ vs rot_z+: 50.7°
- Layer 0 `u_by_token` `vector_flip_orthogonal` (head 87, norm=0.153): flip_x vs flip_y: 10.3°, flip_y vs flip_z: 21.9°, flip_x vs flip_z: 22.4°
- Layer 0 `u_by_token` `vector_axis_inverse` (head 94, norm=0.143): +x vs -x: 10.2°, +y vs -y: 3.3°, +z vs -z: 22.7°
- Layer 0 `u_by_token` `vector_axis_orthogonal` (head 94, norm=0.146): +x vs +y: 29.4°, +y vs +z: 17.0°, +x vs +z: 42.1°

### Layer 0 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `states` | 0.136 | 0.359 | 0.370 | 0.135 | 0.506 | 0.610 |
| `rotations` | 0.170 | 0.335 | 0.321 | 0.175 | 0.490 | 0.603 |
| `reflections` | 0.168 | 0.333 | 0.324 | 0.175 | 0.492 | 0.596 |

- Layer 0 `v_by_token` `bivector_rot_inverse` (head 67, norm=0.109): rot_x+ vs rot_x-: 40.5°, rot_y+ vs rot_y-: 6.1°, rot_z+ vs rot_z-: 128.1°
- Layer 0 `v_by_token` `bivector_rot_orthogonal` (head 67, norm=0.130): rot_x+ vs rot_y+: 43.6°, rot_y+ vs rot_z+: 38.6°, rot_x+ vs rot_z+: 82.1°
- Layer 0 `v_by_token` `vector_flip_orthogonal` (head 102, norm=0.152): flip_x vs flip_y: 12.2°, flip_y vs flip_z: 19.3°, flip_x vs flip_z: 31.5°
- Layer 0 `v_by_token` `vector_axis_inverse` (head 126, norm=0.162): +x vs -x: 23.1°, +y vs -y: 30.0°, +z vs -z: 24.5°
- Layer 0 `v_by_token` `vector_axis_orthogonal` (head 126, norm=0.155): +x vs +y: 13.6°, +y vs +z: 50.6°, +x vs +z: 37.0°

## Layer 1 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.418`, energy-weighted `0.415` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.129 | 0.378 | 0.368 | 0.125 | 0.497 | 0.626 |
| `v` | 0.143 | 0.361 | 0.363 | 0.132 | 0.507 | 0.598 |
| `product` | 0.124 | 0.377 | 0.376 | 0.123 | 0.500 | 0.671 |
| `residual` | 0.132 | 0.367 | 0.376 | 0.125 | 0.508 | 0.609 |

### Layer 1 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `states` | 0.146 | 0.388 | 0.347 | 0.119 | 0.493 | 0.640 |
| `rotations` | 0.124 | 0.374 | 0.371 | 0.130 | 0.496 | 0.629 |
| `reflections` | 0.130 | 0.373 | 0.359 | 0.138 | 0.489 | 0.631 |

- Layer 1 `u_by_token` `bivector_rot_inverse` (head 128, norm=0.112): rot_x+ vs rot_x-: 27.9°, rot_y+ vs rot_y-: 19.3°, rot_z+ vs rot_z-: 42.5°
- Layer 1 `u_by_token` `bivector_rot_orthogonal` (head 128, norm=0.113): rot_x+ vs rot_y+: 8.9°, rot_y+ vs rot_z+: 22.7°, rot_x+ vs rot_z+: 20.1°
- Layer 1 `u_by_token` `vector_flip_orthogonal` (head 156, norm=0.139): flip_x vs flip_y: 6.2°, flip_y vs flip_z: 23.1°, flip_x vs flip_z: 23.0°
- Layer 1 `u_by_token` `vector_axis_inverse` (head 121, norm=0.232): +x vs -x: 22.9°, +y vs -y: 10.8°, +z vs -z: 15.4°
- Layer 1 `u_by_token` `vector_axis_orthogonal` (head 121, norm=0.232): +x vs +y: 26.4°, +y vs +z: 45.8°, +x vs +z: 22.7°

### Layer 1 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `states` | 0.138 | 0.360 | 0.376 | 0.126 | 0.513 | 0.603 |
| `rotations` | 0.167 | 0.341 | 0.351 | 0.141 | 0.518 | 0.600 |
| `reflections` | 0.154 | 0.362 | 0.354 | 0.130 | 0.508 | 0.610 |

- Layer 1 `v_by_token` `bivector_rot_inverse` (head 86, norm=0.108): rot_x+ vs rot_x-: 36.7°, rot_y+ vs rot_y-: 26.3°, rot_z+ vs rot_z-: 18.9°
- Layer 1 `v_by_token` `bivector_rot_orthogonal` (head 86, norm=0.110): rot_x+ vs rot_y+: 67.2°, rot_y+ vs rot_z+: 40.0°, rot_x+ vs rot_z+: 28.9°
- Layer 1 `v_by_token` `vector_flip_orthogonal` (head 57, norm=0.090): flip_x vs flip_y: 11.5°, flip_y vs flip_z: 19.4°, flip_x vs flip_z: 18.0°
- Layer 1 `v_by_token` `vector_axis_inverse` (head 7, norm=0.157): +x vs -x: 6.5°, +y vs -y: 31.8°, +z vs -z: 10.9°
- Layer 1 `v_by_token` `vector_axis_orthogonal` (head 75, norm=0.170): +x vs +y: 45.7°, +y vs +z: 151.5°, +x vs +z: 130.2°

## Layer 2 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.414`, energy-weighted `0.406` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.122 | 0.373 | 0.376 | 0.130 | 0.497 | 0.648 |
| `v` | 0.149 | 0.354 | 0.356 | 0.141 | 0.505 | 0.605 |
| `product` | 0.123 | 0.374 | 0.378 | 0.126 | 0.501 | 0.682 |
| `residual` | 0.110 | 0.333 | 0.406 | 0.151 | 0.516 | 0.599 |

### Layer 2 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `states` | 0.119 | 0.387 | 0.355 | 0.139 | 0.474 | 0.650 |
| `rotations` | 0.121 | 0.386 | 0.367 | 0.126 | 0.488 | 0.653 |
| `reflections` | 0.115 | 0.385 | 0.371 | 0.128 | 0.486 | 0.660 |

- Layer 2 `u_by_token` `bivector_rot_inverse` (head 124, norm=0.223): rot_x+ vs rot_x-: 8.4°, rot_y+ vs rot_y-: 13.4°, rot_z+ vs rot_z-: 6.3°
- Layer 2 `u_by_token` `bivector_rot_orthogonal` (head 142, norm=0.225): rot_x+ vs rot_y+: 20.7°, rot_y+ vs rot_z+: 3.3°, rot_x+ vs rot_z+: 17.4°
- Layer 2 `u_by_token` `vector_flip_orthogonal` (head 110, norm=0.284): flip_x vs flip_y: 2.9°, flip_y vs flip_z: 7.0°, flip_x vs flip_z: 9.8°
- Layer 2 `u_by_token` `vector_axis_inverse` (head 110, norm=0.378): +x vs -x: 11.7°, +y vs -y: 7.0°, +z vs -z: 11.9°
- Layer 2 `u_by_token` `vector_axis_orthogonal` (head 110, norm=0.399): +x vs +y: 18.7°, +y vs +z: 11.9°, +x vs +z: 23.8°

### Layer 2 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `states` | 0.140 | 0.367 | 0.370 | 0.123 | 0.510 | 0.604 |
| `rotations` | 0.191 | 0.312 | 0.321 | 0.176 | 0.512 | 0.595 |
| `reflections` | 0.211 | 0.306 | 0.306 | 0.177 | 0.517 | 0.595 |

- Layer 2 `v_by_token` `bivector_rot_inverse` (head 41, norm=0.127): rot_x+ vs rot_x-: 19.2°, rot_y+ vs rot_y-: 15.6°, rot_z+ vs rot_z-: 25.3°
- Layer 2 `v_by_token` `bivector_rot_orthogonal` (head 124, norm=0.129): rot_x+ vs rot_y+: 51.6°, rot_y+ vs rot_z+: 34.9°, rot_x+ vs rot_z+: 19.8°
- Layer 2 `v_by_token` `vector_flip_orthogonal` (head 136, norm=0.161): flip_x vs flip_y: 6.6°, flip_y vs flip_z: 10.6°, flip_x vs flip_z: 13.5°
- Layer 2 `v_by_token` `vector_axis_inverse` (head 137, norm=0.186): +x vs -x: 89.6°, +y vs -y: 12.9°, +z vs -z: 39.0°
- Layer 2 `v_by_token` `vector_axis_orthogonal` (head 65, norm=0.202): +x vs +y: 74.2°, +y vs +z: 82.9°, +x vs +z: 41.3°

