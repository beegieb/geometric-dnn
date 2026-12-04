# Internal Multivector Probes: `oh_pose` (`Cl(3, 0)`, `N=5000`)

| Arm | n | Params (FFN) | FFN Width | Val Final | Test All | Test Final | OOD Final | Train Final | Steps->99% | Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense-gelu` | 3 | 153,008 (99,264) | 256 | 0.959 | 0.988 | 0.953 | 0.033 | 1.000 | — | 14.6 |
| `dense-swiglu` | 3 | 152,876 (99,132) | 170 | 0.996 | 0.997 | 0.988 | 0.037 | 1.000 | 3700 | 14.4 |
| `dense-geoglu` | 3 | 151,712 (97,968) | 168 | 0.988 | 0.998 | 0.992 | 0.036 | 1.000 | — | 17.2 |
| `scrambled-geoglu` | 3 | 151,712 (97,968) | 168 | 0.996 | 0.998 | 0.992 | 0.043 | 1.000 | 3550 | 17.5 |
| `clifford-bladegelu` | 3 | 153,080 (99,336) | 1944 | 0.996 | 0.998 | 0.993 | 0.051 | 1.000 | 3800 | 16.2 |
| `clifford-geoglu` | 3 | 152,960 (99,408) | 1272 | 0.947 | 0.984 | 0.935 | 0.021 | 1.000 | — | 64.3 |

# Internal Probe: `dense-gelu`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`DenseGELUFFN`)
- Residual grade energy: `[0.126 | 0.358 | 0.390 | 0.126]`, even `0.516`, versor res `0.581`

## Layer 1 (`DenseGELUFFN`)
- Residual grade energy: `[0.121 | 0.361 | 0.391 | 0.127]`, even `0.512`, versor res `0.591`

## Layer 2 (`DenseGELUFFN`)
- Residual grade energy: `[0.113 | 0.328 | 0.490 | 0.069]`, even `0.603`, versor res `0.539`

# Internal Probe: `dense-swiglu`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`DenseSwiGLUFFN`)
- Residual grade energy: `[0.125 | 0.357 | 0.393 | 0.125]`, even `0.518`, versor res `0.583`

## Layer 1 (`DenseSwiGLUFFN`)
- Residual grade energy: `[0.109 | 0.367 | 0.404 | 0.120]`, even `0.513`, versor res `0.584`

## Layer 2 (`DenseSwiGLUFFN`)
- Residual grade energy: `[0.114 | 0.373 | 0.347 | 0.167]`, even `0.461`, versor res `0.571`

# Internal Probe: `dense-geoglu`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.430`, energy-weighted `0.430` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.124 | 0.371 | 0.384 | 0.120 | 0.508 | 0.610 |
| `v` | 0.117 | 0.372 | 0.379 | 0.132 | 0.496 | 0.615 |
| `product` | 0.121 | 0.380 | 0.385 | 0.115 | 0.506 | 0.679 |
| `residual` | 0.126 | 0.308 | 0.431 | 0.135 | 0.557 | 0.581 |

### Layer 0 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.103 | 0.383 | 0.394 | 0.121 | 0.496 | 0.614 |
| `reflections` | 0.135 | 0.372 | 0.365 | 0.127 | 0.500 | 0.605 |

- Layer 0 `u_by_token` `bivector_rot_inverse` (head 9, norm=0.117): rot_x+ vs rot_x-: 17.3°, rot_y+ vs rot_y-: 8.7°, rot_z+ vs rot_z-: 30.0°
- Layer 0 `u_by_token` `bivector_rot_orthogonal` (head 9, norm=0.108): rot_x+ vs rot_y+: 27.1°, rot_y+ vs rot_z+: 26.0°, rot_x+ vs rot_z+: 8.1°
- Layer 0 `u_by_token` `vector_flip_orthogonal` (head 5, norm=0.121): flip_x vs flip_y: 17.5°, flip_y vs flip_z: 68.3°, flip_x vs flip_z: 62.1°

### Layer 0 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.121 | 0.368 | 0.389 | 0.122 | 0.510 | 0.622 |
| `reflections` | 0.111 | 0.372 | 0.379 | 0.137 | 0.490 | 0.621 |

- Layer 0 `v_by_token` `bivector_rot_inverse` (head 6, norm=0.128): rot_x+ vs rot_x-: 14.2°, rot_y+ vs rot_y-: 2.6°, rot_z+ vs rot_z-: 9.2°
- Layer 0 `v_by_token` `bivector_rot_orthogonal` (head 6, norm=0.129): rot_x+ vs rot_y+: 31.5°, rot_y+ vs rot_z+: 58.0°, rot_x+ vs rot_z+: 42.1°
- Layer 0 `v_by_token` `vector_flip_orthogonal` (head 17, norm=0.104): flip_x vs flip_y: 29.7°, flip_y vs flip_z: 97.9°, flip_x vs flip_z: 84.5°

## Layer 1 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.438`, energy-weighted `0.440` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.136 | 0.378 | 0.367 | 0.120 | 0.502 | 0.590 |
| `v` | 0.119 | 0.368 | 0.407 | 0.106 | 0.526 | 0.583 |
| `product` | 0.129 | 0.371 | 0.377 | 0.123 | 0.506 | 0.654 |
| `residual` | 0.115 | 0.368 | 0.383 | 0.133 | 0.498 | 0.588 |

### Layer 1 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.114 | 0.453 | 0.315 | 0.118 | 0.429 | 0.571 |
| `reflections` | 0.093 | 0.460 | 0.368 | 0.079 | 0.461 | 0.595 |

- Layer 1 `u_by_token` `bivector_rot_inverse` (head 14, norm=0.072): rot_x+ vs rot_x-: 65.5°, rot_y+ vs rot_y-: 22.5°, rot_z+ vs rot_z-: 21.0°
- Layer 1 `u_by_token` `bivector_rot_orthogonal` (head 14, norm=0.074): rot_x+ vs rot_y+: 46.4°, rot_y+ vs rot_z+: 27.6°, rot_x+ vs rot_z+: 28.9°
- Layer 1 `u_by_token` `vector_flip_orthogonal` (head 18, norm=0.112): flip_x vs flip_y: 11.3°, flip_y vs flip_z: 22.7°, flip_x vs flip_z: 18.5°

### Layer 1 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.145 | 0.345 | 0.422 | 0.088 | 0.566 | 0.599 |
| `reflections` | 0.110 | 0.416 | 0.395 | 0.080 | 0.505 | 0.607 |

- Layer 1 `v_by_token` `bivector_rot_inverse` (head 5, norm=0.084): rot_x+ vs rot_x-: 172.8°, rot_y+ vs rot_y-: 132.5°, rot_z+ vs rot_z-: 87.8°
- Layer 1 `v_by_token` `bivector_rot_orthogonal` (head 5, norm=0.098): rot_x+ vs rot_y+: 74.9°, rot_y+ vs rot_z+: 57.6°, rot_x+ vs rot_z+: 44.7°
- Layer 1 `v_by_token` `vector_flip_orthogonal` (head 10, norm=0.090): flip_x vs flip_y: 15.2°, flip_y vs flip_z: 92.5°, flip_x vs flip_z: 80.2°

## Layer 2 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.434`, energy-weighted `0.436` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.120 | 0.366 | 0.392 | 0.122 | 0.512 | 0.589 |
| `v` | 0.133 | 0.367 | 0.389 | 0.111 | 0.521 | 0.592 |
| `product` | 0.123 | 0.378 | 0.378 | 0.121 | 0.501 | 0.665 |
| `residual` | 0.120 | 0.427 | 0.290 | 0.163 | 0.410 | 0.498 |

### Layer 2 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.087 | 0.390 | 0.415 | 0.108 | 0.502 | 0.587 |
| `reflections` | 0.135 | 0.359 | 0.389 | 0.117 | 0.524 | 0.619 |

- Layer 2 `u_by_token` `bivector_rot_inverse` (head 1, norm=0.155): rot_x+ vs rot_x-: 25.7°, rot_y+ vs rot_y-: 28.9°, rot_z+ vs rot_z-: 32.1°
- Layer 2 `u_by_token` `bivector_rot_orthogonal` (head 1, norm=0.163): rot_x+ vs rot_y+: 29.5°, rot_y+ vs rot_z+: 26.8°, rot_x+ vs rot_z+: 12.9°
- Layer 2 `u_by_token` `vector_flip_orthogonal` (head 7, norm=0.170): flip_x vs flip_y: 6.0°, flip_y vs flip_z: 13.7°, flip_x vs flip_z: 8.3°

### Layer 2 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.129 | 0.370 | 0.373 | 0.128 | 0.502 | 0.577 |
| `reflections` | 0.141 | 0.382 | 0.385 | 0.093 | 0.525 | 0.603 |

- Layer 2 `v_by_token` `bivector_rot_inverse` (head 9, norm=0.153): rot_x+ vs rot_x-: 13.4°, rot_y+ vs rot_y-: 3.9°, rot_z+ vs rot_z-: 13.7°
- Layer 2 `v_by_token` `bivector_rot_orthogonal` (head 13, norm=0.149): rot_x+ vs rot_y+: 27.0°, rot_y+ vs rot_z+: 2.8°, rot_x+ vs rot_z+: 27.4°
- Layer 2 `v_by_token` `vector_flip_orthogonal` (head 0, norm=0.148): flip_x vs flip_y: 22.9°, flip_y vs flip_z: 23.6°, flip_x vs flip_z: 15.9°

# Internal Probe: `scrambled-geoglu`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.436`, energy-weighted `0.435` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.124 | 0.381 | 0.369 | 0.125 | 0.494 | 0.592 |
| `v` | 0.119 | 0.379 | 0.383 | 0.119 | 0.502 | 0.593 |
| `product` | 0.120 | 0.380 | 0.379 | 0.120 | 0.499 | 0.595 |
| `residual` | 0.115 | 0.343 | 0.417 | 0.124 | 0.533 | 0.590 |

### Layer 0 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.125 | 0.336 | 0.411 | 0.128 | 0.536 | 0.573 |
| `reflections` | 0.112 | 0.407 | 0.353 | 0.128 | 0.466 | 0.577 |

- Layer 0 `u_by_token` `bivector_rot_inverse` (head 8, norm=0.182): rot_x+ vs rot_x-: 50.4°, rot_y+ vs rot_y-: 33.1°, rot_z+ vs rot_z-: 23.0°
- Layer 0 `u_by_token` `bivector_rot_orthogonal` (head 8, norm=0.199): rot_x+ vs rot_y+: 22.2°, rot_y+ vs rot_z+: 8.9°, rot_x+ vs rot_z+: 13.6°
- Layer 0 `u_by_token` `vector_flip_orthogonal` (head 20, norm=0.188): flip_x vs flip_y: 93.7°, flip_y vs flip_z: 91.6°, flip_x vs flip_z: 29.9°

### Layer 0 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.104 | 0.404 | 0.378 | 0.114 | 0.482 | 0.611 |
| `reflections` | 0.114 | 0.410 | 0.364 | 0.112 | 0.478 | 0.591 |

- Layer 0 `v_by_token` `bivector_rot_inverse` (head 2, norm=0.135): rot_x+ vs rot_x-: 165.0°, rot_y+ vs rot_y-: 142.2°, rot_z+ vs rot_z-: 83.5°
- Layer 0 `v_by_token` `bivector_rot_orthogonal` (head 13, norm=0.137): rot_x+ vs rot_y+: 28.2°, rot_y+ vs rot_z+: 60.6°, rot_x+ vs rot_z+: 43.4°
- Layer 0 `v_by_token` `vector_flip_orthogonal` (head 2, norm=0.176): flip_x vs flip_y: 52.8°, flip_y vs flip_z: 145.5°, flip_x vs flip_z: 157.3°

## Layer 1 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.421`, energy-weighted `0.419` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.132 | 0.351 | 0.385 | 0.132 | 0.517 | 0.586 |
| `v` | 0.126 | 0.369 | 0.383 | 0.122 | 0.509 | 0.588 |
| `product` | 0.132 | 0.379 | 0.368 | 0.121 | 0.500 | 0.589 |
| `residual` | 0.128 | 0.356 | 0.386 | 0.130 | 0.514 | 0.589 |

### Layer 1 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.161 | 0.328 | 0.385 | 0.126 | 0.546 | 0.570 |
| `reflections` | 0.140 | 0.316 | 0.422 | 0.122 | 0.562 | 0.592 |

- Layer 1 `u_by_token` `bivector_rot_inverse` (head 14, norm=0.190): rot_x+ vs rot_x-: 6.7°, rot_y+ vs rot_y-: 38.0°, rot_z+ vs rot_z-: 8.5°
- Layer 1 `u_by_token` `bivector_rot_orthogonal` (head 14, norm=0.190): rot_x+ vs rot_y+: 9.0°, rot_y+ vs rot_z+: 8.9°, rot_x+ vs rot_z+: 5.7°
- Layer 1 `u_by_token` `vector_flip_orthogonal` (head 19, norm=0.100): flip_x vs flip_y: 35.4°, flip_y vs flip_z: 52.3°, flip_x vs flip_z: 59.1°

### Layer 1 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.154 | 0.353 | 0.379 | 0.115 | 0.532 | 0.597 |
| `reflections` | 0.092 | 0.439 | 0.349 | 0.120 | 0.441 | 0.570 |

- Layer 1 `v_by_token` `bivector_rot_inverse` (head 7, norm=0.129): rot_x+ vs rot_x-: 26.4°, rot_y+ vs rot_y-: 5.8°, rot_z+ vs rot_z-: 14.9°
- Layer 1 `v_by_token` `bivector_rot_orthogonal` (head 7, norm=0.123): rot_x+ vs rot_y+: 27.8°, rot_y+ vs rot_z+: 45.2°, rot_x+ vs rot_z+: 24.1°
- Layer 1 `v_by_token` `vector_flip_orthogonal` (head 14, norm=0.130): flip_x vs flip_y: 24.7°, flip_y vs flip_z: 20.0°, flip_x vs flip_z: 33.7°

## Layer 2 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.434`, energy-weighted `0.433` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.130 | 0.377 | 0.377 | 0.117 | 0.506 | 0.588 |
| `v` | 0.124 | 0.367 | 0.381 | 0.128 | 0.504 | 0.584 |
| `product` | 0.124 | 0.361 | 0.387 | 0.128 | 0.511 | 0.603 |
| `residual` | 0.154 | 0.374 | 0.313 | 0.159 | 0.467 | 0.562 |

### Layer 2 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.131 | 0.417 | 0.349 | 0.103 | 0.480 | 0.586 |
| `reflections` | 0.115 | 0.391 | 0.392 | 0.102 | 0.507 | 0.591 |

- Layer 2 `u_by_token` `bivector_rot_inverse` (head 3, norm=0.234): rot_x+ vs rot_x-: 29.9°, rot_y+ vs rot_y-: 15.6°, rot_z+ vs rot_z-: 21.7°
- Layer 2 `u_by_token` `bivector_rot_orthogonal` (head 3, norm=0.219): rot_x+ vs rot_y+: 43.7°, rot_y+ vs rot_z+: 14.6°, rot_x+ vs rot_z+: 34.0°
- Layer 2 `u_by_token` `vector_flip_orthogonal` (head 3, norm=0.230): flip_x vs flip_y: 10.5°, flip_y vs flip_z: 11.0°, flip_x vs flip_z: 13.9°

### Layer 2 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.135 | 0.410 | 0.341 | 0.114 | 0.476 | 0.583 |
| `reflections` | 0.151 | 0.422 | 0.320 | 0.107 | 0.471 | 0.583 |

- Layer 2 `v_by_token` `bivector_rot_inverse` (head 4, norm=0.215): rot_x+ vs rot_x-: 6.4°, rot_y+ vs rot_y-: 12.8°, rot_z+ vs rot_z-: 18.8°
- Layer 2 `v_by_token` `bivector_rot_orthogonal` (head 4, norm=0.207): rot_x+ vs rot_y+: 14.4°, rot_y+ vs rot_z+: 15.3°, rot_x+ vs rot_z+: 2.9°
- Layer 2 `v_by_token` `vector_flip_orthogonal` (head 8, norm=0.296): flip_x vs flip_y: 16.3°, flip_y vs flip_z: 11.1°, flip_x vs flip_z: 10.2°

# Internal Probe: `clifford-bladegelu`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`CliffordLinearFFN`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pre_act` | 0.121 | 0.367 | 0.383 | 0.129 | 0.504 | 0.604 |
| `post_act` | 0.121 | 0.366 | 0.384 | 0.129 | 0.505 | 0.606 |
| `residual` | 0.121 | 0.381 | 0.366 | 0.132 | 0.487 | 0.598 |

## Layer 1 (`CliffordLinearFFN`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pre_act` | 0.130 | 0.363 | 0.382 | 0.126 | 0.511 | 0.609 |
| `post_act` | 0.129 | 0.364 | 0.383 | 0.124 | 0.512 | 0.613 |
| `residual` | 0.127 | 0.372 | 0.368 | 0.133 | 0.495 | 0.592 |

## Layer 2 (`CliffordLinearFFN`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pre_act` | 0.133 | 0.367 | 0.372 | 0.129 | 0.504 | 0.593 |
| `post_act` | 0.127 | 0.372 | 0.375 | 0.126 | 0.502 | 0.601 |
| `residual` | 0.131 | 0.386 | 0.361 | 0.123 | 0.492 | 0.585 |

# Internal Probe: `clifford-geoglu`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.427`, energy-weighted `0.424` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.121 | 0.375 | 0.387 | 0.117 | 0.507 | 0.614 |
| `v` | 0.130 | 0.365 | 0.374 | 0.131 | 0.504 | 0.595 |
| `product` | 0.126 | 0.375 | 0.375 | 0.124 | 0.501 | 0.668 |
| `residual` | 0.127 | 0.364 | 0.396 | 0.114 | 0.522 | 0.584 |

### Layer 0 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.120 | 0.378 | 0.390 | 0.112 | 0.510 | 0.619 |
| `reflections` | 0.123 | 0.370 | 0.389 | 0.118 | 0.512 | 0.616 |

- Layer 0 `u_by_token` `bivector_rot_inverse` (head 140, norm=0.131): rot_x+ vs rot_x-: 14.6°, rot_y+ vs rot_y-: 20.2°, rot_z+ vs rot_z-: 39.1°
- Layer 0 `u_by_token` `bivector_rot_orthogonal` (head 24, norm=0.145): rot_x+ vs rot_y+: 22.6°, rot_y+ vs rot_z+: 39.0°, rot_x+ vs rot_z+: 52.7°
- Layer 0 `u_by_token` `vector_flip_orthogonal` (head 27, norm=0.129): flip_x vs flip_y: 16.1°, flip_y vs flip_z: 12.2°, flip_x vs flip_z: 19.6°

### Layer 0 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.137 | 0.351 | 0.370 | 0.141 | 0.508 | 0.594 |
| `reflections` | 0.132 | 0.361 | 0.363 | 0.145 | 0.494 | 0.594 |

- Layer 0 `v_by_token` `bivector_rot_inverse` (head 37, norm=0.108): rot_x+ vs rot_x-: 28.3°, rot_y+ vs rot_y-: 41.3°, rot_z+ vs rot_z-: 28.3°
- Layer 0 `v_by_token` `bivector_rot_orthogonal` (head 101, norm=0.114): rot_x+ vs rot_y+: 20.9°, rot_y+ vs rot_z+: 32.6°, rot_x+ vs rot_z+: 48.4°
- Layer 0 `v_by_token` `vector_flip_orthogonal` (head 55, norm=0.117): flip_x vs flip_y: 57.4°, flip_y vs flip_z: 53.0°, flip_x vs flip_z: 82.2°

## Layer 1 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.427`, energy-weighted `0.427` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.126 | 0.374 | 0.373 | 0.127 | 0.498 | 0.604 |
| `v` | 0.128 | 0.379 | 0.374 | 0.120 | 0.502 | 0.595 |
| `product` | 0.126 | 0.376 | 0.374 | 0.124 | 0.500 | 0.663 |
| `residual` | 0.116 | 0.369 | 0.407 | 0.109 | 0.523 | 0.595 |

### Layer 1 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.124 | 0.372 | 0.385 | 0.120 | 0.509 | 0.605 |
| `reflections` | 0.129 | 0.370 | 0.370 | 0.130 | 0.499 | 0.607 |

- Layer 1 `u_by_token` `bivector_rot_inverse` (head 137, norm=0.101): rot_x+ vs rot_x-: 15.9°, rot_y+ vs rot_y-: 21.6°, rot_z+ vs rot_z-: 41.6°
- Layer 1 `u_by_token` `bivector_rot_orthogonal` (head 137, norm=0.112): rot_x+ vs rot_y+: 12.3°, rot_y+ vs rot_z+: 45.5°, rot_x+ vs rot_z+: 41.8°
- Layer 1 `u_by_token` `vector_flip_orthogonal` (head 0, norm=0.120): flip_x vs flip_y: 20.1°, flip_y vs flip_z: 22.5°, flip_x vs flip_z: 4.7°

### Layer 1 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.131 | 0.376 | 0.373 | 0.119 | 0.504 | 0.590 |
| `reflections` | 0.126 | 0.375 | 0.379 | 0.121 | 0.504 | 0.602 |

- Layer 1 `v_by_token` `bivector_rot_inverse` (head 95, norm=0.115): rot_x+ vs rot_x-: 28.0°, rot_y+ vs rot_y-: 9.4°, rot_z+ vs rot_z-: 11.0°
- Layer 1 `v_by_token` `bivector_rot_orthogonal` (head 39, norm=0.115): rot_x+ vs rot_y+: 14.9°, rot_y+ vs rot_z+: 31.8°, rot_x+ vs rot_z+: 46.0°
- Layer 1 `v_by_token` `vector_flip_orthogonal` (head 60, norm=0.106): flip_x vs flip_y: 21.3°, flip_y vs flip_z: 27.8°, flip_x vs flip_z: 47.8°

## Layer 2 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.432`, energy-weighted `0.432` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.127 | 0.373 | 0.376 | 0.124 | 0.503 | 0.602 |
| `v` | 0.121 | 0.384 | 0.376 | 0.119 | 0.497 | 0.591 |
| `product` | 0.127 | 0.376 | 0.372 | 0.125 | 0.499 | 0.660 |
| `residual` | 0.175 | 0.330 | 0.363 | 0.132 | 0.538 | 0.572 |

### Layer 2 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.132 | 0.368 | 0.370 | 0.129 | 0.502 | 0.599 |
| `reflections` | 0.136 | 0.384 | 0.362 | 0.119 | 0.498 | 0.606 |

- Layer 2 `u_by_token` `bivector_rot_inverse` (head 30, norm=0.149): rot_x+ vs rot_x-: 27.6°, rot_y+ vs rot_y-: 15.4°, rot_z+ vs rot_z-: 25.7°
- Layer 2 `u_by_token` `bivector_rot_orthogonal` (head 30, norm=0.174): rot_x+ vs rot_y+: 5.6°, rot_y+ vs rot_z+: 18.6°, rot_x+ vs rot_z+: 14.0°
- Layer 2 `u_by_token` `vector_flip_orthogonal` (head 74, norm=0.145): flip_x vs flip_y: 18.1°, flip_y vs flip_z: 6.9°, flip_x vs flip_z: 24.1°

### Layer 2 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.118 | 0.388 | 0.384 | 0.111 | 0.502 | 0.586 |
| `reflections` | 0.117 | 0.396 | 0.382 | 0.106 | 0.499 | 0.588 |

- Layer 2 `v_by_token` `bivector_rot_inverse` (head 36, norm=0.186): rot_x+ vs rot_x-: 7.8°, rot_y+ vs rot_y-: 17.8°, rot_z+ vs rot_z-: 8.4°
- Layer 2 `v_by_token` `bivector_rot_orthogonal` (head 36, norm=0.181): rot_x+ vs rot_y+: 18.9°, rot_y+ vs rot_z+: 19.8°, rot_x+ vs rot_z+: 14.6°
- Layer 2 `v_by_token` `vector_flip_orthogonal` (head 25, norm=0.156): flip_x vs flip_y: 7.8°, flip_y vs flip_z: 5.8°, flip_x vs flip_z: 13.5°

