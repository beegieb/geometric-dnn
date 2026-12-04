# Internal Multivector Probes: `oh_pose` (`Cl(3, 0)`, `N=3000`)

| Arm | n | Params (FFN) | FFN Width | Val Final | Test All | Test Final | OOD Final | Train Final | Steps->99% | Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense-geoglu` | 3 | 151,712 (97,968) | 168 | 0.633 | 0.894 | 0.587 | 0.032 | 1.000 | — | 7.2 |
| `dense-geoglu-silu` | 3 | 151,712 (97,968) | 168 | 0.557 | 0.881 | 0.536 | 0.040 | 1.000 | — | 6.8 |
| `dense-sandwich` | 3 | 151,712 (97,968) | 168 | 0.508 | 0.859 | 0.454 | 0.016 | 1.000 | — | 9.2 |
| `clifford-bladegelu` | 3 | 153,080 (99,336) | 1944 | 0.508 | 0.856 | 0.444 | 0.026 | 1.000 | — | 6.5 |
| `scrambled-bladegelu` | 3 | 153,080 (99,336) | 1944 | 0.514 | 0.861 | 0.465 | 0.019 | 1.000 | — | 6.6 |

# Internal Probe: `dense-geoglu`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.420`, energy-weighted `0.418` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.138 | 0.359 | 0.369 | 0.135 | 0.507 | 0.588 |
| `v` | 0.125 | 0.346 | 0.400 | 0.130 | 0.524 | 0.591 |
| `product` | 0.121 | 0.379 | 0.372 | 0.127 | 0.494 | 0.658 |
| `residual` | 0.121 | 0.391 | 0.359 | 0.129 | 0.481 | 0.583 |

### Layer 0 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.126 | 0.349 | 0.389 | 0.136 | 0.515 | 0.593 |
| `reflections` | 0.125 | 0.374 | 0.386 | 0.115 | 0.511 | 0.592 |

- Layer 0 `u_by_token` `bivector_rot_inverse` (head 19, norm=0.515): rot_x+ vs rot_x-: 50.0°, rot_y+ vs rot_y-: 37.8°, rot_z+ vs rot_z-: 136.6°
- Layer 0 `u_by_token` `bivector_rot_orthogonal` (head 11, norm=0.477): rot_x+ vs rot_y+: 117.9°, rot_y+ vs rot_z+: 126.4°, rot_x+ vs rot_z+: 115.7°
- Layer 0 `u_by_token` `vector_flip_orthogonal` (head 0, norm=0.487): flip_x vs flip_y: 133.2°, flip_y vs flip_z: 110.9°, flip_x vs flip_z: 115.9°

### Layer 0 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.138 | 0.330 | 0.424 | 0.108 | 0.562 | 0.580 |
| `reflections` | 0.134 | 0.320 | 0.393 | 0.153 | 0.527 | 0.597 |

- Layer 0 `v_by_token` `bivector_rot_inverse` (head 18, norm=0.593): rot_x+ vs rot_x-: 123.5°, rot_y+ vs rot_y-: 96.4°, rot_z+ vs rot_z-: 125.0°
- Layer 0 `v_by_token` `bivector_rot_orthogonal` (head 20, norm=0.629): rot_x+ vs rot_y+: 165.2°, rot_y+ vs rot_z+: 105.7°, rot_x+ vs rot_z+: 89.1°
- Layer 0 `v_by_token` `vector_flip_orthogonal` (head 5, norm=0.706): flip_x vs flip_y: 58.2°, flip_y vs flip_z: 160.1°, flip_x vs flip_z: 141.7°

## Layer 1 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.431`, energy-weighted `0.430` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.125 | 0.376 | 0.370 | 0.128 | 0.495 | 0.582 |
| `v` | 0.113 | 0.380 | 0.379 | 0.128 | 0.492 | 0.588 |
| `product` | 0.124 | 0.369 | 0.378 | 0.128 | 0.503 | 0.656 |
| `residual` | 0.116 | 0.380 | 0.378 | 0.125 | 0.494 | 0.591 |

### Layer 1 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.119 | 0.400 | 0.349 | 0.132 | 0.468 | 0.603 |
| `reflections` | 0.126 | 0.413 | 0.340 | 0.121 | 0.466 | 0.577 |

- Layer 1 `u_by_token` `bivector_rot_inverse` (head 16, norm=0.450): rot_x+ vs rot_x-: 47.8°, rot_y+ vs rot_y-: 114.8°, rot_z+ vs rot_z-: 88.1°
- Layer 1 `u_by_token` `bivector_rot_orthogonal` (head 14, norm=0.483): rot_x+ vs rot_y+: 143.4°, rot_y+ vs rot_z+: 125.7°, rot_x+ vs rot_z+: 91.0°
- Layer 1 `u_by_token` `vector_flip_orthogonal` (head 10, norm=0.501): flip_x vs flip_y: 95.8°, flip_y vs flip_z: 111.0°, flip_x vs flip_z: 153.1°

### Layer 1 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.105 | 0.350 | 0.382 | 0.163 | 0.488 | 0.582 |
| `reflections` | 0.107 | 0.379 | 0.371 | 0.144 | 0.478 | 0.578 |

- Layer 1 `v_by_token` `bivector_rot_inverse` (head 12, norm=0.459): rot_x+ vs rot_x-: 159.0°, rot_y+ vs rot_y-: 143.1°, rot_z+ vs rot_z-: 121.4°
- Layer 1 `v_by_token` `bivector_rot_orthogonal` (head 20, norm=0.516): rot_x+ vs rot_y+: 89.0°, rot_y+ vs rot_z+: 138.6°, rot_x+ vs rot_z+: 132.4°
- Layer 1 `v_by_token` `vector_flip_orthogonal` (head 8, norm=0.448): flip_x vs flip_y: 56.7°, flip_y vs flip_z: 152.1°, flip_x vs flip_z: 151.3°

## Layer 2 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.429`, energy-weighted `0.429` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.130 | 0.381 | 0.367 | 0.122 | 0.497 | 0.586 |
| `v` | 0.125 | 0.369 | 0.378 | 0.127 | 0.504 | 0.587 |
| `product` | 0.123 | 0.378 | 0.371 | 0.129 | 0.493 | 0.659 |
| `residual` | 0.118 | 0.380 | 0.370 | 0.132 | 0.488 | 0.591 |

### Layer 2 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.115 | 0.424 | 0.359 | 0.102 | 0.474 | 0.596 |
| `reflections` | 0.134 | 0.442 | 0.305 | 0.118 | 0.439 | 0.581 |

- Layer 2 `u_by_token` `bivector_rot_inverse` (head 10, norm=0.511): rot_x+ vs rot_x-: 97.8°, rot_y+ vs rot_y-: 135.6°, rot_z+ vs rot_z-: 73.4°
- Layer 2 `u_by_token` `bivector_rot_orthogonal` (head 4, norm=0.566): rot_x+ vs rot_y+: 111.3°, rot_y+ vs rot_z+: 103.9°, rot_x+ vs rot_z+: 144.8°
- Layer 2 `u_by_token` `vector_flip_orthogonal` (head 9, norm=0.465): flip_x vs flip_y: 127.1°, flip_y vs flip_z: 100.2°, flip_x vs flip_z: 132.7°

### Layer 2 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.116 | 0.381 | 0.372 | 0.130 | 0.488 | 0.587 |
| `reflections` | 0.136 | 0.361 | 0.380 | 0.123 | 0.516 | 0.600 |

- Layer 2 `v_by_token` `bivector_rot_inverse` (head 0, norm=0.521): rot_x+ vs rot_x-: 110.0°, rot_y+ vs rot_y-: 139.1°, rot_z+ vs rot_z-: 81.7°
- Layer 2 `v_by_token` `bivector_rot_orthogonal` (head 5, norm=0.515): rot_x+ vs rot_y+: 143.3°, rot_y+ vs rot_z+: 95.3°, rot_x+ vs rot_z+: 121.4°
- Layer 2 `v_by_token` `vector_flip_orthogonal` (head 2, norm=0.466): flip_x vs flip_y: 105.0°, flip_y vs flip_z: 126.5°, flip_x vs flip_z: 128.5°

# Internal Probe: `dense-geoglu-silu`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.420`, energy-weighted `0.417` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.137 | 0.374 | 0.366 | 0.123 | 0.502 | 0.570 |
| `v` | 0.117 | 0.369 | 0.375 | 0.139 | 0.492 | 0.585 |
| `product` | 0.127 | 0.376 | 0.372 | 0.124 | 0.500 | 0.653 |
| `residual` | 0.117 | 0.399 | 0.350 | 0.134 | 0.467 | 0.589 |

### Layer 0 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.117 | 0.341 | 0.430 | 0.112 | 0.547 | 0.528 |
| `reflections` | 0.192 | 0.445 | 0.267 | 0.096 | 0.459 | 0.553 |

- Layer 0 `u_by_token` `bivector_rot_inverse` (head 19, norm=0.365): rot_x+ vs rot_x-: 23.9°, rot_y+ vs rot_y-: 3.4°, rot_z+ vs rot_z-: 121.3°
- Layer 0 `u_by_token` `bivector_rot_orthogonal` (head 9, norm=0.435): rot_x+ vs rot_y+: 164.1°, rot_y+ vs rot_z+: 162.7°, rot_x+ vs rot_z+: 33.2°
- Layer 0 `u_by_token` `vector_flip_orthogonal` (head 5, norm=0.407): flip_x vs flip_y: 128.3°, flip_y vs flip_z: 79.0°, flip_x vs flip_z: 152.7°

### Layer 0 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.116 | 0.385 | 0.383 | 0.116 | 0.499 | 0.601 |
| `reflections` | 0.137 | 0.346 | 0.370 | 0.147 | 0.507 | 0.586 |

- Layer 0 `v_by_token` `bivector_rot_inverse` (head 19, norm=0.842): rot_x+ vs rot_x-: 84.9°, rot_y+ vs rot_y-: 54.4°, rot_z+ vs rot_z-: 173.5°
- Layer 0 `v_by_token` `bivector_rot_orthogonal` (head 16, norm=0.810): rot_x+ vs rot_y+: 170.5°, rot_y+ vs rot_z+: 52.8°, rot_x+ vs rot_z+: 136.6°
- Layer 0 `v_by_token` `vector_flip_orthogonal` (head 12, norm=0.623): flip_x vs flip_y: 106.3°, flip_y vs flip_z: 127.7°, flip_x vs flip_z: 126.0°

## Layer 1 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.434`, energy-weighted `0.431` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.121 | 0.384 | 0.362 | 0.133 | 0.483 | 0.558 |
| `v` | 0.128 | 0.371 | 0.386 | 0.115 | 0.513 | 0.583 |
| `product` | 0.125 | 0.379 | 0.375 | 0.122 | 0.499 | 0.643 |
| `residual` | 0.116 | 0.378 | 0.369 | 0.137 | 0.485 | 0.588 |

### Layer 1 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.099 | 0.406 | 0.357 | 0.139 | 0.455 | 0.543 |
| `reflections` | 0.149 | 0.377 | 0.332 | 0.142 | 0.481 | 0.549 |

- Layer 1 `u_by_token` `bivector_rot_inverse` (head 11, norm=0.348): rot_x+ vs rot_x-: 141.6°, rot_y+ vs rot_y-: 44.2°, rot_z+ vs rot_z-: 82.4°
- Layer 1 `u_by_token` `bivector_rot_orthogonal` (head 11, norm=0.402): rot_x+ vs rot_y+: 65.9°, rot_y+ vs rot_z+: 152.3°, rot_x+ vs rot_z+: 141.8°
- Layer 1 `u_by_token` `vector_flip_orthogonal` (head 3, norm=0.282): flip_x vs flip_y: 117.8°, flip_y vs flip_z: 142.6°, flip_x vs flip_z: 99.6°

### Layer 1 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.142 | 0.352 | 0.382 | 0.124 | 0.524 | 0.579 |
| `reflections` | 0.116 | 0.383 | 0.370 | 0.131 | 0.485 | 0.607 |

- Layer 1 `v_by_token` `bivector_rot_inverse` (head 19, norm=0.528): rot_x+ vs rot_x-: 146.5°, rot_y+ vs rot_y-: 125.4°, rot_z+ vs rot_z-: 41.1°
- Layer 1 `v_by_token` `bivector_rot_orthogonal` (head 16, norm=0.546): rot_x+ vs rot_y+: 38.5°, rot_y+ vs rot_z+: 150.5°, rot_x+ vs rot_z+: 171.0°
- Layer 1 `v_by_token` `vector_flip_orthogonal` (head 10, norm=0.557): flip_x vs flip_y: 79.3°, flip_y vs flip_z: 154.0°, flip_x vs flip_z: 126.7°

## Layer 2 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.422`, energy-weighted `0.417` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.139 | 0.363 | 0.365 | 0.133 | 0.504 | 0.537 |
| `v` | 0.117 | 0.370 | 0.387 | 0.125 | 0.505 | 0.590 |
| `product` | 0.121 | 0.375 | 0.374 | 0.130 | 0.495 | 0.646 |
| `residual` | 0.113 | 0.372 | 0.377 | 0.138 | 0.490 | 0.595 |

### Layer 2 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.160 | 0.348 | 0.329 | 0.163 | 0.488 | 0.550 |
| `reflections` | 0.203 | 0.378 | 0.285 | 0.134 | 0.488 | 0.548 |

- Layer 2 `u_by_token` `bivector_rot_inverse` (head 11, norm=0.353): rot_x+ vs rot_x-: 105.1°, rot_y+ vs rot_y-: 143.8°, rot_z+ vs rot_z-: 31.1°
- Layer 2 `u_by_token` `bivector_rot_orthogonal` (head 18, norm=0.282): rot_x+ vs rot_y+: 146.5°, rot_y+ vs rot_z+: 144.2°, rot_x+ vs rot_z+: 69.3°
- Layer 2 `u_by_token` `vector_flip_orthogonal` (head 15, norm=0.328): flip_x vs flip_y: 155.6°, flip_y vs flip_z: 172.7°, flip_x vs flip_z: 31.7°

### Layer 2 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.105 | 0.380 | 0.389 | 0.126 | 0.494 | 0.601 |
| `reflections` | 0.146 | 0.368 | 0.363 | 0.123 | 0.509 | 0.617 |

- Layer 2 `v_by_token` `bivector_rot_inverse` (head 16, norm=0.616): rot_x+ vs rot_x-: 151.4°, rot_y+ vs rot_y-: 144.9°, rot_z+ vs rot_z-: 126.2°
- Layer 2 `v_by_token` `bivector_rot_orthogonal` (head 14, norm=0.634): rot_x+ vs rot_y+: 142.8°, rot_y+ vs rot_z+: 146.8°, rot_x+ vs rot_z+: 70.4°
- Layer 2 `v_by_token` `vector_flip_orthogonal` (head 1, norm=0.498): flip_x vs flip_y: 136.1°, flip_y vs flip_z: 132.0°, flip_x vs flip_z: 91.9°

# Internal Probe: `dense-sandwich`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.458`, energy-weighted `0.462` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.128 | 0.364 | 0.390 | 0.118 | 0.517 | 0.587 |
| `v` | 0.090 | 0.400 | 0.433 | 0.077 | 0.523 | 0.585 |
| `product` | 0.168 | 0.334 | 0.340 | 0.158 | 0.508 | 0.669 |
| `residual` | 0.114 | 0.380 | 0.366 | 0.140 | 0.480 | 0.584 |

### Layer 0 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.115 | 0.345 | 0.433 | 0.106 | 0.548 | 0.582 |
| `reflections` | 0.147 | 0.364 | 0.374 | 0.115 | 0.521 | 0.587 |

- Layer 0 `u_by_token` `bivector_rot_inverse` (head 18, norm=0.626): rot_x+ vs rot_x-: 47.5°, rot_y+ vs rot_y-: 139.8°, rot_z+ vs rot_z-: 57.5°
- Layer 0 `u_by_token` `bivector_rot_orthogonal` (head 20, norm=0.567): rot_x+ vs rot_y+: 162.3°, rot_y+ vs rot_z+: 172.7°, rot_x+ vs rot_z+: 25.0°
- Layer 0 `u_by_token` `vector_flip_orthogonal` (head 11, norm=0.643): flip_x vs flip_y: 138.8°, flip_y vs flip_z: 145.8°, flip_x vs flip_z: 75.4°

### Layer 0 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.077 | 0.391 | 0.468 | 0.064 | 0.545 | 0.584 |
| `reflections` | 0.067 | 0.387 | 0.474 | 0.071 | 0.541 | 0.572 |

- Layer 0 `v_by_token` `bivector_rot_inverse` (head 6, norm=0.531): rot_x+ vs rot_x-: 26.7°, rot_y+ vs rot_y-: 74.0°, rot_z+ vs rot_z-: 28.3°
- Layer 0 `v_by_token` `bivector_rot_orthogonal` (head 9, norm=0.723): rot_x+ vs rot_y+: 103.4°, rot_y+ vs rot_z+: 124.6°, rot_x+ vs rot_z+: 132.0°
- Layer 0 `v_by_token` `vector_flip_orthogonal` (head 10, norm=0.447): flip_x vs flip_y: 135.2°, flip_y vs flip_z: 96.3°, flip_x vs flip_z: 128.5°

## Layer 1 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.453`, energy-weighted `0.455` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.128 | 0.357 | 0.399 | 0.116 | 0.526 | 0.580 |
| `v` | 0.085 | 0.429 | 0.410 | 0.076 | 0.495 | 0.580 |
| `product` | 0.166 | 0.352 | 0.332 | 0.151 | 0.497 | 0.663 |
| `residual` | 0.124 | 0.370 | 0.369 | 0.138 | 0.492 | 0.587 |

### Layer 1 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.140 | 0.352 | 0.403 | 0.105 | 0.543 | 0.562 |
| `reflections` | 0.113 | 0.381 | 0.376 | 0.130 | 0.489 | 0.575 |

- Layer 1 `u_by_token` `bivector_rot_inverse` (head 8, norm=0.372): rot_x+ vs rot_x-: 114.1°, rot_y+ vs rot_y-: 84.2°, rot_z+ vs rot_z-: 36.7°
- Layer 1 `u_by_token` `bivector_rot_orthogonal` (head 5, norm=0.362): rot_x+ vs rot_y+: 93.3°, rot_y+ vs rot_z+: 135.7°, rot_x+ vs rot_z+: 131.0°
- Layer 1 `u_by_token` `vector_flip_orthogonal` (head 2, norm=0.315): flip_x vs flip_y: 159.2°, flip_y vs flip_z: 82.1°, flip_x vs flip_z: 118.7°

### Layer 1 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.070 | 0.474 | 0.394 | 0.061 | 0.464 | 0.539 |
| `reflections` | 0.062 | 0.436 | 0.435 | 0.066 | 0.498 | 0.595 |

- Layer 1 `v_by_token` `bivector_rot_inverse` (head 15, norm=0.387): rot_x+ vs rot_x-: 129.1°, rot_y+ vs rot_y-: 31.7°, rot_z+ vs rot_z-: 109.4°
- Layer 1 `v_by_token` `bivector_rot_orthogonal` (head 17, norm=0.444): rot_x+ vs rot_y+: 48.6°, rot_y+ vs rot_z+: 167.6°, rot_x+ vs rot_z+: 143.8°
- Layer 1 `v_by_token` `vector_flip_orthogonal` (head 14, norm=0.351): flip_x vs flip_y: 65.5°, flip_y vs flip_z: 137.7°, flip_x vs flip_z: 156.8°

## Layer 2 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.446`, energy-weighted `0.448` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.136 | 0.354 | 0.391 | 0.119 | 0.527 | 0.584 |
| `v` | 0.089 | 0.400 | 0.426 | 0.086 | 0.515 | 0.583 |
| `product` | 0.165 | 0.325 | 0.342 | 0.168 | 0.507 | 0.669 |
| `residual` | 0.120 | 0.382 | 0.362 | 0.136 | 0.482 | 0.589 |

### Layer 2 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.145 | 0.360 | 0.353 | 0.142 | 0.498 | 0.581 |
| `reflections` | 0.160 | 0.328 | 0.434 | 0.078 | 0.594 | 0.593 |

- Layer 2 `u_by_token` `bivector_rot_inverse` (head 20, norm=0.376): rot_x+ vs rot_x-: 30.6°, rot_y+ vs rot_y-: 89.4°, rot_z+ vs rot_z-: 20.4°
- Layer 2 `u_by_token` `bivector_rot_orthogonal` (head 20, norm=0.370): rot_x+ vs rot_y+: 150.6°, rot_y+ vs rot_z+: 90.3°, rot_x+ vs rot_z+: 119.2°
- Layer 2 `u_by_token` `vector_flip_orthogonal` (head 14, norm=0.245): flip_x vs flip_y: 99.2°, flip_y vs flip_z: 150.5°, flip_x vs flip_z: 110.2°

### Layer 2 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.066 | 0.402 | 0.448 | 0.084 | 0.513 | 0.587 |
| `reflections` | 0.099 | 0.363 | 0.491 | 0.048 | 0.590 | 0.542 |

- Layer 2 `v_by_token` `bivector_rot_inverse` (head 17, norm=0.677): rot_x+ vs rot_x-: 109.1°, rot_y+ vs rot_y-: 70.4°, rot_z+ vs rot_z-: 77.9°
- Layer 2 `v_by_token` `bivector_rot_orthogonal` (head 17, norm=0.596): rot_x+ vs rot_y+: 59.7°, rot_y+ vs rot_z+: 135.2°, rot_x+ vs rot_z+: 165.1°
- Layer 2 `v_by_token` `vector_flip_orthogonal` (head 0, norm=0.448): flip_x vs flip_y: 81.5°, flip_y vs flip_z: 138.0°, flip_x vs flip_z: 140.5°

# Internal Probe: `clifford-bladegelu`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`CliffordLinearFFN`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pre_act` | 0.125 | 0.370 | 0.374 | 0.131 | 0.499 | 0.596 |
| `post_act` | 0.125 | 0.371 | 0.373 | 0.131 | 0.498 | 0.566 |
| `residual` | 0.128 | 0.381 | 0.377 | 0.115 | 0.505 | 0.592 |

## Layer 1 (`CliffordLinearFFN`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pre_act` | 0.128 | 0.372 | 0.373 | 0.128 | 0.500 | 0.597 |
| `post_act` | 0.123 | 0.378 | 0.375 | 0.124 | 0.499 | 0.570 |
| `residual` | 0.126 | 0.379 | 0.367 | 0.128 | 0.493 | 0.585 |

## Layer 2 (`CliffordLinearFFN`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pre_act` | 0.125 | 0.379 | 0.370 | 0.126 | 0.495 | 0.595 |
| `post_act` | 0.128 | 0.373 | 0.372 | 0.127 | 0.500 | 0.553 |
| `residual` | 0.132 | 0.386 | 0.368 | 0.115 | 0.500 | 0.594 |

# Internal Probe: `scrambled-bladegelu`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`CliffordLinearFFN`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pre_act` | 0.121 | 0.370 | 0.383 | 0.126 | 0.504 | 0.589 |
| `post_act` | 0.120 | 0.372 | 0.378 | 0.130 | 0.497 | 0.578 |
| `residual` | 0.104 | 0.369 | 0.398 | 0.129 | 0.502 | 0.578 |

## Layer 1 (`CliffordLinearFFN`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pre_act` | 0.129 | 0.370 | 0.376 | 0.125 | 0.505 | 0.586 |
| `post_act` | 0.120 | 0.380 | 0.380 | 0.120 | 0.500 | 0.554 |
| `residual` | 0.103 | 0.427 | 0.358 | 0.112 | 0.461 | 0.585 |

## Layer 2 (`CliffordLinearFFN`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pre_act` | 0.126 | 0.378 | 0.370 | 0.126 | 0.496 | 0.586 |
| `post_act` | 0.123 | 0.380 | 0.372 | 0.125 | 0.495 | 0.528 |
| `residual` | 0.110 | 0.378 | 0.397 | 0.115 | 0.507 | 0.589 |

