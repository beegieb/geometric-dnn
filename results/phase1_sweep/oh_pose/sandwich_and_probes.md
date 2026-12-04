# Internal Probe: `dense-geoglu` (`oh_pose`, n=3, s=1)

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.425`, energy-weighted `0.424` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.115 | 0.377 | 0.386 | 0.122 | 0.501 | 0.637 |
| `v` | 0.133 | 0.359 | 0.388 | 0.120 | 0.521 | 0.634 |
| `product` | 0.118 | 0.364 | 0.384 | 0.134 | 0.502 | 0.688 |
| `residual` | 0.107 | 0.349 | 0.419 | 0.124 | 0.527 | 0.576 |

### Layer 0 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.129 | 0.374 | 0.370 | 0.127 | 0.499 | 0.656 |
| `reflections` | 0.145 | 0.403 | 0.327 | 0.126 | 0.471 | 0.634 |

- Layer 0 `u_by_token` `bivector_rot_inverse` (head 2, norm=0.114): rot_x+ vs rot_x-: 171.2°, rot_y+ vs rot_y-: 171.1°, rot_z+ vs rot_z-: 165.5°
- Layer 0 `u_by_token` `bivector_rot_orthogonal` (head 2, norm=0.121): rot_x+ vs rot_y+: 125.3°, rot_y+ vs rot_z+: 143.3°, rot_x+ vs rot_z+: 91.4°
- Layer 0 `u_by_token` `vector_flip_orthogonal` (head 4, norm=0.115): flip_x vs flip_y: 94.0°, flip_y vs flip_z: 126.7°, flip_x vs flip_z: 139.3°

### Layer 0 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.141 | 0.361 | 0.386 | 0.113 | 0.526 | 0.654 |
| `reflections` | 0.143 | 0.369 | 0.394 | 0.094 | 0.536 | 0.645 |

- Layer 0 `v_by_token` `bivector_rot_inverse` (head 11, norm=0.095): rot_x+ vs rot_x-: 164.5°, rot_y+ vs rot_y-: 143.5°, rot_z+ vs rot_z-: 164.8°
- Layer 0 `v_by_token` `bivector_rot_orthogonal` (head 12, norm=0.083): rot_x+ vs rot_y+: 163.4°, rot_y+ vs rot_z+: 120.4°, rot_x+ vs rot_z+: 76.2°
- Layer 0 `v_by_token` `vector_flip_orthogonal` (head 11, norm=0.101): flip_x vs flip_y: 157.5°, flip_y vs flip_z: 41.5°, flip_x vs flip_z: 161.0°

## Layer 1 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.422`, energy-weighted `0.417` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.137 | 0.368 | 0.362 | 0.134 | 0.499 | 0.595 |
| `v` | 0.135 | 0.374 | 0.371 | 0.119 | 0.506 | 0.594 |
| `product` | 0.123 | 0.377 | 0.377 | 0.123 | 0.500 | 0.662 |
| `residual` | 0.106 | 0.359 | 0.403 | 0.132 | 0.509 | 0.584 |

### Layer 1 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.154 | 0.363 | 0.341 | 0.142 | 0.494 | 0.609 |
| `reflections` | 0.150 | 0.329 | 0.381 | 0.140 | 0.531 | 0.611 |

- Layer 1 `u_by_token` `bivector_rot_inverse` (head 9, norm=0.063): rot_x+ vs rot_x-: 107.9°, rot_y+ vs rot_y-: 154.6°, rot_z+ vs rot_z-: 160.1°
- Layer 1 `u_by_token` `bivector_rot_orthogonal` (head 10, norm=0.073): rot_x+ vs rot_y+: 132.7°, rot_y+ vs rot_z+: 119.6°, rot_x+ vs rot_z+: 107.7°
- Layer 1 `u_by_token` `vector_flip_orthogonal` (head 14, norm=0.067): flip_x vs flip_y: 64.4°, flip_y vs flip_z: 139.3°, flip_x vs flip_z: 156.3°

### Layer 1 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.131 | 0.415 | 0.333 | 0.122 | 0.464 | 0.586 |
| `reflections` | 0.131 | 0.395 | 0.386 | 0.087 | 0.517 | 0.602 |

- Layer 1 `v_by_token` `bivector_rot_inverse` (head 11, norm=0.069): rot_x+ vs rot_x-: 36.0°, rot_y+ vs rot_y-: 22.1°, rot_z+ vs rot_z-: 22.4°
- Layer 1 `v_by_token` `bivector_rot_orthogonal` (head 14, norm=0.070): rot_x+ vs rot_y+: 88.4°, rot_y+ vs rot_z+: 137.5°, rot_x+ vs rot_z+: 134.1°
- Layer 1 `v_by_token` `vector_flip_orthogonal` (head 2, norm=0.073): flip_x vs flip_y: 153.3°, flip_y vs flip_z: 54.9°, flip_x vs flip_z: 151.7°

## Layer 2 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.428`, energy-weighted `0.425` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.134 | 0.374 | 0.382 | 0.109 | 0.516 | 0.598 |
| `v` | 0.128 | 0.370 | 0.375 | 0.127 | 0.503 | 0.591 |
| `product` | 0.122 | 0.375 | 0.381 | 0.121 | 0.504 | 0.665 |
| `residual` | 0.097 | 0.373 | 0.349 | 0.181 | 0.446 | 0.516 |

### Layer 2 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.149 | 0.359 | 0.394 | 0.097 | 0.544 | 0.597 |
| `reflections` | 0.164 | 0.367 | 0.338 | 0.131 | 0.502 | 0.597 |

- Layer 2 `u_by_token` `bivector_rot_inverse` (head 10, norm=0.095): rot_x+ vs rot_x-: 140.3°, rot_y+ vs rot_y-: 127.3°, rot_z+ vs rot_z-: 110.5°
- Layer 2 `u_by_token` `bivector_rot_orthogonal` (head 13, norm=0.081): rot_x+ vs rot_y+: 128.9°, rot_y+ vs rot_z+: 166.5°, rot_x+ vs rot_z+: 64.6°
- Layer 2 `u_by_token` `vector_flip_orthogonal` (head 10, norm=0.101): flip_x vs flip_y: 159.9°, flip_y vs flip_z: 162.1°, flip_x vs flip_z: 37.9°

### Layer 2 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.172 | 0.350 | 0.347 | 0.131 | 0.520 | 0.588 |
| `reflections` | 0.140 | 0.368 | 0.383 | 0.109 | 0.523 | 0.611 |

- Layer 2 `v_by_token` `bivector_rot_inverse` (head 14, norm=0.103): rot_x+ vs rot_x-: 111.3°, rot_y+ vs rot_y-: 138.4°, rot_z+ vs rot_z-: 127.2°
- Layer 2 `v_by_token` `bivector_rot_orthogonal` (head 13, norm=0.097): rot_x+ vs rot_y+: 113.6°, rot_y+ vs rot_z+: 133.9°, rot_x+ vs rot_z+: 112.5°
- Layer 2 `v_by_token` `vector_flip_orthogonal` (head 20, norm=0.103): flip_x vs flip_y: 41.8°, flip_y vs flip_z: 168.8°, flip_x vs flip_z: 149.4°

# Internal Probe: `dense-geoglu-silu` (`oh_pose`, n=3, s=1)

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.423`, energy-weighted `0.427` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.134 | 0.379 | 0.367 | 0.120 | 0.501 | 0.602 |
| `v` | 0.123 | 0.386 | 0.358 | 0.133 | 0.481 | 0.622 |
| `product` | 0.122 | 0.382 | 0.369 | 0.127 | 0.491 | 0.676 |
| `residual` | 0.106 | 0.357 | 0.391 | 0.145 | 0.498 | 0.591 |

### Layer 0 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.169 | 0.369 | 0.360 | 0.101 | 0.530 | 0.592 |
| `reflections` | 0.175 | 0.351 | 0.349 | 0.124 | 0.524 | 0.622 |

- Layer 0 `u_by_token` `bivector_rot_inverse` (head 19, norm=0.087): rot_x+ vs rot_x-: 83.6°, rot_y+ vs rot_y-: 98.4°, rot_z+ vs rot_z-: 144.8°
- Layer 0 `u_by_token` `bivector_rot_orthogonal` (head 19, norm=0.122): rot_x+ vs rot_y+: 70.4°, rot_y+ vs rot_z+: 151.1°, rot_x+ vs rot_z+: 138.5°
- Layer 0 `u_by_token` `vector_flip_orthogonal` (head 13, norm=0.083): flip_x vs flip_y: 155.4°, flip_y vs flip_z: 59.3°, flip_x vs flip_z: 145.3°

### Layer 0 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.111 | 0.402 | 0.357 | 0.130 | 0.468 | 0.634 |
| `reflections` | 0.157 | 0.368 | 0.318 | 0.157 | 0.474 | 0.616 |

- Layer 0 `v_by_token` `bivector_rot_inverse` (head 10, norm=0.198): rot_x+ vs rot_x-: 149.5°, rot_y+ vs rot_y-: 165.7°, rot_z+ vs rot_z-: 134.7°
- Layer 0 `v_by_token` `bivector_rot_orthogonal` (head 10, norm=0.166): rot_x+ vs rot_y+: 107.4°, rot_y+ vs rot_z+: 135.4°, rot_x+ vs rot_z+: 117.2°
- Layer 0 `v_by_token` `vector_flip_orthogonal` (head 12, norm=0.161): flip_x vs flip_y: 107.3°, flip_y vs flip_z: 115.2°, flip_x vs flip_z: 137.5°

## Layer 1 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.438`, energy-weighted `0.444` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.114 | 0.372 | 0.389 | 0.125 | 0.502 | 0.584 |
| `v` | 0.131 | 0.373 | 0.384 | 0.113 | 0.514 | 0.607 |
| `product` | 0.121 | 0.377 | 0.383 | 0.119 | 0.504 | 0.664 |
| `residual` | 0.102 | 0.351 | 0.403 | 0.143 | 0.506 | 0.582 |

### Layer 1 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.101 | 0.379 | 0.387 | 0.133 | 0.489 | 0.565 |
| `reflections` | 0.103 | 0.377 | 0.393 | 0.128 | 0.496 | 0.591 |

- Layer 1 `u_by_token` `bivector_rot_inverse` (head 16, norm=0.099): rot_x+ vs rot_x-: 12.3°, rot_y+ vs rot_y-: 24.7°, rot_z+ vs rot_z-: 28.1°
- Layer 1 `u_by_token` `bivector_rot_orthogonal` (head 16, norm=0.095): rot_x+ vs rot_y+: 162.9°, rot_y+ vs rot_z+: 36.2°, rot_x+ vs rot_z+: 160.9°
- Layer 1 `u_by_token` `vector_flip_orthogonal` (head 2, norm=0.089): flip_x vs flip_y: 70.5°, flip_y vs flip_z: 141.6°, flip_x vs flip_z: 147.9°

### Layer 1 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.123 | 0.354 | 0.398 | 0.126 | 0.520 | 0.622 |
| `reflections` | 0.127 | 0.419 | 0.366 | 0.088 | 0.493 | 0.647 |

- Layer 1 `v_by_token` `bivector_rot_inverse` (head 11, norm=0.168): rot_x+ vs rot_x-: 18.9°, rot_y+ vs rot_y-: 18.4°, rot_z+ vs rot_z-: 31.5°
- Layer 1 `v_by_token` `bivector_rot_orthogonal` (head 11, norm=0.186): rot_x+ vs rot_y+: 108.9°, rot_y+ vs rot_z+: 136.5°, rot_x+ vs rot_z+: 114.6°
- Layer 1 `v_by_token` `vector_flip_orthogonal` (head 20, norm=0.289): flip_x vs flip_y: 33.8°, flip_y vs flip_z: 154.2°, flip_x vs flip_z: 172.0°

## Layer 2 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.425`, energy-weighted `0.421` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.110 | 0.375 | 0.368 | 0.147 | 0.478 | 0.568 |
| `v` | 0.114 | 0.384 | 0.373 | 0.128 | 0.487 | 0.599 |
| `product` | 0.120 | 0.373 | 0.374 | 0.133 | 0.494 | 0.655 |
| `residual` | 0.117 | 0.332 | 0.310 | 0.241 | 0.427 | 0.530 |

### Layer 2 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.110 | 0.334 | 0.363 | 0.194 | 0.473 | 0.550 |
| `reflections` | 0.104 | 0.430 | 0.341 | 0.126 | 0.444 | 0.606 |

- Layer 2 `u_by_token` `bivector_rot_inverse` (head 19, norm=0.145): rot_x+ vs rot_x-: 144.8°, rot_y+ vs rot_y-: 154.9°, rot_z+ vs rot_z-: 50.8°
- Layer 2 `u_by_token` `bivector_rot_orthogonal` (head 19, norm=0.171): rot_x+ vs rot_y+: 150.3°, rot_y+ vs rot_z+: 154.1°, rot_x+ vs rot_z+: 55.6°
- Layer 2 `u_by_token` `vector_flip_orthogonal` (head 1, norm=0.169): flip_x vs flip_y: 89.2°, flip_y vs flip_z: 160.2°, flip_x vs flip_z: 110.6°

### Layer 2 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.103 | 0.359 | 0.404 | 0.134 | 0.507 | 0.588 |
| `reflections` | 0.125 | 0.393 | 0.358 | 0.124 | 0.483 | 0.608 |

- Layer 2 `v_by_token` `bivector_rot_inverse` (head 20, norm=0.213): rot_x+ vs rot_x-: 155.0°, rot_y+ vs rot_y-: 102.0°, rot_z+ vs rot_z-: 144.5°
- Layer 2 `v_by_token` `bivector_rot_orthogonal` (head 20, norm=0.190): rot_x+ vs rot_y+: 101.8°, rot_y+ vs rot_z+: 141.0°, rot_x+ vs rot_z+: 117.2°
- Layer 2 `v_by_token` `vector_flip_orthogonal` (head 6, norm=0.265): flip_x vs flip_y: 70.1°, flip_y vs flip_z: 120.8°, flip_x vs flip_z: 169.1°

# Internal Probe: `dense-sandwich` (`oh_pose`, n=3, s=1)

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.459`, energy-weighted `0.462` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.144 | 0.330 | 0.408 | 0.118 | 0.552 | 0.564 |
| `v` | 0.065 | 0.479 | 0.396 | 0.060 | 0.461 | 0.576 |
| `product` | 0.159 | 0.381 | 0.323 | 0.137 | 0.481 | 0.663 |
| `residual` | 0.126 | 0.364 | 0.378 | 0.132 | 0.504 | 0.581 |

### Layer 0 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.136 | 0.320 | 0.433 | 0.112 | 0.568 | 0.538 |
| `reflections` | 0.181 | 0.308 | 0.402 | 0.109 | 0.582 | 0.573 |

- Layer 0 `u_by_token` `bivector_rot_inverse` (head 3, norm=0.085): rot_x+ vs rot_x-: 162.4°, rot_y+ vs rot_y-: 168.0°, rot_z+ vs rot_z-: 49.1°
- Layer 0 `u_by_token` `bivector_rot_orthogonal` (head 14, norm=0.087): rot_x+ vs rot_y+: 79.1°, rot_y+ vs rot_z+: 144.0°, rot_x+ vs rot_z+: 136.9°
- Layer 0 `u_by_token` `vector_flip_orthogonal` (head 20, norm=0.080): flip_x vs flip_y: 127.7°, flip_y vs flip_z: 122.0°, flip_x vs flip_z: 110.2°

### Layer 0 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.042 | 0.476 | 0.445 | 0.038 | 0.486 | 0.563 |
| `reflections` | 0.030 | 0.611 | 0.332 | 0.028 | 0.362 | 0.535 |

- Layer 0 `v_by_token` `bivector_rot_inverse` (head 19, norm=0.118): rot_x+ vs rot_x-: 5.1°, rot_y+ vs rot_y-: 3.5°, rot_z+ vs rot_z-: 17.5°
- Layer 0 `v_by_token` `bivector_rot_orthogonal` (head 19, norm=0.104): rot_x+ vs rot_y+: 133.7°, rot_y+ vs rot_z+: 101.7°, rot_x+ vs rot_z+: 124.6°
- Layer 0 `v_by_token` `vector_flip_orthogonal` (head 14, norm=0.112): flip_x vs flip_y: 104.0°, flip_y vs flip_z: 119.0°, flip_x vs flip_z: 137.0°

## Layer 1 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.471`, energy-weighted `0.479` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.117 | 0.391 | 0.376 | 0.117 | 0.493 | 0.584 |
| `v` | 0.056 | 0.447 | 0.438 | 0.059 | 0.493 | 0.567 |
| `product` | 0.150 | 0.355 | 0.344 | 0.151 | 0.494 | 0.662 |
| `residual` | 0.137 | 0.356 | 0.379 | 0.128 | 0.516 | 0.590 |

### Layer 1 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.122 | 0.423 | 0.357 | 0.099 | 0.478 | 0.594 |
| `reflections` | 0.147 | 0.383 | 0.374 | 0.096 | 0.521 | 0.591 |

- Layer 1 `u_by_token` `bivector_rot_inverse` (head 9, norm=0.048): rot_x+ vs rot_x-: 27.1°, rot_y+ vs rot_y-: 3.9°, rot_z+ vs rot_z-: 71.1°
- Layer 1 `u_by_token` `bivector_rot_orthogonal` (head 9, norm=0.045): rot_x+ vs rot_y+: 133.6°, rot_y+ vs rot_z+: 128.4°, rot_x+ vs rot_z+: 98.0°
- Layer 1 `u_by_token` `vector_flip_orthogonal` (head 10, norm=0.033): flip_x vs flip_y: 103.9°, flip_y vs flip_z: 137.6°, flip_x vs flip_z: 118.5°

### Layer 1 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.026 | 0.509 | 0.430 | 0.035 | 0.456 | 0.532 |
| `reflections` | 0.043 | 0.559 | 0.369 | 0.029 | 0.411 | 0.526 |

- Layer 1 `v_by_token` `bivector_rot_inverse` (head 17, norm=0.054): rot_x+ vs rot_x-: 0.8°, rot_y+ vs rot_y-: 6.8°, rot_z+ vs rot_z-: 2.9°
- Layer 1 `v_by_token` `bivector_rot_orthogonal` (head 6, norm=0.049): rot_x+ vs rot_y+: 152.9°, rot_y+ vs rot_z+: 45.0°, rot_x+ vs rot_z+: 162.1°
- Layer 1 `v_by_token` `vector_flip_orthogonal` (head 2, norm=0.050): flip_x vs flip_y: 136.1°, flip_y vs flip_z: 80.4°, flip_x vs flip_z: 143.4°

## Layer 2 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.443`, energy-weighted `0.444` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.123 | 0.379 | 0.370 | 0.129 | 0.493 | 0.585 |
| `v` | 0.095 | 0.404 | 0.412 | 0.089 | 0.507 | 0.579 |
| `product` | 0.171 | 0.324 | 0.332 | 0.173 | 0.503 | 0.671 |
| `residual` | 0.129 | 0.360 | 0.371 | 0.141 | 0.500 | 0.570 |

### Layer 2 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.105 | 0.421 | 0.373 | 0.101 | 0.478 | 0.570 |
| `reflections` | 0.125 | 0.396 | 0.347 | 0.133 | 0.472 | 0.577 |

- Layer 2 `u_by_token` `bivector_rot_inverse` (head 12, norm=0.079): rot_x+ vs rot_x-: 35.9°, rot_y+ vs rot_y-: 37.0°, rot_z+ vs rot_z-: 141.5°
- Layer 2 `u_by_token` `bivector_rot_orthogonal` (head 2, norm=0.085): rot_x+ vs rot_y+: 116.3°, rot_y+ vs rot_z+: 130.7°, rot_x+ vs rot_z+: 113.0°
- Layer 2 `u_by_token` `vector_flip_orthogonal` (head 7, norm=0.082): flip_x vs flip_y: 124.2°, flip_y vs flip_z: 128.5°, flip_x vs flip_z: 107.3°

### Layer 2 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.092 | 0.365 | 0.475 | 0.068 | 0.567 | 0.571 |
| `reflections` | 0.078 | 0.474 | 0.381 | 0.067 | 0.459 | 0.589 |

- Layer 2 `v_by_token` `bivector_rot_inverse` (head 8, norm=0.173): rot_x+ vs rot_x-: 14.8°, rot_y+ vs rot_y-: 16.4°, rot_z+ vs rot_z-: 23.3°
- Layer 2 `v_by_token` `bivector_rot_orthogonal` (head 8, norm=0.177): rot_x+ vs rot_y+: 144.4°, rot_y+ vs rot_z+: 80.1°, rot_x+ vs rot_z+: 135.5°
- Layer 2 `v_by_token` `vector_flip_orthogonal` (head 4, norm=0.106): flip_x vs flip_y: 74.9°, flip_y vs flip_z: 135.6°, flip_x vs flip_z: 149.6°

# Internal Probe: `scrambled-geoglu` (`oh_pose`, n=3, s=1)

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.424`, energy-weighted `0.421` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.140 | 0.387 | 0.351 | 0.122 | 0.491 | 0.594 |
| `v` | 0.124 | 0.376 | 0.367 | 0.132 | 0.491 | 0.595 |
| `product` | 0.118 | 0.377 | 0.377 | 0.129 | 0.495 | 0.610 |
| `residual` | 0.117 | 0.337 | 0.412 | 0.134 | 0.529 | 0.582 |

### Layer 0 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.132 | 0.355 | 0.355 | 0.157 | 0.487 | 0.610 |
| `reflections` | 0.142 | 0.377 | 0.341 | 0.140 | 0.483 | 0.584 |

- Layer 0 `u_by_token` `bivector_rot_inverse` (head 11, norm=0.103): rot_x+ vs rot_x-: 31.9°, rot_y+ vs rot_y-: 16.7°, rot_z+ vs rot_z-: 6.0°
- Layer 0 `u_by_token` `bivector_rot_orthogonal` (head 11, norm=0.101): rot_x+ vs rot_y+: 145.8°, rot_y+ vs rot_z+: 80.0°, rot_x+ vs rot_z+: 134.2°
- Layer 0 `u_by_token` `vector_flip_orthogonal` (head 1, norm=0.083): flip_x vs flip_y: 106.1°, flip_y vs flip_z: 105.7°, flip_x vs flip_z: 148.2°

### Layer 0 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.160 | 0.385 | 0.317 | 0.138 | 0.477 | 0.611 |
| `reflections` | 0.123 | 0.395 | 0.346 | 0.136 | 0.469 | 0.624 |

- Layer 0 `v_by_token` `bivector_rot_inverse` (head 15, norm=0.095): rot_x+ vs rot_x-: 18.0°, rot_y+ vs rot_y-: 21.4°, rot_z+ vs rot_z-: 10.6°
- Layer 0 `v_by_token` `bivector_rot_orthogonal` (head 7, norm=0.101): rot_x+ vs rot_y+: 74.7°, rot_y+ vs rot_z+: 123.3°, rot_x+ vs rot_z+: 162.0°
- Layer 0 `v_by_token` `vector_flip_orthogonal` (head 0, norm=0.112): flip_x vs flip_y: 101.1°, flip_y vs flip_z: 153.0°, flip_x vs flip_z: 105.8°

## Layer 1 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.429`, energy-weighted `0.431` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.117 | 0.388 | 0.378 | 0.118 | 0.494 | 0.594 |
| `v` | 0.117 | 0.365 | 0.370 | 0.148 | 0.487 | 0.594 |
| `product` | 0.123 | 0.370 | 0.377 | 0.130 | 0.500 | 0.595 |
| `residual` | 0.117 | 0.336 | 0.416 | 0.131 | 0.533 | 0.582 |

### Layer 1 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.143 | 0.349 | 0.394 | 0.114 | 0.537 | 0.589 |
| `reflections` | 0.144 | 0.385 | 0.355 | 0.116 | 0.499 | 0.565 |

- Layer 1 `u_by_token` `bivector_rot_inverse` (head 3, norm=0.099): rot_x+ vs rot_x-: 29.1°, rot_y+ vs rot_y-: 7.6°, rot_z+ vs rot_z-: 42.5°
- Layer 1 `u_by_token` `bivector_rot_orthogonal` (head 3, norm=0.099): rot_x+ vs rot_y+: 160.8°, rot_y+ vs rot_z+: 88.7°, rot_x+ vs rot_z+: 110.5°
- Layer 1 `u_by_token` `vector_flip_orthogonal` (head 0, norm=0.134): flip_x vs flip_y: 123.7°, flip_y vs flip_z: 130.6°, flip_x vs flip_z: 105.7°

### Layer 1 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.121 | 0.334 | 0.369 | 0.176 | 0.490 | 0.587 |
| `reflections` | 0.087 | 0.418 | 0.329 | 0.165 | 0.417 | 0.587 |

- Layer 1 `v_by_token` `bivector_rot_inverse` (head 1, norm=0.078): rot_x+ vs rot_x-: 21.3°, rot_y+ vs rot_y-: 22.8°, rot_z+ vs rot_z-: 7.6°
- Layer 1 `v_by_token` `bivector_rot_orthogonal` (head 1, norm=0.067): rot_x+ vs rot_y+: 118.8°, rot_y+ vs rot_z+: 129.3°, rot_x+ vs rot_z+: 111.9°
- Layer 1 `v_by_token` `vector_flip_orthogonal` (head 7, norm=0.101): flip_x vs flip_y: 150.2°, flip_y vs flip_z: 120.9°, flip_x vs flip_z: 89.0°

## Layer 2 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.438`, energy-weighted `0.438` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.137 | 0.386 | 0.376 | 0.101 | 0.513 | 0.584 |
| `v` | 0.120 | 0.388 | 0.360 | 0.132 | 0.480 | 0.596 |
| `product` | 0.130 | 0.385 | 0.368 | 0.118 | 0.497 | 0.594 |
| `residual` | 0.131 | 0.272 | 0.354 | 0.243 | 0.485 | 0.523 |

### Layer 2 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.124 | 0.400 | 0.375 | 0.101 | 0.499 | 0.599 |
| `reflections` | 0.127 | 0.441 | 0.331 | 0.101 | 0.458 | 0.586 |

- Layer 2 `u_by_token` `bivector_rot_inverse` (head 11, norm=0.133): rot_x+ vs rot_x-: 166.0°, rot_y+ vs rot_y-: 116.4°, rot_z+ vs rot_z-: 136.7°
- Layer 2 `u_by_token` `bivector_rot_orthogonal` (head 2, norm=0.121): rot_x+ vs rot_y+: 134.0°, rot_y+ vs rot_z+: 71.7°, rot_x+ vs rot_z+: 154.3°
- Layer 2 `u_by_token` `vector_flip_orthogonal` (head 15, norm=0.226): flip_x vs flip_y: 149.6°, flip_y vs flip_z: 53.3°, flip_x vs flip_z: 157.1°

### Layer 2 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rotations` | 0.114 | 0.388 | 0.320 | 0.179 | 0.434 | 0.596 |
| `reflections` | 0.115 | 0.323 | 0.350 | 0.212 | 0.465 | 0.592 |

- Layer 2 `v_by_token` `bivector_rot_inverse` (head 14, norm=0.142): rot_x+ vs rot_x-: 150.8°, rot_y+ vs rot_y-: 173.2°, rot_z+ vs rot_z-: 152.8°
- Layer 2 `v_by_token` `bivector_rot_orthogonal` (head 5, norm=0.128): rot_x+ vs rot_y+: 130.6°, rot_y+ vs rot_z+: 90.0°, rot_x+ vs rot_z+: 139.4°
- Layer 2 `v_by_token` `vector_flip_orthogonal` (head 15, norm=0.118): flip_x vs flip_y: 92.6°, flip_y vs flip_z: 110.5°, flip_x vs flip_z: 156.9°

# Internal Probe: `clifford-bladegelu` (`oh_pose`, n=3, s=1)

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`CliffordLinearFFN`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pre_act` | 0.129 | 0.378 | 0.369 | 0.124 | 0.498 | 0.625 |
| `post_act` | 0.130 | 0.378 | 0.368 | 0.124 | 0.498 | 0.627 |
| `residual` | 0.139 | 0.378 | 0.360 | 0.124 | 0.499 | 0.597 |

## Layer 1 (`CliffordLinearFFN`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pre_act` | 0.125 | 0.379 | 0.377 | 0.119 | 0.502 | 0.638 |
| `post_act` | 0.125 | 0.379 | 0.377 | 0.119 | 0.502 | 0.640 |
| `residual` | 0.124 | 0.357 | 0.401 | 0.119 | 0.524 | 0.591 |

## Layer 2 (`CliffordLinearFFN`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pre_act` | 0.126 | 0.374 | 0.373 | 0.126 | 0.499 | 0.625 |
| `post_act` | 0.126 | 0.373 | 0.376 | 0.126 | 0.501 | 0.636 |
| `residual` | 0.132 | 0.373 | 0.373 | 0.122 | 0.505 | 0.576 |

# Internal Probe: `scrambled-bladegelu` (`oh_pose`, n=3, s=1)

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`CliffordLinearFFN`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pre_act` | 0.125 | 0.376 | 0.369 | 0.130 | 0.494 | 0.586 |
| `post_act` | 0.125 | 0.375 | 0.370 | 0.130 | 0.495 | 0.592 |
| `residual` | 0.126 | 0.371 | 0.365 | 0.139 | 0.491 | 0.588 |

## Layer 1 (`CliffordLinearFFN`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pre_act` | 0.129 | 0.384 | 0.360 | 0.128 | 0.489 | 0.586 |
| `post_act` | 0.127 | 0.380 | 0.363 | 0.130 | 0.490 | 0.593 |
| `residual` | 0.128 | 0.372 | 0.375 | 0.126 | 0.502 | 0.585 |

## Layer 2 (`CliffordLinearFFN`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pre_act` | 0.130 | 0.378 | 0.371 | 0.120 | 0.502 | 0.592 |
| `post_act` | 0.126 | 0.372 | 0.373 | 0.130 | 0.499 | 0.600 |
| `residual` | 0.156 | 0.349 | 0.326 | 0.169 | 0.482 | 0.575 |

