# Phase 2B: TinyStories Linguistic Clifford Probes (`Cl(3, 0)`)

# TinyStories Probe: `dense-gelu`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`DenseGELUFFN`)
- Residual grade energy: `[0.105 | 0.331 | 0.436 | 0.128]`, even `0.541`, versor res `0.572`

## Layer 1 (`DenseGELUFFN`)
- Residual grade energy: `[0.105 | 0.355 | 0.405 | 0.135]`, even `0.510`, versor res `0.574`

## Layer 2 (`DenseGELUFFN`)
- Residual grade energy: `[0.124 | 0.359 | 0.377 | 0.141]`, even `0.501`, versor res `0.577`

## Layer 3 (`DenseGELUFFN`)
- Residual grade energy: `[0.131 | 0.371 | 0.370 | 0.129]`, even `0.501`, versor res `0.585`

## Layer 4 (`DenseGELUFFN`)
- Residual grade energy: `[0.133 | 0.369 | 0.373 | 0.125]`, even `0.506`, versor res `0.585`

## Layer 5 (`DenseGELUFFN`)
- Residual grade energy: `[0.127 | 0.373 | 0.375 | 0.125]`, even `0.502`, versor res `0.585`

### Antonym 3D Angles (`dense-gelu`)
- `tok_emb` `vector_3d`: big↔small: 55.6°, happy↔sad: 65.2°, up↔down: 55.3°, in↔out: 79.2°, inside↔outside: 68.4°, over↔under: 82.0°, before↔after: 57.7°, boy↔girl: 34.9°
- `tok_emb` `bivector_axis_3d`: big↔small: 46.1°, happy↔sad: 53.7°, up↔down: 45.0°, in↔out: 71.4°, inside↔outside: 49.9°, over↔under: 55.6°, before↔after: 52.3°, boy↔girl: 40.9°

# TinyStories Probe: `dense-swiglu`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`DenseSwiGLUFFN`)
- Residual grade energy: `[0.108 | 0.388 | 0.367 | 0.136]`, even `0.476`, versor res `0.575`

## Layer 1 (`DenseSwiGLUFFN`)
- Residual grade energy: `[0.104 | 0.388 | 0.381 | 0.126]`, even `0.485`, versor res `0.560`

## Layer 2 (`DenseSwiGLUFFN`)
- Residual grade energy: `[0.104 | 0.394 | 0.375 | 0.128]`, even `0.478`, versor res `0.569`

## Layer 3 (`DenseSwiGLUFFN`)
- Residual grade energy: `[0.115 | 0.386 | 0.374 | 0.125]`, even `0.489`, versor res `0.581`

## Layer 4 (`DenseSwiGLUFFN`)
- Residual grade energy: `[0.124 | 0.377 | 0.374 | 0.126]`, even `0.498`, versor res `0.586`

## Layer 5 (`DenseSwiGLUFFN`)
- Residual grade energy: `[0.125 | 0.364 | 0.383 | 0.128]`, even `0.508`, versor res `0.587`

### Antonym 3D Angles (`dense-swiglu`)
- `tok_emb` `vector_3d`: big↔small: 56.3°, happy↔sad: 59.0°, up↔down: 53.6°, in↔out: 84.9°, inside↔outside: 65.6°, over↔under: 84.5°, before↔after: 70.8°, boy↔girl: 36.7°
- `tok_emb` `bivector_axis_3d`: big↔small: 35.1°, happy↔sad: 55.2°, up↔down: 38.9°, in↔out: 69.6°, inside↔outside: 48.1°, over↔under: 59.7°, before↔after: 56.2°, boy↔girl: 39.8°

# TinyStories Probe: `dense-geoglu`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.436`, energy-weighted `0.434` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.113 | 0.379 | 0.385 | 0.123 | 0.498 | 0.562 |
| `v` | 0.119 | 0.374 | 0.382 | 0.125 | 0.501 | 0.553 |
| `product` | 0.130 | 0.380 | 0.370 | 0.120 | 0.500 | 0.634 |
| `residual` | 0.114 | 0.412 | 0.363 | 0.111 | 0.477 | 0.563 |

### Layer 0 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.085 | 0.306 | 0.266 | 0.093 | 0.351 | 0.396 |
| `objects` | 0.060 | 0.238 | 0.204 | 0.081 | 0.265 | 0.316 |
| `motion_verbs` | 0.070 | 0.248 | 0.202 | 0.079 | 0.272 | 0.322 |
| `emotion_adj` | 0.080 | 0.272 | 0.251 | 0.097 | 0.332 | 0.382 |
| `size_color_adj` | 0.089 | 0.335 | 0.340 | 0.125 | 0.429 | 0.484 |
| `spatial_preps` | 0.093 | 0.373 | 0.326 | 0.125 | 0.419 | 0.501 |
| `negation_logic` | 0.106 | 0.367 | 0.380 | 0.147 | 0.486 | 0.518 |
| `temporal_conj` | 0.093 | 0.365 | 0.329 | 0.113 | 0.422 | 0.474 |
| `pronouns` | 0.109 | 0.394 | 0.378 | 0.119 | 0.487 | 0.531 |

### Layer 0 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.096 | 0.294 | 0.251 | 0.110 | 0.346 | 0.380 |
| `objects` | 0.065 | 0.236 | 0.201 | 0.081 | 0.266 | 0.305 |
| `motion_verbs` | 0.073 | 0.237 | 0.219 | 0.071 | 0.292 | 0.316 |
| `emotion_adj` | 0.082 | 0.282 | 0.250 | 0.086 | 0.332 | 0.376 |
| `size_color_adj` | 0.097 | 0.345 | 0.331 | 0.116 | 0.428 | 0.473 |
| `spatial_preps` | 0.109 | 0.368 | 0.324 | 0.116 | 0.433 | 0.476 |
| `negation_logic` | 0.130 | 0.389 | 0.372 | 0.109 | 0.502 | 0.527 |
| `temporal_conj` | 0.123 | 0.360 | 0.308 | 0.109 | 0.431 | 0.450 |
| `pronouns` | 0.138 | 0.394 | 0.345 | 0.123 | 0.483 | 0.494 |

## Layer 1 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.431`, energy-weighted `0.431` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.123 | 0.373 | 0.378 | 0.125 | 0.501 | 0.585 |
| `v` | 0.126 | 0.374 | 0.373 | 0.127 | 0.499 | 0.587 |
| `product` | 0.124 | 0.376 | 0.376 | 0.124 | 0.500 | 0.653 |
| `residual` | 0.109 | 0.414 | 0.372 | 0.105 | 0.481 | 0.562 |

### Layer 1 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.102 | 0.267 | 0.290 | 0.091 | 0.392 | 0.442 |
| `objects` | 0.068 | 0.232 | 0.213 | 0.071 | 0.281 | 0.335 |
| `motion_verbs` | 0.081 | 0.222 | 0.219 | 0.078 | 0.300 | 0.361 |
| `emotion_adj` | 0.090 | 0.276 | 0.255 | 0.079 | 0.345 | 0.413 |
| `size_color_adj` | 0.104 | 0.328 | 0.346 | 0.110 | 0.451 | 0.515 |
| `spatial_preps` | 0.116 | 0.344 | 0.354 | 0.102 | 0.470 | 0.537 |
| `negation_logic` | 0.104 | 0.398 | 0.370 | 0.128 | 0.474 | 0.583 |
| `temporal_conj` | 0.095 | 0.354 | 0.344 | 0.107 | 0.439 | 0.532 |
| `pronouns` | 0.126 | 0.380 | 0.376 | 0.118 | 0.503 | 0.581 |

### Layer 1 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.108 | 0.280 | 0.270 | 0.092 | 0.378 | 0.430 |
| `objects` | 0.070 | 0.215 | 0.226 | 0.072 | 0.296 | 0.341 |
| `motion_verbs` | 0.073 | 0.227 | 0.215 | 0.086 | 0.287 | 0.357 |
| `emotion_adj` | 0.088 | 0.238 | 0.275 | 0.099 | 0.363 | 0.413 |
| `size_color_adj` | 0.114 | 0.329 | 0.334 | 0.112 | 0.448 | 0.525 |
| `spatial_preps` | 0.119 | 0.327 | 0.348 | 0.123 | 0.466 | 0.531 |
| `negation_logic` | 0.118 | 0.401 | 0.358 | 0.124 | 0.476 | 0.587 |
| `temporal_conj` | 0.104 | 0.342 | 0.343 | 0.111 | 0.447 | 0.530 |
| `pronouns` | 0.117 | 0.389 | 0.373 | 0.121 | 0.490 | 0.585 |

## Layer 2 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.430`, energy-weighted `0.430` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.126 | 0.376 | 0.375 | 0.123 | 0.501 | 0.585 |
| `v` | 0.124 | 0.373 | 0.375 | 0.128 | 0.499 | 0.586 |
| `product` | 0.126 | 0.376 | 0.373 | 0.124 | 0.499 | 0.653 |
| `residual` | 0.118 | 0.401 | 0.369 | 0.112 | 0.487 | 0.579 |

### Layer 2 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.093 | 0.284 | 0.295 | 0.078 | 0.388 | 0.431 |
| `objects` | 0.086 | 0.212 | 0.215 | 0.071 | 0.301 | 0.337 |
| `motion_verbs` | 0.083 | 0.235 | 0.216 | 0.065 | 0.299 | 0.353 |
| `emotion_adj` | 0.086 | 0.280 | 0.242 | 0.092 | 0.328 | 0.402 |
| `size_color_adj` | 0.119 | 0.320 | 0.352 | 0.098 | 0.471 | 0.525 |
| `spatial_preps` | 0.122 | 0.364 | 0.325 | 0.105 | 0.447 | 0.546 |
| `negation_logic` | 0.133 | 0.396 | 0.359 | 0.112 | 0.492 | 0.588 |
| `temporal_conj` | 0.121 | 0.330 | 0.333 | 0.116 | 0.454 | 0.535 |
| `pronouns` | 0.124 | 0.372 | 0.381 | 0.123 | 0.505 | 0.593 |

### Layer 2 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.106 | 0.275 | 0.281 | 0.088 | 0.387 | 0.437 |
| `objects` | 0.089 | 0.203 | 0.213 | 0.078 | 0.302 | 0.345 |
| `motion_verbs` | 0.071 | 0.226 | 0.218 | 0.085 | 0.290 | 0.350 |
| `emotion_adj` | 0.085 | 0.264 | 0.260 | 0.091 | 0.345 | 0.408 |
| `size_color_adj` | 0.113 | 0.310 | 0.344 | 0.123 | 0.456 | 0.513 |
| `spatial_preps` | 0.099 | 0.356 | 0.340 | 0.122 | 0.438 | 0.542 |
| `negation_logic` | 0.124 | 0.395 | 0.371 | 0.110 | 0.495 | 0.589 |
| `temporal_conj` | 0.124 | 0.342 | 0.340 | 0.093 | 0.464 | 0.531 |
| `pronouns` | 0.123 | 0.381 | 0.356 | 0.140 | 0.479 | 0.574 |

## Layer 3 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.430`, energy-weighted `0.430` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.123 | 0.375 | 0.378 | 0.123 | 0.501 | 0.586 |
| `v` | 0.127 | 0.371 | 0.376 | 0.126 | 0.502 | 0.585 |
| `product` | 0.124 | 0.376 | 0.376 | 0.124 | 0.500 | 0.653 |
| `residual` | 0.125 | 0.378 | 0.378 | 0.118 | 0.503 | 0.586 |

### Layer 3 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.082 | 0.295 | 0.288 | 0.085 | 0.370 | 0.445 |
| `objects` | 0.072 | 0.217 | 0.226 | 0.068 | 0.299 | 0.338 |
| `motion_verbs` | 0.072 | 0.232 | 0.213 | 0.083 | 0.285 | 0.352 |
| `emotion_adj` | 0.081 | 0.246 | 0.272 | 0.101 | 0.353 | 0.403 |
| `size_color_adj` | 0.105 | 0.344 | 0.340 | 0.101 | 0.444 | 0.519 |
| `spatial_preps` | 0.135 | 0.342 | 0.328 | 0.112 | 0.463 | 0.530 |
| `negation_logic` | 0.133 | 0.365 | 0.353 | 0.149 | 0.486 | 0.568 |
| `temporal_conj` | 0.112 | 0.343 | 0.335 | 0.111 | 0.447 | 0.531 |
| `pronouns` | 0.122 | 0.382 | 0.379 | 0.117 | 0.501 | 0.602 |

### Layer 3 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.098 | 0.286 | 0.282 | 0.085 | 0.380 | 0.441 |
| `objects` | 0.062 | 0.208 | 0.242 | 0.071 | 0.304 | 0.334 |
| `motion_verbs` | 0.081 | 0.223 | 0.227 | 0.069 | 0.308 | 0.354 |
| `emotion_adj` | 0.095 | 0.252 | 0.267 | 0.086 | 0.362 | 0.406 |
| `size_color_adj` | 0.117 | 0.310 | 0.336 | 0.126 | 0.453 | 0.519 |
| `spatial_preps` | 0.113 | 0.350 | 0.332 | 0.121 | 0.445 | 0.531 |
| `negation_logic` | 0.125 | 0.379 | 0.358 | 0.138 | 0.484 | 0.590 |
| `temporal_conj` | 0.114 | 0.341 | 0.327 | 0.118 | 0.441 | 0.525 |
| `pronouns` | 0.117 | 0.386 | 0.368 | 0.130 | 0.484 | 0.580 |

## Layer 4 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.431`, energy-weighted `0.430` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.122 | 0.373 | 0.379 | 0.126 | 0.502 | 0.585 |
| `v` | 0.126 | 0.374 | 0.374 | 0.126 | 0.500 | 0.585 |
| `product` | 0.124 | 0.374 | 0.376 | 0.126 | 0.500 | 0.653 |
| `residual` | 0.126 | 0.370 | 0.381 | 0.122 | 0.507 | 0.586 |

### Layer 4 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.098 | 0.308 | 0.264 | 0.081 | 0.362 | 0.437 |
| `objects` | 0.080 | 0.212 | 0.215 | 0.076 | 0.294 | 0.346 |
| `motion_verbs` | 0.074 | 0.219 | 0.241 | 0.066 | 0.315 | 0.352 |
| `emotion_adj` | 0.106 | 0.226 | 0.275 | 0.094 | 0.381 | 0.403 |
| `size_color_adj` | 0.117 | 0.325 | 0.353 | 0.095 | 0.469 | 0.514 |
| `spatial_preps` | 0.115 | 0.324 | 0.362 | 0.115 | 0.477 | 0.542 |
| `negation_logic` | 0.117 | 0.369 | 0.389 | 0.125 | 0.506 | 0.593 |
| `temporal_conj` | 0.096 | 0.340 | 0.355 | 0.109 | 0.451 | 0.522 |
| `pronouns` | 0.116 | 0.375 | 0.381 | 0.127 | 0.498 | 0.591 |

### Layer 4 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.101 | 0.281 | 0.286 | 0.082 | 0.387 | 0.439 |
| `objects` | 0.086 | 0.207 | 0.215 | 0.074 | 0.302 | 0.341 |
| `motion_verbs` | 0.088 | 0.225 | 0.218 | 0.068 | 0.306 | 0.355 |
| `emotion_adj` | 0.099 | 0.246 | 0.272 | 0.083 | 0.370 | 0.407 |
| `size_color_adj` | 0.122 | 0.307 | 0.333 | 0.127 | 0.455 | 0.511 |
| `spatial_preps` | 0.129 | 0.362 | 0.321 | 0.104 | 0.450 | 0.538 |
| `negation_logic` | 0.131 | 0.354 | 0.372 | 0.143 | 0.503 | 0.582 |
| `temporal_conj` | 0.125 | 0.331 | 0.330 | 0.115 | 0.455 | 0.521 |
| `pronouns` | 0.130 | 0.380 | 0.353 | 0.138 | 0.482 | 0.587 |

## Layer 5 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.428`, energy-weighted `0.427` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.129 | 0.370 | 0.376 | 0.125 | 0.505 | 0.584 |
| `v` | 0.125 | 0.373 | 0.376 | 0.127 | 0.500 | 0.586 |
| `product` | 0.125 | 0.379 | 0.371 | 0.125 | 0.496 | 0.653 |
| `residual` | 0.124 | 0.371 | 0.380 | 0.125 | 0.504 | 0.587 |

### Layer 5 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.097 | 0.279 | 0.286 | 0.087 | 0.384 | 0.438 |
| `objects` | 0.083 | 0.211 | 0.223 | 0.066 | 0.306 | 0.340 |
| `motion_verbs` | 0.073 | 0.218 | 0.229 | 0.080 | 0.302 | 0.353 |
| `emotion_adj` | 0.094 | 0.240 | 0.265 | 0.102 | 0.358 | 0.414 |
| `size_color_adj` | 0.111 | 0.316 | 0.344 | 0.117 | 0.455 | 0.510 |
| `spatial_preps` | 0.113 | 0.326 | 0.357 | 0.121 | 0.470 | 0.542 |
| `negation_logic` | 0.141 | 0.352 | 0.373 | 0.135 | 0.513 | 0.595 |
| `temporal_conj` | 0.135 | 0.316 | 0.331 | 0.118 | 0.466 | 0.519 |
| `pronouns` | 0.138 | 0.353 | 0.377 | 0.132 | 0.515 | 0.585 |

### Layer 5 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.095 | 0.271 | 0.283 | 0.101 | 0.378 | 0.440 |
| `objects` | 0.070 | 0.207 | 0.232 | 0.074 | 0.302 | 0.338 |
| `motion_verbs` | 0.073 | 0.237 | 0.210 | 0.080 | 0.283 | 0.347 |
| `emotion_adj` | 0.087 | 0.251 | 0.274 | 0.088 | 0.361 | 0.419 |
| `size_color_adj` | 0.113 | 0.318 | 0.360 | 0.098 | 0.473 | 0.526 |
| `spatial_preps` | 0.113 | 0.336 | 0.337 | 0.131 | 0.450 | 0.531 |
| `negation_logic` | 0.129 | 0.361 | 0.376 | 0.134 | 0.506 | 0.581 |
| `temporal_conj` | 0.107 | 0.338 | 0.329 | 0.127 | 0.435 | 0.526 |
| `pronouns` | 0.125 | 0.393 | 0.364 | 0.118 | 0.489 | 0.581 |

### Antonym 3D Angles (`dense-geoglu`)
- `tok_emb` `vector_3d`: big↔small: 51.8°, happy↔sad: 57.3°, up↔down: 56.3°, in↔out: 82.4°, inside↔outside: 63.7°, over↔under: 77.7°, before↔after: 53.4°, boy↔girl: 39.2°
- `tok_emb` `bivector_axis_3d`: big↔small: 44.7°, happy↔sad: 56.7°, up↔down: 50.2°, in↔out: 70.4°, inside↔outside: 49.9°, over↔under: 67.5°, before↔after: 69.2°, boy↔girl: 39.4°
- `L0.v_by_token` `vector_3d`: big↔small: 42.3°, happy↔sad: 48.1°, up↔down: 46.7°, in↔out: 68.6°, inside↔outside: 46.8°, over↔under: 64.9°, before↔after: 52.7°, boy↔girl: 29.3°
- `L0.v_by_token` `bivector_axis_3d`: big↔small: 38.5°, happy↔sad: 51.2°, up↔down: 48.5°, in↔out: 67.9°, inside↔outside: 49.0°, over↔under: 69.0°, before↔after: 46.9°, boy↔girl: 26.8°
- `L1.v_by_token` `vector_3d`: big↔small: 42.0°, happy↔sad: 45.9°, up↔down: 40.3°, in↔out: 72.0°, inside↔outside: 38.8°, over↔under: 64.9°, before↔after: 49.1°, boy↔girl: 23.5°
- `L1.v_by_token` `bivector_axis_3d`: big↔small: 37.4°, happy↔sad: 36.7°, up↔down: 37.9°, in↔out: 73.9°, inside↔outside: 41.6°, over↔under: 66.1°, before↔after: 54.3°, boy↔girl: 24.9°

# TinyStories Probe: `dense-sandwich`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.441`, energy-weighted `0.437` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.117 | 0.386 | 0.345 | 0.152 | 0.463 | 0.558 |
| `v` | 0.111 | 0.391 | 0.408 | 0.090 | 0.519 | 0.582 |
| `product` | 0.175 | 0.332 | 0.334 | 0.159 | 0.509 | 0.661 |
| `residual` | 0.138 | 0.357 | 0.380 | 0.125 | 0.518 | 0.579 |

### Layer 0 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.077 | 0.296 | 0.250 | 0.127 | 0.327 | 0.397 |
| `objects` | 0.056 | 0.232 | 0.193 | 0.102 | 0.249 | 0.308 |
| `motion_verbs` | 0.065 | 0.237 | 0.194 | 0.103 | 0.260 | 0.322 |
| `emotion_adj` | 0.075 | 0.285 | 0.226 | 0.114 | 0.300 | 0.384 |
| `size_color_adj` | 0.094 | 0.355 | 0.288 | 0.153 | 0.381 | 0.470 |
| `spatial_preps` | 0.091 | 0.366 | 0.299 | 0.161 | 0.390 | 0.490 |
| `negation_logic` | 0.099 | 0.407 | 0.326 | 0.167 | 0.425 | 0.546 |
| `temporal_conj` | 0.095 | 0.363 | 0.287 | 0.155 | 0.382 | 0.475 |
| `pronouns` | 0.102 | 0.402 | 0.327 | 0.169 | 0.429 | 0.532 |

### Layer 0 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.074 | 0.298 | 0.318 | 0.060 | 0.392 | 0.434 |
| `objects` | 0.056 | 0.231 | 0.248 | 0.048 | 0.304 | 0.340 |
| `motion_verbs` | 0.064 | 0.253 | 0.234 | 0.049 | 0.298 | 0.348 |
| `emotion_adj` | 0.084 | 0.268 | 0.292 | 0.056 | 0.376 | 0.401 |
| `size_color_adj` | 0.077 | 0.350 | 0.398 | 0.063 | 0.475 | 0.514 |
| `spatial_preps` | 0.091 | 0.376 | 0.369 | 0.081 | 0.459 | 0.538 |
| `negation_logic` | 0.104 | 0.398 | 0.426 | 0.073 | 0.530 | 0.583 |
| `temporal_conj` | 0.095 | 0.350 | 0.391 | 0.064 | 0.486 | 0.516 |
| `pronouns` | 0.110 | 0.377 | 0.440 | 0.073 | 0.549 | 0.588 |

## Layer 1 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.454`, energy-weighted `0.456` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.137 | 0.363 | 0.377 | 0.123 | 0.514 | 0.588 |
| `v` | 0.085 | 0.417 | 0.416 | 0.082 | 0.501 | 0.582 |
| `product` | 0.159 | 0.344 | 0.342 | 0.156 | 0.501 | 0.663 |
| `residual` | 0.136 | 0.362 | 0.377 | 0.124 | 0.514 | 0.581 |

### Layer 1 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.117 | 0.258 | 0.281 | 0.094 | 0.398 | 0.441 |
| `objects` | 0.090 | 0.188 | 0.225 | 0.081 | 0.315 | 0.348 |
| `motion_verbs` | 0.083 | 0.215 | 0.225 | 0.077 | 0.308 | 0.356 |
| `emotion_adj` | 0.115 | 0.259 | 0.242 | 0.084 | 0.357 | 0.408 |
| `size_color_adj` | 0.124 | 0.303 | 0.325 | 0.136 | 0.450 | 0.526 |
| `spatial_preps` | 0.123 | 0.335 | 0.363 | 0.095 | 0.486 | 0.546 |
| `negation_logic` | 0.151 | 0.355 | 0.386 | 0.108 | 0.537 | 0.598 |
| `temporal_conj` | 0.138 | 0.316 | 0.339 | 0.108 | 0.477 | 0.535 |
| `pronouns` | 0.136 | 0.374 | 0.369 | 0.120 | 0.506 | 0.573 |

### Layer 1 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.066 | 0.332 | 0.299 | 0.053 | 0.365 | 0.439 |
| `objects` | 0.040 | 0.249 | 0.249 | 0.044 | 0.290 | 0.337 |
| `motion_verbs` | 0.039 | 0.258 | 0.268 | 0.036 | 0.306 | 0.349 |
| `emotion_adj` | 0.056 | 0.300 | 0.289 | 0.055 | 0.345 | 0.406 |
| `size_color_adj` | 0.069 | 0.358 | 0.394 | 0.068 | 0.463 | 0.519 |
| `spatial_preps` | 0.068 | 0.400 | 0.382 | 0.067 | 0.450 | 0.537 |
| `negation_logic` | 0.074 | 0.419 | 0.443 | 0.065 | 0.517 | 0.573 |
| `temporal_conj` | 0.068 | 0.380 | 0.385 | 0.067 | 0.453 | 0.523 |
| `pronouns` | 0.072 | 0.452 | 0.409 | 0.067 | 0.481 | 0.580 |

## Layer 2 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.461`, energy-weighted `0.463` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.122 | 0.388 | 0.365 | 0.124 | 0.488 | 0.585 |
| `v` | 0.080 | 0.422 | 0.421 | 0.077 | 0.501 | 0.584 |
| `product` | 0.155 | 0.345 | 0.346 | 0.154 | 0.501 | 0.663 |
| `residual` | 0.135 | 0.373 | 0.368 | 0.124 | 0.503 | 0.585 |

### Layer 2 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.100 | 0.303 | 0.263 | 0.084 | 0.363 | 0.441 |
| `objects` | 0.067 | 0.242 | 0.211 | 0.064 | 0.278 | 0.343 |
| `motion_verbs` | 0.083 | 0.238 | 0.194 | 0.085 | 0.277 | 0.350 |
| `emotion_adj` | 0.094 | 0.263 | 0.249 | 0.094 | 0.343 | 0.415 |
| `size_color_adj` | 0.113 | 0.315 | 0.330 | 0.131 | 0.443 | 0.520 |
| `spatial_preps` | 0.103 | 0.367 | 0.331 | 0.116 | 0.433 | 0.536 |
| `negation_logic` | 0.119 | 0.398 | 0.360 | 0.123 | 0.479 | 0.587 |
| `temporal_conj` | 0.107 | 0.365 | 0.331 | 0.098 | 0.438 | 0.523 |
| `pronouns` | 0.118 | 0.407 | 0.367 | 0.107 | 0.486 | 0.587 |

### Layer 2 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.066 | 0.324 | 0.303 | 0.057 | 0.368 | 0.439 |
| `objects` | 0.044 | 0.254 | 0.249 | 0.037 | 0.292 | 0.334 |
| `motion_verbs` | 0.051 | 0.277 | 0.236 | 0.036 | 0.287 | 0.349 |
| `emotion_adj` | 0.039 | 0.354 | 0.260 | 0.047 | 0.299 | 0.402 |
| `size_color_adj` | 0.063 | 0.424 | 0.349 | 0.053 | 0.412 | 0.493 |
| `spatial_preps` | 0.051 | 0.414 | 0.400 | 0.052 | 0.450 | 0.547 |
| `negation_logic` | 0.060 | 0.447 | 0.435 | 0.057 | 0.496 | 0.574 |
| `temporal_conj` | 0.058 | 0.381 | 0.406 | 0.055 | 0.464 | 0.521 |
| `pronouns` | 0.067 | 0.420 | 0.442 | 0.072 | 0.508 | 0.585 |

## Layer 3 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.456`, energy-weighted `0.458` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.123 | 0.368 | 0.377 | 0.132 | 0.500 | 0.585 |
| `v` | 0.079 | 0.419 | 0.419 | 0.083 | 0.498 | 0.581 |
| `product` | 0.156 | 0.342 | 0.343 | 0.159 | 0.499 | 0.664 |
| `residual` | 0.133 | 0.372 | 0.373 | 0.122 | 0.506 | 0.585 |

### Layer 3 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.087 | 0.279 | 0.273 | 0.110 | 0.361 | 0.426 |
| `objects` | 0.083 | 0.205 | 0.216 | 0.080 | 0.299 | 0.341 |
| `motion_verbs` | 0.097 | 0.210 | 0.212 | 0.081 | 0.309 | 0.356 |
| `emotion_adj` | 0.092 | 0.259 | 0.248 | 0.102 | 0.340 | 0.404 |
| `size_color_adj` | 0.116 | 0.322 | 0.326 | 0.126 | 0.442 | 0.520 |
| `spatial_preps` | 0.107 | 0.328 | 0.353 | 0.129 | 0.460 | 0.544 |
| `negation_logic` | 0.134 | 0.354 | 0.391 | 0.121 | 0.525 | 0.582 |
| `temporal_conj` | 0.107 | 0.327 | 0.349 | 0.117 | 0.456 | 0.524 |
| `pronouns` | 0.131 | 0.383 | 0.349 | 0.138 | 0.479 | 0.575 |

### Layer 3 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.046 | 0.320 | 0.324 | 0.061 | 0.370 | 0.430 |
| `objects` | 0.035 | 0.231 | 0.278 | 0.039 | 0.314 | 0.333 |
| `motion_verbs` | 0.036 | 0.256 | 0.268 | 0.040 | 0.304 | 0.346 |
| `emotion_adj` | 0.049 | 0.274 | 0.329 | 0.047 | 0.378 | 0.409 |
| `size_color_adj` | 0.051 | 0.376 | 0.398 | 0.064 | 0.449 | 0.500 |
| `spatial_preps` | 0.058 | 0.367 | 0.442 | 0.049 | 0.501 | 0.531 |
| `negation_logic` | 0.064 | 0.446 | 0.420 | 0.070 | 0.484 | 0.579 |
| `temporal_conj` | 0.064 | 0.387 | 0.397 | 0.052 | 0.461 | 0.513 |
| `pronouns` | 0.063 | 0.444 | 0.418 | 0.075 | 0.481 | 0.576 |

## Layer 4 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.455`, energy-weighted `0.458` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.121 | 0.373 | 0.376 | 0.129 | 0.497 | 0.588 |
| `v` | 0.081 | 0.425 | 0.415 | 0.080 | 0.496 | 0.582 |
| `product` | 0.160 | 0.344 | 0.337 | 0.159 | 0.497 | 0.666 |
| `residual` | 0.131 | 0.372 | 0.375 | 0.122 | 0.506 | 0.585 |

### Layer 4 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.099 | 0.266 | 0.284 | 0.101 | 0.383 | 0.433 |
| `objects` | 0.075 | 0.195 | 0.225 | 0.089 | 0.299 | 0.339 |
| `motion_verbs` | 0.067 | 0.208 | 0.238 | 0.086 | 0.305 | 0.355 |
| `emotion_adj` | 0.092 | 0.261 | 0.248 | 0.098 | 0.340 | 0.414 |
| `size_color_adj` | 0.098 | 0.312 | 0.349 | 0.130 | 0.446 | 0.521 |
| `spatial_preps` | 0.104 | 0.309 | 0.368 | 0.137 | 0.471 | 0.535 |
| `negation_logic` | 0.103 | 0.357 | 0.424 | 0.115 | 0.528 | 0.593 |
| `temporal_conj` | 0.109 | 0.346 | 0.333 | 0.112 | 0.442 | 0.527 |
| `pronouns` | 0.126 | 0.386 | 0.357 | 0.131 | 0.483 | 0.593 |

### Layer 4 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.057 | 0.311 | 0.337 | 0.045 | 0.393 | 0.437 |
| `objects` | 0.043 | 0.262 | 0.235 | 0.043 | 0.278 | 0.345 |
| `motion_verbs` | 0.041 | 0.262 | 0.252 | 0.046 | 0.293 | 0.349 |
| `emotion_adj` | 0.054 | 0.311 | 0.281 | 0.053 | 0.335 | 0.393 |
| `size_color_adj` | 0.059 | 0.402 | 0.361 | 0.067 | 0.420 | 0.515 |
| `spatial_preps` | 0.051 | 0.440 | 0.374 | 0.051 | 0.425 | 0.524 |
| `negation_logic` | 0.071 | 0.450 | 0.416 | 0.064 | 0.487 | 0.587 |
| `temporal_conj` | 0.065 | 0.398 | 0.374 | 0.062 | 0.440 | 0.526 |
| `pronouns` | 0.071 | 0.423 | 0.451 | 0.055 | 0.522 | 0.592 |

## Layer 5 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.454`, energy-weighted `0.456` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.120 | 0.380 | 0.364 | 0.136 | 0.484 | 0.585 |
| `v` | 0.080 | 0.418 | 0.425 | 0.077 | 0.505 | 0.580 |
| `product` | 0.158 | 0.339 | 0.344 | 0.159 | 0.502 | 0.665 |
| `residual` | 0.129 | 0.373 | 0.376 | 0.122 | 0.505 | 0.587 |

### Layer 5 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.070 | 0.314 | 0.266 | 0.101 | 0.335 | 0.439 |
| `objects` | 0.063 | 0.240 | 0.203 | 0.077 | 0.266 | 0.344 |
| `motion_verbs` | 0.069 | 0.233 | 0.201 | 0.096 | 0.270 | 0.349 |
| `emotion_adj` | 0.079 | 0.276 | 0.245 | 0.101 | 0.324 | 0.418 |
| `size_color_adj` | 0.112 | 0.350 | 0.315 | 0.112 | 0.427 | 0.518 |
| `spatial_preps` | 0.120 | 0.333 | 0.325 | 0.140 | 0.444 | 0.531 |
| `negation_logic` | 0.121 | 0.363 | 0.377 | 0.139 | 0.498 | 0.588 |
| `temporal_conj` | 0.131 | 0.337 | 0.304 | 0.129 | 0.434 | 0.520 |
| `pronouns` | 0.102 | 0.393 | 0.360 | 0.145 | 0.462 | 0.579 |

### Layer 5 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.051 | 0.305 | 0.348 | 0.046 | 0.400 | 0.433 |
| `objects` | 0.041 | 0.253 | 0.253 | 0.036 | 0.294 | 0.338 |
| `motion_verbs` | 0.043 | 0.256 | 0.253 | 0.047 | 0.297 | 0.341 |
| `emotion_adj` | 0.053 | 0.318 | 0.279 | 0.050 | 0.332 | 0.402 |
| `size_color_adj` | 0.055 | 0.370 | 0.405 | 0.059 | 0.460 | 0.511 |
| `spatial_preps` | 0.062 | 0.386 | 0.409 | 0.060 | 0.470 | 0.526 |
| `negation_logic` | 0.063 | 0.422 | 0.446 | 0.069 | 0.509 | 0.588 |
| `temporal_conj` | 0.060 | 0.398 | 0.379 | 0.063 | 0.439 | 0.531 |
| `pronouns` | 0.056 | 0.418 | 0.479 | 0.047 | 0.535 | 0.577 |

### Antonym 3D Angles (`dense-sandwich`)
- `tok_emb` `vector_3d`: big↔small: 50.1°, happy↔sad: 54.2°, up↔down: 51.8°, in↔out: 75.1°, inside↔outside: 60.8°, over↔under: 75.6°, before↔after: 61.8°, boy↔girl: 37.5°
- `tok_emb` `bivector_axis_3d`: big↔small: 51.7°, happy↔sad: 55.9°, up↔down: 64.0°, in↔out: 79.0°, inside↔outside: 50.9°, over↔under: 64.1°, before↔after: 49.5°, boy↔girl: 37.9°
- `L0.v_by_token` `vector_3d`: big↔small: 33.0°, happy↔sad: 53.0°, up↔down: 50.7°, in↔out: 60.5°, inside↔outside: 44.0°, over↔under: 58.2°, before↔after: 44.0°, boy↔girl: 27.9°
- `L0.v_by_token` `bivector_axis_3d`: big↔small: 29.8°, happy↔sad: 46.1°, up↔down: 55.0°, in↔out: 57.4°, inside↔outside: 40.6°, over↔under: 62.5°, before↔after: 39.3°, boy↔girl: 27.8°
- `L1.v_by_token` `vector_3d`: big↔small: 32.1°, happy↔sad: 42.5°, up↔down: 31.7°, in↔out: 47.4°, inside↔outside: 34.5°, over↔under: 43.5°, before↔after: 41.0°, boy↔girl: 24.6°
- `L1.v_by_token` `bivector_axis_3d`: big↔small: 28.0°, happy↔sad: 42.8°, up↔down: 32.5°, in↔out: 47.5°, inside↔outside: 33.8°, over↔under: 48.0°, before↔after: 42.2°, boy↔girl: 20.6°

# TinyStories Probe: `scrambled-geoglu`

- Random Gaussian baselines (`Cl(3, 0)`): versor residual `0.586`, commutator ratio `0.431`

## Layer 0 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.428`, energy-weighted `0.428` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.134 | 0.372 | 0.347 | 0.148 | 0.480 | 0.583 |
| `v` | 0.117 | 0.377 | 0.380 | 0.126 | 0.497 | 0.582 |
| `product` | 0.124 | 0.382 | 0.372 | 0.122 | 0.495 | 0.595 |
| `residual` | 0.119 | 0.376 | 0.398 | 0.108 | 0.516 | 0.579 |

### Layer 0 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.106 | 0.302 | 0.240 | 0.102 | 0.346 | 0.421 |
| `objects` | 0.086 | 0.233 | 0.179 | 0.086 | 0.265 | 0.333 |
| `motion_verbs` | 0.083 | 0.227 | 0.190 | 0.100 | 0.272 | 0.356 |
| `emotion_adj` | 0.104 | 0.256 | 0.237 | 0.102 | 0.341 | 0.405 |
| `size_color_adj` | 0.115 | 0.343 | 0.298 | 0.132 | 0.413 | 0.514 |
| `spatial_preps` | 0.110 | 0.330 | 0.302 | 0.175 | 0.411 | 0.540 |
| `negation_logic` | 0.127 | 0.369 | 0.348 | 0.156 | 0.475 | 0.583 |
| `temporal_conj` | 0.122 | 0.317 | 0.294 | 0.167 | 0.416 | 0.522 |
| `pronouns` | 0.151 | 0.389 | 0.328 | 0.133 | 0.479 | 0.583 |

### Layer 0 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.075 | 0.282 | 0.304 | 0.089 | 0.379 | 0.431 |
| `objects` | 0.059 | 0.231 | 0.221 | 0.073 | 0.280 | 0.337 |
| `motion_verbs` | 0.059 | 0.225 | 0.239 | 0.076 | 0.298 | 0.348 |
| `emotion_adj` | 0.056 | 0.252 | 0.286 | 0.106 | 0.342 | 0.405 |
| `size_color_adj` | 0.091 | 0.336 | 0.353 | 0.109 | 0.444 | 0.524 |
| `spatial_preps` | 0.096 | 0.350 | 0.352 | 0.118 | 0.448 | 0.535 |
| `negation_logic` | 0.094 | 0.384 | 0.401 | 0.121 | 0.496 | 0.585 |
| `temporal_conj` | 0.085 | 0.366 | 0.335 | 0.113 | 0.420 | 0.521 |
| `pronouns` | 0.116 | 0.340 | 0.407 | 0.137 | 0.522 | 0.591 |

## Layer 1 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.432`, energy-weighted `0.432` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.123 | 0.378 | 0.376 | 0.123 | 0.499 | 0.587 |
| `v` | 0.127 | 0.381 | 0.372 | 0.120 | 0.499 | 0.586 |
| `product` | 0.124 | 0.380 | 0.369 | 0.127 | 0.493 | 0.590 |
| `residual` | 0.130 | 0.354 | 0.395 | 0.122 | 0.525 | 0.572 |

### Layer 1 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.093 | 0.284 | 0.283 | 0.090 | 0.376 | 0.435 |
| `objects` | 0.067 | 0.210 | 0.226 | 0.080 | 0.293 | 0.349 |
| `motion_verbs` | 0.067 | 0.236 | 0.226 | 0.071 | 0.293 | 0.353 |
| `emotion_adj` | 0.094 | 0.264 | 0.247 | 0.094 | 0.342 | 0.403 |
| `size_color_adj` | 0.114 | 0.317 | 0.363 | 0.096 | 0.477 | 0.512 |
| `spatial_preps` | 0.110 | 0.350 | 0.343 | 0.114 | 0.453 | 0.541 |
| `negation_logic` | 0.125 | 0.387 | 0.365 | 0.123 | 0.490 | 0.578 |
| `temporal_conj` | 0.111 | 0.334 | 0.355 | 0.100 | 0.466 | 0.522 |
| `pronouns` | 0.119 | 0.370 | 0.394 | 0.118 | 0.512 | 0.592 |

### Layer 1 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.085 | 0.286 | 0.298 | 0.081 | 0.383 | 0.440 |
| `objects` | 0.078 | 0.240 | 0.207 | 0.059 | 0.285 | 0.349 |
| `motion_verbs` | 0.068 | 0.242 | 0.215 | 0.075 | 0.283 | 0.349 |
| `emotion_adj` | 0.088 | 0.256 | 0.264 | 0.092 | 0.352 | 0.408 |
| `size_color_adj` | 0.132 | 0.304 | 0.339 | 0.114 | 0.470 | 0.529 |
| `spatial_preps` | 0.123 | 0.337 | 0.336 | 0.121 | 0.459 | 0.524 |
| `negation_logic` | 0.131 | 0.396 | 0.336 | 0.137 | 0.467 | 0.568 |
| `temporal_conj` | 0.113 | 0.363 | 0.312 | 0.113 | 0.424 | 0.522 |
| `pronouns` | 0.116 | 0.380 | 0.388 | 0.116 | 0.504 | 0.587 |

## Layer 2 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.429`, energy-weighted `0.429` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.130 | 0.367 | 0.376 | 0.127 | 0.506 | 0.586 |
| `v` | 0.125 | 0.375 | 0.375 | 0.125 | 0.500 | 0.586 |
| `product` | 0.126 | 0.375 | 0.375 | 0.124 | 0.500 | 0.588 |
| `residual` | 0.128 | 0.354 | 0.394 | 0.124 | 0.522 | 0.574 |

### Layer 2 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.119 | 0.267 | 0.282 | 0.082 | 0.401 | 0.434 |
| `objects` | 0.074 | 0.225 | 0.208 | 0.076 | 0.282 | 0.348 |
| `motion_verbs` | 0.089 | 0.220 | 0.220 | 0.071 | 0.309 | 0.356 |
| `emotion_adj` | 0.080 | 0.274 | 0.252 | 0.093 | 0.332 | 0.408 |
| `size_color_adj` | 0.112 | 0.323 | 0.324 | 0.130 | 0.437 | 0.520 |
| `spatial_preps` | 0.113 | 0.339 | 0.349 | 0.116 | 0.462 | 0.535 |
| `negation_logic` | 0.116 | 0.377 | 0.368 | 0.139 | 0.484 | 0.591 |
| `temporal_conj` | 0.107 | 0.341 | 0.338 | 0.114 | 0.445 | 0.523 |
| `pronouns` | 0.112 | 0.369 | 0.388 | 0.130 | 0.500 | 0.579 |

### Layer 2 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.089 | 0.285 | 0.283 | 0.093 | 0.373 | 0.448 |
| `objects` | 0.073 | 0.224 | 0.207 | 0.080 | 0.280 | 0.338 |
| `motion_verbs` | 0.073 | 0.229 | 0.219 | 0.080 | 0.292 | 0.352 |
| `emotion_adj` | 0.084 | 0.264 | 0.283 | 0.069 | 0.367 | 0.408 |
| `size_color_adj` | 0.116 | 0.339 | 0.328 | 0.106 | 0.444 | 0.529 |
| `spatial_preps` | 0.104 | 0.348 | 0.359 | 0.106 | 0.463 | 0.541 |
| `negation_logic` | 0.125 | 0.368 | 0.380 | 0.127 | 0.504 | 0.592 |
| `temporal_conj` | 0.119 | 0.330 | 0.346 | 0.105 | 0.465 | 0.526 |
| `pronouns` | 0.113 | 0.381 | 0.367 | 0.139 | 0.480 | 0.573 |

## Layer 3 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.431`, energy-weighted `0.431` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.122 | 0.377 | 0.376 | 0.126 | 0.497 | 0.585 |
| `v` | 0.125 | 0.379 | 0.370 | 0.126 | 0.495 | 0.587 |
| `product` | 0.120 | 0.373 | 0.380 | 0.128 | 0.500 | 0.590 |
| `residual` | 0.127 | 0.365 | 0.384 | 0.124 | 0.511 | 0.581 |

### Layer 3 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.080 | 0.298 | 0.294 | 0.078 | 0.374 | 0.444 |
| `objects` | 0.080 | 0.221 | 0.223 | 0.059 | 0.303 | 0.341 |
| `motion_verbs` | 0.061 | 0.222 | 0.248 | 0.070 | 0.308 | 0.348 |
| `emotion_adj` | 0.092 | 0.267 | 0.262 | 0.078 | 0.355 | 0.408 |
| `size_color_adj` | 0.120 | 0.327 | 0.333 | 0.109 | 0.453 | 0.502 |
| `spatial_preps` | 0.110 | 0.352 | 0.344 | 0.111 | 0.454 | 0.540 |
| `negation_logic` | 0.135 | 0.363 | 0.370 | 0.133 | 0.504 | 0.581 |
| `temporal_conj` | 0.109 | 0.347 | 0.336 | 0.108 | 0.445 | 0.524 |
| `pronouns` | 0.115 | 0.386 | 0.371 | 0.128 | 0.486 | 0.586 |

### Layer 3 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.115 | 0.284 | 0.263 | 0.088 | 0.378 | 0.436 |
| `objects` | 0.075 | 0.215 | 0.223 | 0.071 | 0.298 | 0.347 |
| `motion_verbs` | 0.083 | 0.230 | 0.213 | 0.074 | 0.296 | 0.357 |
| `emotion_adj` | 0.080 | 0.265 | 0.260 | 0.095 | 0.340 | 0.409 |
| `size_color_adj` | 0.106 | 0.342 | 0.345 | 0.095 | 0.452 | 0.526 |
| `spatial_preps` | 0.139 | 0.348 | 0.328 | 0.101 | 0.468 | 0.544 |
| `negation_logic` | 0.131 | 0.375 | 0.360 | 0.134 | 0.491 | 0.586 |
| `temporal_conj` | 0.104 | 0.342 | 0.349 | 0.104 | 0.454 | 0.529 |
| `pronouns` | 0.133 | 0.338 | 0.405 | 0.124 | 0.538 | 0.590 |

## Layer 4 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.433`, energy-weighted `0.433` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.121 | 0.380 | 0.375 | 0.124 | 0.495 | 0.585 |
| `v` | 0.124 | 0.378 | 0.373 | 0.125 | 0.497 | 0.586 |
| `product` | 0.123 | 0.379 | 0.373 | 0.126 | 0.496 | 0.597 |
| `residual` | 0.129 | 0.369 | 0.379 | 0.123 | 0.508 | 0.585 |

### Layer 4 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.078 | 0.303 | 0.270 | 0.098 | 0.349 | 0.437 |
| `objects` | 0.060 | 0.234 | 0.219 | 0.070 | 0.278 | 0.335 |
| `motion_verbs` | 0.075 | 0.240 | 0.220 | 0.065 | 0.295 | 0.342 |
| `emotion_adj` | 0.083 | 0.277 | 0.243 | 0.097 | 0.326 | 0.405 |
| `size_color_adj` | 0.125 | 0.340 | 0.327 | 0.098 | 0.451 | 0.516 |
| `spatial_preps` | 0.120 | 0.337 | 0.338 | 0.122 | 0.458 | 0.530 |
| `negation_logic` | 0.104 | 0.376 | 0.381 | 0.140 | 0.484 | 0.578 |
| `temporal_conj` | 0.107 | 0.312 | 0.353 | 0.127 | 0.461 | 0.525 |
| `pronouns` | 0.100 | 0.393 | 0.381 | 0.126 | 0.481 | 0.587 |

### Layer 4 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.087 | 0.280 | 0.291 | 0.092 | 0.378 | 0.440 |
| `objects` | 0.082 | 0.203 | 0.218 | 0.080 | 0.300 | 0.339 |
| `motion_verbs` | 0.081 | 0.219 | 0.231 | 0.069 | 0.312 | 0.353 |
| `emotion_adj` | 0.080 | 0.263 | 0.259 | 0.098 | 0.339 | 0.411 |
| `size_color_adj` | 0.099 | 0.351 | 0.338 | 0.101 | 0.436 | 0.521 |
| `spatial_preps` | 0.129 | 0.309 | 0.365 | 0.114 | 0.494 | 0.535 |
| `negation_logic` | 0.138 | 0.388 | 0.349 | 0.124 | 0.487 | 0.581 |
| `temporal_conj` | 0.115 | 0.347 | 0.323 | 0.116 | 0.437 | 0.531 |
| `pronouns` | 0.139 | 0.354 | 0.368 | 0.140 | 0.507 | 0.578 |

## Layer 5 (`GeoGLUFFN`)
- Live `GeoGLU` commutator ratio: mean `0.430`, energy-weighted `0.430` (random baseline `0.431`)
| Stream | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `u` | 0.126 | 0.379 | 0.370 | 0.125 | 0.496 | 0.587 |
| `v` | 0.123 | 0.378 | 0.373 | 0.126 | 0.497 | 0.585 |
| `product` | 0.124 | 0.380 | 0.374 | 0.123 | 0.497 | 0.599 |
| `residual` | 0.133 | 0.366 | 0.376 | 0.124 | 0.509 | 0.585 |

### Layer 5 `u_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.101 | 0.259 | 0.297 | 0.092 | 0.398 | 0.434 |
| `objects` | 0.071 | 0.230 | 0.212 | 0.071 | 0.282 | 0.344 |
| `motion_verbs` | 0.063 | 0.243 | 0.222 | 0.072 | 0.285 | 0.348 |
| `emotion_adj` | 0.090 | 0.271 | 0.255 | 0.084 | 0.345 | 0.415 |
| `size_color_adj` | 0.089 | 0.357 | 0.339 | 0.103 | 0.428 | 0.522 |
| `spatial_preps` | 0.118 | 0.358 | 0.336 | 0.104 | 0.454 | 0.539 |
| `negation_logic` | 0.121 | 0.353 | 0.396 | 0.130 | 0.517 | 0.595 |
| `temporal_conj` | 0.116 | 0.338 | 0.330 | 0.116 | 0.446 | 0.522 |
| `pronouns` | 0.143 | 0.365 | 0.371 | 0.121 | 0.514 | 0.589 |

### Layer 5 `v_by_token` Token Groups
| Group | G0 | G1 | G2 | G3 | Even | Versor Res |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `characters` | 0.098 | 0.274 | 0.269 | 0.108 | 0.367 | 0.450 |
| `objects` | 0.080 | 0.204 | 0.227 | 0.073 | 0.306 | 0.340 |
| `motion_verbs` | 0.067 | 0.224 | 0.232 | 0.077 | 0.299 | 0.350 |
| `emotion_adj` | 0.069 | 0.283 | 0.267 | 0.080 | 0.337 | 0.412 |
| `size_color_adj` | 0.107 | 0.354 | 0.330 | 0.098 | 0.438 | 0.521 |
| `spatial_preps` | 0.113 | 0.347 | 0.336 | 0.120 | 0.449 | 0.541 |
| `negation_logic` | 0.141 | 0.363 | 0.363 | 0.133 | 0.504 | 0.591 |
| `temporal_conj` | 0.108 | 0.335 | 0.332 | 0.125 | 0.440 | 0.531 |
| `pronouns` | 0.124 | 0.378 | 0.371 | 0.127 | 0.495 | 0.591 |

### Antonym 3D Angles (`scrambled-geoglu`)
- `tok_emb` `vector_3d`: big↔small: 45.3°, happy↔sad: 58.5°, up↔down: 51.1°, in↔out: 69.7°, inside↔outside: 57.9°, over↔under: 75.9°, before↔after: 52.3°, boy↔girl: 41.9°
- `tok_emb` `bivector_axis_3d`: big↔small: 54.1°, happy↔sad: 58.4°, up↔down: 52.4°, in↔out: 69.0°, inside↔outside: 55.4°, over↔under: 63.8°, before↔after: 61.4°, boy↔girl: 35.2°
- `L0.v_by_token` `vector_3d`: big↔small: 38.8°, happy↔sad: 43.4°, up↔down: 39.8°, in↔out: 63.4°, inside↔outside: 38.1°, over↔under: 60.3°, before↔after: 44.8°, boy↔girl: 27.2°
- `L0.v_by_token` `bivector_axis_3d`: big↔small: 41.7°, happy↔sad: 50.0°, up↔down: 45.5°, in↔out: 62.9°, inside↔outside: 53.6°, over↔under: 63.6°, before↔after: 44.7°, boy↔girl: 23.8°
- `L1.v_by_token` `vector_3d`: big↔small: 41.3°, happy↔sad: 29.4°, up↔down: 41.4°, in↔out: 57.9°, inside↔outside: 33.9°, over↔under: 54.7°, before↔after: 40.6°, boy↔girl: 26.3°
- `L1.v_by_token` `bivector_axis_3d`: big↔small: 38.2°, happy↔sad: 41.6°, up↔down: 41.3°, in↔out: 52.5°, inside↔outside: 38.9°, over↔under: 54.3°, before↔after: 47.9°, boy↔girl: 27.2°

