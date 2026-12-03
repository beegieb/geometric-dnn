## Time to generalise

| arm | block params | lr | wd | step from which 99% test held: median (min-max) | seeds holding 99% | seeds touching 99% | mean final test acc |
|---|---|---|---|---|---|---|---|
| relu | 0 | 0.1 | 1 | 700 (600-750) | 7/7 | 7/7 | 1.0000 |
| square | 0 | 0.01 | 3 | 250 (250-250) | 7/7 | 7/7 | 1.0000 |
| gsquare | 0 | 0.3 | 1 | 300 (250-300) | 7/7 | 7/7 | 1.0000 |
| scrambled | 0 | 0.3 | 1 | 650 (600-750) | 7/7 | 7/7 | 1.0000 |

## Frequency content of the learned embeddings

| arm | effective number of frequencies (of 56) | energy in top 5 frequencies |
|---|---|---|
| untrained reference | 55.8 | 0.10 |
| relu | 50.9 | 0.14 |
| square | 49.8 | 0.15 |
| gsquare | 7.1 | 0.81 |
| scrambled | 7.5 | 0.78 |

## Similarity of block outputs (linear CKA)

| | relu | square | gsquare | scrambled |
|---|---|---|---|---|
| relu | 0.42 | 0.18 | 0.13 | 0.15 |
| square | 0.18 | 0.42 | 0.14 | 0.15 |
| gsquare | 0.13 | 0.14 | 0.11 | 0.11 |
| scrambled | 0.15 | 0.15 | 0.11 | 0.12 |

## Geometric-square networks

| | grade 0 | grade 1 | grade 2 | grade 3 | grade 4 | grade 5 | grade 6 | grade 7 | grade 8 |
|---|---|---|---|---|---|---|---|---|---|
| embedding energy, trained | 0.005 | 0.030 | 0.111 | 0.224 | 0.266 | 0.214 | 0.113 | 0.032 | 0.004 |
| embedding energy, untrained | 0.004 | 0.032 | 0.110 | 0.217 | 0.274 | 0.217 | 0.111 | 0.032 | 0.004 |

| | trained | untrained |
|---|---|---|
| share of block output energy from products mixing a and b | 0.65 | 0.50 |
| effective rank of a token as a 16x16 matrix (16 for a rotor) | 6.1 | 7.8 |
