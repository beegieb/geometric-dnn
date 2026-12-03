## Time to generalise

| arm | block params | lr | wd | step from which 99% test held: median (min-max) | seeds holding 99% | seeds touching 99% | mean final test acc |
|---|---|---|---|---|---|---|---|
| relu | 0 | 0.1 | 0.1 | never | 0/7 | 0/7 | 0.9785 |
| square | 0 | 0.01 | 3 | 900 (850-1050) | 7/7 | 7/7 | 0.9970 |
| gsquare | 0 | 0.3 | 3 | 200 (150-250) | 7/7 | 7/7 | 1.0000 |
| scrambled | 0 | 0.3 | 1 | 550 (500-800) | 7/7 | 7/7 | 1.0000 |

The tables below use only runs that ended at 99% test accuracy or better: relu (0 of 7); all runs for the other arms.

## Share of embedding energy per irreducible representation of S5

| arm | trivial | sign | standard (dim 4) | standard x sign (4) | dim 5 | dim 5 x sign | dim 6 |
|---|---|---|---|---|---|---|---|
| untrained reference | 0.01 | 0.01 | 0.13 | 0.14 | 0.21 | 0.21 | 0.29 |
| square | 0.01 | 0.03 | 0.15 | 0.14 | 0.22 | 0.20 | 0.25 |
| gsquare | 0.00 | 0.03 | 0.35 | 0.14 | 0.39 | 0.04 | 0.06 |
| scrambled | 0.00 | 0.02 | 0.13 | 0.55 | 0.01 | 0.27 | 0.02 |

## Similarity of block outputs (linear CKA)

| | square | gsquare | scrambled |
|---|---|---|---|
| square | 0.21 | 0.14 | 0.11 |
| gsquare | 0.14 | 0.24 | 0.04 |
| scrambled | 0.11 | 0.04 | 0.27 |

## Geometric-square networks

| | grade 0 | grade 1 | grade 2 | grade 3 | grade 4 | grade 5 | grade 6 | grade 7 | grade 8 |
|---|---|---|---|---|---|---|---|---|---|
| embedding energy, trained | 0.004 | 0.031 | 0.110 | 0.219 | 0.273 | 0.218 | 0.110 | 0.031 | 0.004 |
| embedding energy, untrained | 0.004 | 0.031 | 0.110 | 0.218 | 0.273 | 0.218 | 0.111 | 0.031 | 0.004 |

| | trained | untrained |
|---|---|---|
| share of block output energy from products mixing a and b | 0.75 | 0.50 |
| effective rank of a token as a 16x16 matrix (16 for a rotor) | 5.5 | 7.8 |
