Fresh seeds only. A dash marks a fraction that was not run because no selection run held at the next larger one.

## Smallest training fraction at which every seed held (and at all larger fractions)

- square: none
- relu: none
- gsquare: 0.3
- scrambled: 0.4

## Seeds holding 99% test accuracy (median step from which they held), by training fraction

| arm | 0.5 | 0.4 | 0.35 | 0.3 | 0.25 | 0.2 |
|---|---|---|---|---|---|---|
| square | 0/7 | - | - | - | - | - |
| relu | 0/7 | - | - | - | - | - |
| gsquare | 7/7 (200) | 7/7 (400) | 7/7 (550) | 7/7 (950) | 6/7 (3725) | 0/7 |
| scrambled | 7/7 (1500) | 7/7 (4350) | 0/7 | - | - | - |

## Mean final test accuracy

| arm | 0.5 | 0.4 | 0.35 | 0.3 | 0.25 | 0.2 |
|---|---|---|---|---|---|---|
| square | 0.737 | - | - | - | - | - |
| relu | 0.192 | - | - | - | - | - |
| gsquare | 1.000 | 1.000 | 1.000 | 1.000 | 0.859 | 0.004 |
| scrambled | 1.000 | 1.000 | 0.432 | - | - | - |

## Chosen lr, wd

| arm | 0.5 | 0.4 | 0.35 | 0.3 | 0.25 | 0.2 |
|---|---|---|---|---|---|---|
| square | 0.01, 3 | - | - | - | - | - |
| relu | 0.3, 0.3 | - | - | - | - | - |
| gsquare | 0.3, 1 | 0.3, 1 | 0.3, 1 | 0.3, 1 | 0.3, 1 | 0.3, 0.3 |
| scrambled | 0.3, 0.3 | 0.3, 0.3 | 0.3, 1 | - | - | - |
