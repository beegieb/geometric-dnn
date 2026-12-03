Fresh seeds only. A dash marks a fraction that was not run because no selection run held at the next larger one.

## Smallest training fraction at which every seed held (and at all larger fractions)

- square: 0.35
- relu: 0.35
- gsquare: 0.4
- scrambled: 0.35

## Seeds holding 99% test accuracy (median step from which they held), by training fraction

| arm | 0.5 | 0.4 | 0.35 |
|---|---|---|---|
| square | 7/7 (150) | 7/7 (200) | 7/7 (200) |
| relu | 7/7 (200) | 7/7 (350) | 7/7 (600) |
| gsquare | 7/7 (100) | 7/7 (150) | 2/7 (150) |
| scrambled | 7/7 (150) | 7/7 (300) | 7/7 (350) |

## Mean final test accuracy

| arm | 0.5 | 0.4 | 0.35 |
|---|---|---|---|
| square | 1.000 | 1.000 | 1.000 |
| relu | 1.000 | 1.000 | 1.000 |
| gsquare | 1.000 | 1.000 | 0.895 |
| scrambled | 1.000 | 0.998 | 1.000 |

## Chosen lr, wd

| arm | 0.5 | 0.4 | 0.35 |
|---|---|---|---|
| square | 0.1, 1 | 0.01, 3 | 0.03, 1 |
| relu | 0.03, 3 | 0.03, 3 | 0.03, 1 |
| gsquare | 0.1, 3 | 0.3, 1 | 0.3, 3 |
| scrambled | 0.3, 1 | 0.3, 3 | 0.3, 1 |
