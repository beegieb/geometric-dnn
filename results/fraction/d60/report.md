Fresh seeds only. A dash marks a fraction that was not run because no selection run held at the next larger one.

## Smallest training fraction at which every seed held (and at all larger fractions)

- square: 0.4
- relu: 0.4
- gsquare: none
- scrambled: 0.4

## Seeds holding 99% test accuracy (median step from which they held), by training fraction

| arm | 0.5 | 0.4 |
|---|---|---|
| square | 7/7 (100) | 7/7 (150) |
| relu | 7/7 (150) | 7/7 (350) |
| gsquare | 5/7 (100) | 7/7 (200) |
| scrambled | 7/7 (200) | 7/7 (300) |

## Mean final test accuracy

| arm | 0.5 | 0.4 |
|---|---|---|
| square | 0.999 | 1.000 |
| relu | 1.000 | 1.000 |
| gsquare | 0.867 | 1.000 |
| scrambled | 1.000 | 0.999 |

## Chosen lr, wd

| arm | 0.5 | 0.4 |
|---|---|---|
| square | 0.3, 0.3 | 0.1, 1 |
| relu | 0.03, 3 | 0.03, 1 |
| gsquare | 0.3, 3 | 0.3, 1 |
| scrambled | 0.3, 1 | 0.3, 1 |
