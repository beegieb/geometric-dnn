Fresh seeds only. A dash marks a fraction that was not run because no selection run held at the next larger one.

## Smallest training fraction at which every seed held (and at all larger fractions)

- square: none
- relu: none
- gsquare: 0.4
- scrambled: 0.5

## Seeds holding 99% test accuracy (median step from which they held), by training fraction

| arm | 0.5 | 0.4 |
|---|---|---|
| square | 4/7 (2175) | 0/7 |
| relu | 0/7 | - |
| gsquare | 7/7 (150) | 7/7 (300) |
| scrambled | 7/7 (1150) | 4/7 (2750) |

## Mean final test accuracy

| arm | 0.5 | 0.4 |
|---|---|---|
| square | 0.990 | 0.959 |
| relu | 0.681 | - |
| gsquare | 1.000 | 1.000 |
| scrambled | 1.000 | 0.978 |

## Chosen lr, wd

| arm | 0.5 | 0.4 |
|---|---|---|
| square | 0.01, 1 | 0.01, 1 |
| relu | 0.1, 0.1 | - |
| gsquare | 0.3, 3 | 0.3, 3 |
| scrambled | 0.3, 0.3 | 0.3, 1 |
