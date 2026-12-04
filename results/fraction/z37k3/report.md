Fresh seeds only. A dash marks a fraction that was not run because no selection run held at the next larger one.

## Smallest training fraction at which every seed held (and at all larger fractions)

- square: none
- relu: none
- gsquare: 0.3
- scrambled: 0.4

## Seeds holding 99% test accuracy (median step from which they held), by training fraction

| arm | 0.5 | 0.4 | 0.35 | 0.3 | 0.25 | 0.2 |
|---|---|---|---|---|---|---|
| square | 2/7 (8275) | 0/7 | - | - | - | - |
| relu | 0/7 | - | - | - | - | - |
| gsquare | 7/7 (200) | 7/7 (300) | 7/7 (450) | 7/7 (800) | 6/7 (1575) | 0/7 |
| scrambled | 7/7 (1050) | 7/7 (2050) | 6/7 (4525) | 0/7 | - | - |

## Mean final test accuracy

| arm | 0.5 | 0.4 | 0.35 | 0.3 | 0.25 | 0.2 |
|---|---|---|---|---|---|---|
| square | 0.988 | 0.936 | - | - | - | - |
| relu | 0.710 | - | - | - | - | - |
| gsquare | 1.000 | 1.000 | 1.000 | 1.000 | 0.993 | 0.095 |
| scrambled | 0.999 | 1.000 | 0.997 | 0.441 | - | - |

## Chosen lr, wd

| arm | 0.5 | 0.4 | 0.35 | 0.3 | 0.25 | 0.2 |
|---|---|---|---|---|---|---|
| square | 0.01, 1 | 0.01, 1 | - | - | - | - |
| relu | 0.1, 0.1 | - | - | - | - | - |
| gsquare | 0.3, 1 | 0.3, 1 | 0.3, 1 | 0.3, 1 | 0.3, 1 | 0.03, 3 |
| scrambled | 0.3, 1 | 0.3, 0.3 | 0.3, 0.3 | 0.3, 1 | - | - |
