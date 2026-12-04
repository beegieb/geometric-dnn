Fresh seeds only. A dash marks a fraction that was not run because no selection run held at the next larger one.

## Smallest training fraction at which every seed held (and at all larger fractions)

- square: 0.3
- relu: none
- gsquare: 0.3
- scrambled: 0.35

## Seeds holding 99% test accuracy (median step from which they held), by training fraction

| arm | 0.5 | 0.4 | 0.35 | 0.3 | 0.25 | 0.2 | 0.175 |
|---|---|---|---|---|---|---|---|
| square | 7/7 (300) | 7/7 (650) | 7/7 (900) | 7/7 (1400) | 0/7 | - | - |
| relu | 1/7 (6350) | - | - | - | - | - | - |
| gsquare | 7/7 (150) | 7/7 (300) | 7/7 (400) | 7/7 (800) | 5/7 (2300) | 1/7 (6300) | 0/7 |
| scrambled | 7/7 (350) | 7/7 (1100) | 7/7 (1550) | 6/7 (6875) | 0/7 | - | - |

## Mean final test accuracy

| arm | 0.5 | 0.4 | 0.35 | 0.3 | 0.25 | 0.2 | 0.175 |
|---|---|---|---|---|---|---|---|
| square | 0.997 | 1.000 | 1.000 | 0.998 | 0.983 | - | - |
| relu | 0.986 | - | - | - | - | - | - |
| gsquare | 1.000 | 1.000 | 1.000 | 0.998 | 0.899 | 0.455 | 0.323 |
| scrambled | 1.000 | 0.998 | 0.997 | 0.857 | 0.013 | - | - |

## Chosen lr, wd

| arm | 0.5 | 0.4 | 0.35 | 0.3 | 0.25 | 0.2 | 0.175 |
|---|---|---|---|---|---|---|---|
| square | 0.01, 3 | 0.01, 1 | 0.01, 1 | 0.01, 1 | 0.01, 1 | - | - |
| relu | 0.1, 0.1 | - | - | - | - | - | - |
| gsquare | 0.1, 3 | 0.3, 1 | 0.3, 1 | 0.3, 1 | 0.1, 3 | 0.3, 1 | 0.1, 3 |
| scrambled | 0.3, 1 | 0.3, 1 | 0.3, 1 | 0.3, 0.3 | 0.3, 1 | - | - |
