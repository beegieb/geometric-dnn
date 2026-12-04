Fresh seeds only. A dash marks a fraction that was not run because no selection run held at the next larger one.

## Smallest training fraction at which every seed held (and at all larger fractions)

- square: 0.125
- relu: 0.25
- gsquare: 0.25
- scrambled: 0.25

## Seeds holding 99% test accuracy (median step from which they held), by training fraction

| arm | 0.3 | 0.25 | 0.2 | 0.175 | 0.15 | 0.125 | 0.1 |
|---|---|---|---|---|---|---|---|
| square | 7/7 (250) | 7/7 (200) | 7/7 (500) | 7/7 (900) | 7/7 (1550) | 7/7 (3400) | 0/7 |
| relu | 7/7 (700) | 7/7 (1050) | 0/7 | - | - | - | - |
| gsquare | 7/7 (300) | 7/7 (700) | 5/7 (3300) | 0/7 | - | - | - |
| scrambled | 7/7 (650) | 7/7 (1300) | 6/7 (8325) | 0/7 | - | - | - |

## Mean final test accuracy

| arm | 0.3 | 0.25 | 0.2 | 0.175 | 0.15 | 0.125 | 0.1 |
|---|---|---|---|---|---|---|---|
| square | 1.000 | 1.000 | 1.000 | 1.000 | 0.995 | 0.997 | 0.860 |
| relu | 1.000 | 1.000 | 0.941 | - | - | - | - |
| gsquare | 1.000 | 1.000 | 0.983 | 0.658 | - | - | - |
| scrambled | 1.000 | 1.000 | 0.950 | 0.011 | - | - | - |

## Chosen lr, wd

| arm | 0.3 | 0.25 | 0.2 | 0.175 | 0.15 | 0.125 | 0.1 |
|---|---|---|---|---|---|---|---|
| square | 0.01, 3 | 0.3, 3 | 0.3, 3 | 0.01, 3 | 0.1, 1 | 0.03, 3 | 0.01, 3 |
| relu | 0.1, 1 | 0.1, 1 | 0.1, 0.3 | - | - | - | - |
| gsquare | 0.3, 1 | 0.1, 1 | 0.1, 0.3 | 0.3, 1 | - | - | - |
| scrambled | 0.3, 1 | 0.3, 1 | 0.3, 0.3 | 0.3, 1 | - | - | - |
