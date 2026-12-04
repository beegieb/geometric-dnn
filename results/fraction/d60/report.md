Fresh seeds only. A dash marks a fraction that was not run because no selection run held at the next larger one.

## Smallest training fraction at which every seed held (and at all larger fractions)

- square: 0.2
- relu: 0.25
- gsquare: none
- scrambled: 0.25

## Seeds holding 99% test accuracy (median step from which they held), by training fraction

| arm | 0.5 | 0.4 | 0.35 | 0.3 | 0.25 | 0.2 |
|---|---|---|---|---|---|---|
| square | 7/7 (100) | 7/7 (150) | 7/7 (200) | 7/7 (200) | 7/7 (200) | 7/7 (300) |
| relu | 7/7 (150) | 7/7 (350) | 7/7 (400) | 7/7 (500) | 7/7 (850) | 4/7 (6450) |
| gsquare | 5/7 (100) | 7/7 (200) | 7/7 (300) | 7/7 (400) | 6/7 (925) | 0/7 |
| scrambled | 7/7 (200) | 7/7 (300) | 7/7 (500) | 7/7 (850) | 7/7 (1850) | 0/7 |

## Mean final test accuracy

| arm | 0.5 | 0.4 | 0.35 | 0.3 | 0.25 | 0.2 |
|---|---|---|---|---|---|---|
| square | 0.999 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| relu | 1.000 | 1.000 | 0.999 | 1.000 | 1.000 | 0.990 |
| gsquare | 0.867 | 1.000 | 1.000 | 0.997 | 0.998 | 0.849 |
| scrambled | 1.000 | 0.999 | 1.000 | 1.000 | 1.000 | 0.395 |

## Chosen lr, wd

| arm | 0.5 | 0.4 | 0.35 | 0.3 | 0.25 | 0.2 |
|---|---|---|---|---|---|---|
| square | 0.3, 0.3 | 0.1, 1 | 0.1, 1 | 0.03, 1 | 0.3, 3 | 0.3, 3 |
| relu | 0.03, 3 | 0.03, 1 | 0.03, 3 | 0.1, 1 | 0.1, 1 | 0.1, 0.3 |
| gsquare | 0.3, 3 | 0.3, 1 | 0.3, 1 | 0.3, 1 | 0.1, 1 | 0.3, 1 |
| scrambled | 0.3, 1 | 0.3, 1 | 0.3, 1 | 0.3, 1 | 0.3, 1 | 0.3, 1 |
