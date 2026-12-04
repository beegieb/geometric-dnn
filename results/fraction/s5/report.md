Fresh seeds only. A dash marks a fraction that was not run because no selection run held at the next larger one.

## Smallest training fraction at which every seed held (and at all larger fractions)

- square: 0.4
- relu: none
- gsquare: 0.25
- scrambled: 0.3

## Seeds holding 99% test accuracy (median step from which they held), by training fraction

| arm | 0.4 | 0.35 | 0.3 | 0.25 | 0.2 | 0.175 |
|---|---|---|---|---|---|---|
| square | 7/7 (900) | 6/7 (1850) | 0/7 | - | - | - |
| relu | 0/7 | - | - | - | - | - |
| gsquare | 7/7 (200) | 7/7 (250) | 7/7 (400) | 7/7 (650) | 6/7 (2350) | 5/7 (5900) |
| scrambled | 7/7 (550) | 7/7 (950) | 7/7 (1800) | 0/7 | - | - |

## Mean final test accuracy

| arm | 0.4 | 0.35 | 0.3 | 0.25 | 0.2 | 0.175 |
|---|---|---|---|---|---|---|
| square | 0.996 | 0.993 | 0.973 | - | - | - |
| relu | 0.880 | - | - | - | - | - |
| gsquare | 1.000 | 1.000 | 1.000 | 0.999 | 0.993 | 0.823 |
| scrambled | 1.000 | 1.000 | 1.000 | 0.008 | - | - |

## Chosen lr, wd

| arm | 0.4 | 0.35 | 0.3 | 0.25 | 0.2 | 0.175 |
|---|---|---|---|---|---|---|
| square | 0.01, 3 | 0.01, 1 | 0.01, 1 | - | - | - |
| relu | 0.3, 0.3 | - | - | - | - | - |
| gsquare | 0.3, 3 | 0.3, 3 | 0.3, 3 | 0.3, 3 | 0.3, 3 | 0.3, 3 |
| scrambled | 0.3, 1 | 0.3, 1 | 0.3, 1 | 0.01, 10 | - | - |
