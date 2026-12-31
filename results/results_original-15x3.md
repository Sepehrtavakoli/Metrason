# Evaluation results (auto-generated)

Score = (wins + 0.5 draws) / games of the first agent (A); every hat layout is played twice with colours swapped. W/D/L are from A's point of view.


## Board original-15x3

| A | B | games | W/D/L | score A [95% CI] | avg plies | nodes/move (A) | ms/move (A) |
|---|---|---|---|---|---|---|---|
| AB(d=3,hand) | Random | 80 | 80/0/0 | 1.000 [1.00, 1.00] | 79.5 | 124 | 3.53 |
| AB(d=3,hand) | Greedy | 80 | 80/0/0 | 1.000 [1.00, 1.00] | 77.4 | 117 | 3.42 |
| AB(d=3,learned) | Random | 80 | 80/0/0 | 1.000 [1.00, 1.00] | 79.0 | 137 | 3.97 |
| AB(d=3,learned) | Greedy | 80 | 80/0/0 | 1.000 [1.00, 1.00] | 80.3 | 136 | 3.89 |
| AB(d=3,learned) | AB(d=3,hand) | 80 | 53/0/27 | 0.662 [0.56, 0.77] | 91.1 | 129 | 3.48 |
| AB(d=4,hand) | AB(d=2,hand) | 80 | 43/1/36 | 0.544 [0.43, 0.65] | 92.9 | 304 | 7.47 |
| AB(d=3,hand) | AB(d=1,hand) | 80 | 79/0/1 | 0.988 [0.96, 1.01] | 86.8 | 101 | 2.74 |

**Pruning ablation (depth 3):**

| variant | avg nodes | avg ms | node reduction |
|---|---|---|---|
| minimax (no pruning) | 939 | 27.1 | 0.0% |
| alpha-beta | 490 | 14.2 | 47.8% |
| alpha-beta + ordering | 159 | 4.5 | 83.0% |
| alpha-beta + ordering + TT + ID | 191 | 5.5 | 79.7% |

Branching factor: avg 6.0, max 15, avg game length 82.2 plies.
