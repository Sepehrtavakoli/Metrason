# Evaluation results (auto-generated)

Score = (wins + 0.5 draws) / games of the first agent (A); every hat layout is played twice with colours swapped. W/D/L are from A's point of view.


## Board proposed-21x5

| A | B | games | W/D/L | score A [95% CI] | avg plies | nodes/move (A) | ms/move (A) |
|---|---|---|---|---|---|---|---|
| AB(d=3,hand) | Random | 30 | 30/0/0 | 1.000 [1.00, 1.00] | 154.4 | 190 | 7.48 |
| AB(d=3,hand) | Greedy | 30 | 30/0/0 | 1.000 [1.00, 1.00] | 138.5 | 179 | 8.18 |
| AB(d=3,learned) | Random | 30 | 30/0/0 | 1.000 [1.00, 1.00] | 139.5 | 238 | 11.76 |
| AB(d=3,learned) | Greedy | 30 | 30/0/0 | 1.000 [1.00, 1.00] | 142.6 | 220 | 11.99 |
| AB(d=3,learned) | AB(d=3,hand) | 30 | 22/0/8 | 0.733 [0.58, 0.89] | 168.2 | 244 | 10.00 |
| AB(d=4,hand) | AB(d=2,hand) | 30 | 15/0/15 | 0.500 [0.32, 0.68] | 162.8 | 563 | 23.89 |
| AB(d=3,hand) | AB(d=1,hand) | 30 | 30/0/0 | 1.000 [1.00, 1.00] | 138.8 | 154 | 6.74 |

**Pruning ablation (depth 3):**

| variant | avg nodes | avg ms | node reduction |
|---|---|---|---|
| minimax (no pruning) | 3196 | 122.1 | 0.0% |
| alpha-beta | 1506 | 55.4 | 52.9% |
| alpha-beta + ordering | 306 | 9.4 | 90.4% |
| alpha-beta + ordering + TT + ID | 361 | 19.3 | 88.7% |

Branching factor: avg 7.4, max 24, avg game length 170.6 plies.
