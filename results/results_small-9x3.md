# Evaluation results (auto-generated)

Score = (wins + 0.5 draws) / games of the first agent (A); every hat layout is played twice with colours swapped. W/D/L are from A's point of view.


## Board small-9x3

| A | B | games | W/D/L | score A [95% CI] | avg plies | nodes/move (A) | ms/move (A) |
|---|---|---|---|---|---|---|---|
| AB(d=3,hand) | Random | 200 | 198/0/2 | 0.990 [0.98, 1.00] | 31.4 | 63 | 1.21 |
| AB(d=3,hand) | Greedy | 200 | 197/0/3 | 0.985 [0.97, 1.00] | 32.0 | 63 | 1.24 |
| AB(d=3,learned) | Random | 200 | 199/1/0 | 0.998 [0.99, 1.00] | 30.4 | 64 | 1.24 |
| AB(d=3,learned) | Greedy | 200 | 198/0/2 | 0.990 [0.98, 1.00] | 31.3 | 68 | 1.19 |
| AB(d=3,learned) | AB(d=3,hand) | 200 | 118/0/82 | 0.590 [0.52, 0.66] | 33.8 | 62 | 0.95 |
| AB(d=4,hand) | AB(d=2,hand) | 200 | 130/0/70 | 0.650 [0.58, 0.72] | 33.9 | 129 | 1.80 |
| AB(d=3,hand) | AB(d=1,hand) | 200 | 193/0/7 | 0.965 [0.94, 0.99] | 33.3 | 61 | 1.04 |

**Pruning ablation (depth 3):**

| variant | avg nodes | avg ms | node reduction |
|---|---|---|---|
| minimax (no pruning) | 163 | 2.9 | 0.0% |
| alpha-beta | 98 | 1.7 | 39.8% |
| alpha-beta + ordering | 48 | 0.9 | 70.7% |
| alpha-beta + ordering + TT + ID | 67 | 1.3 | 58.6% |

Branching factor: avg 4.3, max 10, avg game length 33.0 plies.
