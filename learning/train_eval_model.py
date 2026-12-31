"""Learn the evaluation function by (ridge) linear regression.

    python -m learning.train_eval_model --games 600 --widths 7 9 --out models/linear_eval.json
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from learning.dataset import generate
from metrason import FEATURE_NAMES, GameConfig, MetrasonGame
from metrason.features import HAND_WEIGHTS


def ridge_fit(X: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Closed-form ridge regression; the bias (column 0) is not penalised."""
    reg = lam * np.eye(X.shape[1])
    reg[0, 0] = 0.0
    return np.linalg.solve(X.T @ X + reg, X.T @ y)


def metrics(X, y, w):
    pred = np.clip(X @ w, -0.99, 0.99)
    mse = float(np.mean((pred - y) ** 2))
    var = float(np.var(y)) or 1.0
    decisive = y != 0
    sign_acc = float(np.mean(np.sign(pred[decisive]) == np.sign(y[decisive]))) if decisive.any() else float("nan")
    return {"mse": mse, "r2": 1 - mse / var, "sign_accuracy": sign_acc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=600)
    ap.add_argument("--widths", type=int, nargs="+", default=[7, 9])
    ap.add_argument("--hats", type=int, default=3)
    ap.add_argument("--ridge", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="models/linear_eval.json")
    a = ap.parse_args()

    cfgs = [GameConfig(width=w, num_hats=a.hats, hat_row_max=max(2, w // 2 + 1)) for w in a.widths]
    t0 = time.time()
    X, y, gid = generate(cfgs, a.games, seed=a.seed)
    print(f"generated {len(y)} positions from {a.games} games in {time.time() - t0:.1f}s; "
          f"label mean={y.mean():.3f}")

    # split by GAME (no leakage between positions of the same game)
    test_games = set(range(0, a.games, 5))
    te = np.array([g in test_games for g in gid])
    Xtr, ytr, Xte, yte = X[~te], y[~te], X[te], y[te]

    w = ridge_fit(Xtr, ytr, a.ridge)
    hand = np.array(HAND_WEIGHTS)
    baseline = {"mse": float(np.mean((ytr.mean() - yte) ** 2))}
    report = {
        "train": metrics(Xtr, ytr, w), "test": metrics(Xte, yte, w),
        "test_handcrafted": metrics(Xte, yte, hand), "test_mean_baseline": baseline,
    }
    print(json.dumps(report, indent=2))
    for n, v in zip(FEATURE_NAMES, w):
        print(f"  {n:16s} {v:+.4f}")

    # final model: refit on all data
    w_all = ridge_fit(X, y, a.ridge)
    out = {"feature_names": FEATURE_NAMES, "weights": [float(v) for v in w_all],
           "meta": {"games": a.games, "positions": int(len(y)), "widths": a.widths,
                    "hats": a.hats, "ridge": a.ridge, "seed": a.seed, "report": report}}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    print("saved", a.out)


if __name__ == "__main__":
    main()
