"""State features and evaluation functions (hand-crafted and learned).

All features are computed from the point of view of `player`, so a single
linear model serves both colours (value > 0 means good for `player`).
"""
from __future__ import annotations

import json
from typing import List, Optional, Sequence

from .game import MetrasonGame, State

FEATURE_NAMES = [
    "bias",
    "hats_diff",        # (own - opponent hats, wall + reserve) / hats needed
    "wall_hat_diff",    # own - opponent hats currently on the wall / num hats
    "top_lead",         # +1 only own bricks in tallest row, -1 only opponent, 0 mixed
    "top_count_diff",   # (own - opp bricks in tallest row) / row capacity
    "top_height",       # tallest row / width
    "bricks_diff",      # (own - opp bricks) / total cells
    "capture_threat",   # (#free hats capturable right now) * (+1 mover / -1 other)
    "n_place",          # number of legal brick slots / width
    "parity",           # parity of legal slots, signed by who is to move
    "tempo",            # +1 if `player` is to move else -1
]


def extract_features(game: MetrasonGame, state: State, player: int,
                     placements: Optional[list] = None) -> List[float]:
    W = game.W
    opp = 3 - player
    if placements is None:
        placements = game.placements(state)
    need = game.need
    sgn = 1.0 if state.player == player else -1.0

    hats_diff = (game.hats_owned(state, player) - game.hats_owned(state, opp)) / need
    wall_diff = (game.wall_hats(state, player) - game.wall_hats(state, opp)) / max(1, game.cfg.num_hats)

    top = game.top_row(state)
    if top >= 0:
        row = state.bricks[top]
        own_t, opp_t = row.count(player), row.count(opp)
        lead = 1.0 if own_t and not opp_t else (-1.0 if opp_t and not own_t else 0.0)
        top_cnt = (own_t - opp_t) / (W - top)
    else:
        lead, top_cnt = 0.0, 0.0

    own_b = sum(r.count(player) for r in state.bricks)
    opp_b = sum(r.count(opp) for r in state.bricks)
    bricks_diff = (own_b - opp_b) / game.cfg.total_cells

    inside, margin = game.capture_spots(state)
    pset = set(placements)
    prow = {r for r, _ in placements}
    cap = sum(1 for c in inside if c in pset) + sum(1 for r in margin if r in prow)
    capture = sgn * cap / max(1, game.cfg.num_hats)

    n = len(placements)
    parity = sgn * (1.0 if n % 2 == 1 else -1.0)

    return [1.0, hats_diff, wall_diff, lead, top_cnt, (top + 1) / W,
            bricks_diff, capture, n / W, parity, sgn]


class LinearEval:
    """value(state, player) = clip(w . features, -clip, clip)."""

    def __init__(self, game: MetrasonGame, weights: Sequence[float], clip: float = 0.99,
                 name: str = "linear"):
        if len(weights) != len(FEATURE_NAMES):
            raise ValueError("weights/feature mismatch")
        self.game, self.w, self.clip, self.name = game, list(weights), clip, name

    def evaluate(self, state: State, player: int) -> float:
        f = extract_features(self.game, state, player)
        v = sum(a * b for a, b in zip(self.w, f))
        return max(-self.clip, min(self.clip, v))

    __call__ = evaluate


# Hand-tuned weights, in the order of FEATURE_NAMES.
HAND_WEIGHTS = [0.0, 1.2, 0.1, 0.5, 0.2, 0.0, 0.1, 0.4, 0.0, 0.1, 0.05]


class HandcraftedEval(LinearEval):
    def __init__(self, game: MetrasonGame):
        super().__init__(game, HAND_WEIGHTS, name="handcrafted")


def load_linear_eval(game: MetrasonGame, path: str) -> LinearEval:
    with open(path) as f:
        data = json.load(f)
    assert data["feature_names"] == FEATURE_NAMES, "feature set changed; retrain the model"
    return LinearEval(game, data["weights"], name="learned")
