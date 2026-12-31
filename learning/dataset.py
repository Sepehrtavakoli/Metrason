"""Self-play data generation for learning the evaluation function.

Every position visited in a game is described by `extract_features` from the
point of view of the player to move; the label is the final result of that
game for the same player (+1 win, 0 draw, -1 loss).
"""
from __future__ import annotations

import random
from typing import List, Tuple

import numpy as np

from metrason import (AlphaBetaAgent, GameConfig, GreedyAgent, HandcraftedEval,
                      MetrasonEnv, RandomAgent, extract_features)


class EpsilonAgent:
    """Wraps an agent: with probability eps plays a uniformly random legal move."""

    def __init__(self, inner, game, eps: float, rng: random.Random):
        self.inner, self.game, self.eps, self.rng = inner, game, eps, rng
        self.name = f"eps{eps}-{inner.name}"
        self.last_stats = {"nodes": 0}

    def choose_action(self, state):
        if self.rng.random() < self.eps:
            return self.rng.choice(self.game.actions(state))
        return self.inner.choose_action(state)


def _make_agent(kind: str, game, rng: random.Random, eps: float):
    ev = HandcraftedEval(game)
    seed = rng.randrange(1 << 30)
    if kind == "random":
        return RandomAgent(game, seed=seed)
    if kind == "greedy":
        return EpsilonAgent(GreedyAgent(game, ev, seed=seed), game, eps, rng)
    depth = int(kind[-1])
    return EpsilonAgent(AlphaBetaAgent(game, ev, depth=depth, seed=seed), game, eps, rng)


def generate(configs: List[GameConfig], n_games: int, seed: int = 0, eps: float = 0.15,
             kinds=("random", "greedy", "ab1", "ab2")) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (X, y, game_ids)."""
    rng = random.Random(seed)
    X, y, gid = [], [], []
    for g_idx in range(n_games):
        cfg = configs[g_idx % len(configs)]
        env = MetrasonEnv(cfg)
        game = env.game
        agents = {1: _make_agent(rng.choice(kinds), game, rng, eps),
                  2: _make_agent(rng.choice(kinds), game, rng, eps)}
        env.reset(seed=rng.randrange(1 << 30))
        feats, movers = [], []
        done = False
        while not done:
            s = env.state
            feats.append(extract_features(game, s, s.player))
            movers.append(s.player)
            _, _, done, info = env.step(agents[s.player].choose_action(s))
        w = info["winner"]
        for f, m in zip(feats, movers):
            X.append(f)
            y.append(0.0 if w == 0 else (1.0 if w == m else -1.0))
            gid.append(g_idx)
    return np.array(X), np.array(y), np.array(gid)
