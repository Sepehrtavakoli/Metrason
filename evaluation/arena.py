"""Match play and performance indicators."""
from __future__ import annotations

import math
import time
from collections import Counter
from typing import Callable, Dict, List

from metrason import GameConfig, MetrasonEnv


def play_game(env: MetrasonEnv, agents: Dict[int, object], seed: int) -> Dict:
    """Play one game in `env`; agents = {1: orange_agent, 2: pink_agent}."""
    env.reset(seed=seed)
    per = {1: {"moves": 0, "nodes": 0, "time": 0.0, "cutoffs": 0, "depth": 0},
           2: {"moves": 0, "nodes": 0, "time": 0.0, "cutoffs": 0, "depth": 0}}
    done, info = False, {}
    while not done:
        p = env.current_player
        t0 = time.perf_counter()
        a = agents[p].choose_action(env.state)
        dt = time.perf_counter() - t0
        st = agents[p].last_stats
        per[p]["moves"] += 1
        per[p]["time"] += dt
        per[p]["nodes"] += st.get("nodes", 0)
        per[p]["cutoffs"] += st.get("cutoffs", 0)
        per[p]["depth"] += st.get("depth", 0)
        _, _, done, info = env.step(a)
    return {"winner": info["winner"], "reason": info["reason"],
            "plies": env.state.plies, "per": per}


def match(cfg: GameConfig, make_a: Callable, make_b: Callable, n_pairs: int,
          base_seed: int = 0) -> Dict:
    """A vs B over `n_pairs` hat layouts; every layout is played twice with colours swapped."""
    env = MetrasonEnv(cfg)
    g = env.game
    a, b = make_a(g, base_seed), make_b(g, base_seed + 1)
    w = d = l = 0
    reasons, plies = Counter(), []
    st = {"A": {"moves": 0, "nodes": 0, "time": 0.0, "cutoffs": 0, "depth": 0},
          "B": {"moves": 0, "nodes": 0, "time": 0.0, "cutoffs": 0, "depth": 0}}
    for k in range(n_pairs):
        for a_is_orange in (True, False):
            agents = {1: a, 2: b} if a_is_orange else {1: b, 2: a}
            r = play_game(env, agents, seed=base_seed + 1000 + k)
            a_col = 1 if a_is_orange else 2
            if r["winner"] == 0:
                d += 1
            elif r["winner"] == a_col:
                w += 1
            else:
                l += 1
            reasons[r["reason"]] += 1
            plies.append(r["plies"])
            for who, col in (("A", a_col), ("B", 3 - a_col)):
                for key in st[who]:
                    st[who][key] += r["per"][col][key]
    n = w + d + l
    score = (w + 0.5 * d) / n
    se = math.sqrt(max(score * (1 - score), 1e-9) / n)

    def summ(s):
        m = max(1, s["moves"])
        return {"nodes_per_move": s["nodes"] / m, "ms_per_move": 1000 * s["time"] / m,
                "avg_depth": s["depth"] / m,
                "cutoff_ratio": (s["cutoffs"] / s["nodes"]) if s["nodes"] else None}

    return {"A": a.name, "B": b.name, "games": n, "A_wins": w, "draws": d, "A_losses": l,
            "A_score": score, "A_score_ci95": [score - 1.96 * se, score + 1.96 * se],
            "avg_plies": sum(plies) / n, "end_reasons": dict(reasons),
            "A_stats": summ(st["A"]), "B_stats": summ(st["B"])}
