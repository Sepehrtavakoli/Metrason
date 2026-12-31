"""Runs the experiments and writes results/results_<boards>.json and .md.

    python -m evaluation.run_evaluation --pairs 50 --boards small original proposed
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

from evaluation.arena import match
from metrason import (AlphaBetaAgent, GameConfig, GreedyAgent, HandcraftedEval,
                      MetrasonEnv, RandomAgent, ORIGINAL_CONFIG, PROPOSED_CONFIG)
from metrason.features import load_linear_eval

MODEL = "models/linear_eval.json"


def ab(depth, learned=False, **kw):
    def make(g, seed):
        ev = load_linear_eval(g, MODEL) if learned else HandcraftedEval(g)
        tag = "learned" if learned else "hand"
        return AlphaBetaAgent(g, ev, depth=depth, seed=seed, name=f"AB(d={depth},{tag})", **kw)
    return make


def greedy(g, seed):
    return GreedyAgent(g, HandcraftedEval(g), seed=seed)


def rand(g, seed):
    return RandomAgent(g, seed=seed)


def pruning_experiment(cfg: GameConfig, depth: int, n_positions: int, seed: int = 0):
    """Nodes/time of minimax vs alpha-beta variants on the same random mid-game positions."""
    env = MetrasonEnv(cfg)
    g = env.game
    ev = HandcraftedEval(g)
    rng = random.Random(seed)
    positions = []
    for k in range(n_positions):
        s = env.reset(seed=seed + k)
        for _ in range(rng.randint(6, 20)):
            acts = g.actions(s)
            if not acts:
                break
            s = g.result(s, rng.choice(acts))
        if g.actions(s):
            positions.append(s)
    variants = {
        "minimax (no pruning)": dict(use_pruning=False, use_ordering=False, use_tt=False, iterative=False),
        "alpha-beta": dict(use_pruning=True, use_ordering=False, use_tt=False, iterative=False),
        "alpha-beta + ordering": dict(use_pruning=True, use_ordering=True, use_tt=False, iterative=False),
        "alpha-beta + ordering + TT + ID": dict(use_pruning=True, use_ordering=True, use_tt=True, iterative=True),
    }
    out = {}
    for name, kw in variants.items():
        agent = AlphaBetaAgent(g, ev, depth=depth, seed=0, **kw)
        nodes = 0
        t0 = time.perf_counter()
        for s in positions:
            agent.choose_action(s)
            nodes += agent.last_stats["nodes"]
        out[name] = {"positions": len(positions), "avg_nodes": nodes / len(positions),
                     "avg_ms": 1000 * (time.perf_counter() - t0) / len(positions)}
    base = out["minimax (no pruning)"]["avg_nodes"]
    for v in out.values():
        v["reduction_vs_minimax"] = 1 - v["avg_nodes"] / base
    return out


def branching_factor(cfg: GameConfig, n_games: int = 20):
    env = MetrasonEnv(cfg)
    g = env.game
    ag = AlphaBetaAgent(g, HandcraftedEval(g), depth=2, seed=0)
    sizes, lens = [], []
    for k in range(n_games):
        s = env.reset(seed=k)
        done = False
        while not done:
            sizes.append(len(g.actions(s)))
            a = ag.choose_action(s)
            s, _, done, _ = env.step(a)
        lens.append(env.state.plies)
    return {"avg_branching": sum(sizes) / len(sizes), "max_branching": max(sizes),
            "avg_game_length": sum(lens) / len(lens)}


def row(r):
    ci = r["A_score_ci95"]
    return (f"| {r['A']} | {r['B']} | {r['games']} | {r['A_wins']}/{r['draws']}/{r['A_losses']} | "
            f"{r['A_score']:.3f} [{ci[0]:.2f}, {ci[1]:.2f}] | {r['avg_plies']:.1f} | "
            f"{r['A_stats']['nodes_per_move']:.0f} | {r['A_stats']['ms_per_move']:.2f} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=50, help="hat layouts per match (x2 games)")
    ap.add_argument("--small", type=int, default=9, help="width of the quick benchmark board")
    ap.add_argument("--boards", nargs="+", default=["small", "original", "proposed"],
                    choices=["small", "original", "proposed"])
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    all_boards = {
        "small": (f"small-{a.small}x3", GameConfig(width=a.small, num_hats=3)),
        "original": ("original-15x3", ORIGINAL_CONFIG),
        "proposed": ("proposed-21x5", PROPOSED_CONFIG),
    }
    boards = dict(all_boards[b] for b in a.boards)
    matchups = [
        ("AB3-hand vs Random", ab(3), rand),
        ("AB3-hand vs Greedy", ab(3), greedy),
        ("AB3-learned vs Random", ab(3, True), rand),
        ("AB3-learned vs Greedy", ab(3, True), greedy),
        ("AB3-learned vs AB3-hand", ab(3, True), ab(3)),
        ("AB4-hand vs AB2-hand", ab(4), ab(2)),
        ("AB3-hand vs AB1-hand", ab(3), ab(1)),
    ]
    results = {"matches": {}, "pruning": {}, "branching": {}, "pairs": a.pairs}
    for bname, cfg in boards.items():
        pairs = a.pairs
        results["matches"][bname] = []
        for title, ma, mb in matchups:
            t0 = time.time()
            r = match(cfg, ma, mb, pairs, base_seed=7)
            r["title"] = title
            results["matches"][bname].append(r)
            print(f"[{bname}] {title}: score={r['A_score']:.3f} ({time.time() - t0:.1f}s)", flush=True)
        results["pruning"][bname] = pruning_experiment(cfg, depth=3, n_positions=30)
        results["branching"][bname] = branching_factor(cfg)
        print(f"[{bname}] pruning/branching done", flush=True)

    tag = "_".join(boards)
    with open(os.path.join(a.out, f"results_{tag}.json"), "w") as f:
        json.dump(results, f, indent=2)

    md = ["# Evaluation results (auto-generated)\n",
          "Score = (wins + 0.5 draws) / games of the first agent (A); every hat layout is played "
          "twice with colours swapped. W/D/L are from A's point of view.\n"]
    for bname, rs in results["matches"].items():
        md += [f"\n## Board {bname}\n",
               "| A | B | games | W/D/L | score A [95% CI] | avg plies | nodes/move (A) | ms/move (A) |",
               "|---|---|---|---|---|---|---|---|"]
        md += [row(r) for r in rs]
        md += ["\n**Pruning ablation (depth 3):**\n",
               "| variant | avg nodes | avg ms | node reduction |", "|---|---|---|---|"]
        for k, v in results["pruning"][bname].items():
            md.append(f"| {k} | {v['avg_nodes']:.0f} | {v['avg_ms']:.1f} | {100 * v['reduction_vs_minimax']:.1f}% |")
        b = results["branching"][bname]
        md.append(f"\nBranching factor: avg {b['avg_branching']:.1f}, max {b['max_branching']}, "
                  f"avg game length {b['avg_game_length']:.1f} plies.")
    with open(os.path.join(a.out, f"results_{tag}.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("written", a.out)


if __name__ == "__main__":
    main()
