"""Interactive demo: Alpha-Beta agent vs human / random / greedy agent.

Examples (run from the project root):
    python -m demo.play_demo                          # you (orange) vs Alpha-Beta (pink)
    python -m demo.play_demo --p1 alphabeta --p2 random --watch
    python -m demo.play_demo --p1 alphabeta --p2 greedy --width 21 --hats 5 --watch

Move syntax (rows/indices as printed on the board, row 0 = ground):
    b ROW IDX   add a brick            e.g.  b 0 3
    h ROW IDX   add a brick + put a hat from your reserve on it
    t ROW IDX   take your own hat off the brick at ROW IDX into your reserve
    l  list legal moves,   q  quit
"""
from __future__ import annotations

import argparse
import os
import sys
import time

from metrason import (AlphaBetaAgent, GameConfig, GreedyAgent, HandcraftedEval,
                      MetrasonEnv, RandomAgent)
from metrason.features import load_linear_eval
from metrason.game import KIND_NAMES, PLACE, PLACE_HAT, TAKE

NAMES = {1: "orange", 2: "pink"}
KINDS = {"b": PLACE, "t": TAKE, "h": PLACE_HAT}


class HumanAgent:
    name = "Human"

    def __init__(self, game):
        self.game, self.last_stats = game, {"nodes": 0}

    def choose_action(self, state):
        acts = set(self.game.actions(state))
        while True:
            raw = input("your move > ").strip().lower().split()
            if raw and raw[0] == "q":
                sys.exit(0)
            if raw and raw[0] == "l":
                print("legal:", ", ".join(sorted(self.game.action_str(a) for a in acts)))
                continue
            try:
                a = (KINDS[raw[0]], int(raw[1]), int(raw[2]))
            except (KeyError, IndexError, ValueError):
                print("syntax: b|h|t ROW IDX   (l = list, q = quit)")
                continue
            if a in acts:
                return a
            print("illegal move; type 'l' to list legal moves")


def build_agent(kind, game, args, seed):
    if args.eval == "learned" and os.path.exists(args.model):
        ev = load_linear_eval(game, args.model)
    else:
        ev = HandcraftedEval(game)
    if kind == "human":
        return HumanAgent(game)
    if kind == "random":
        return RandomAgent(game, seed=seed)
    if kind == "greedy":
        return GreedyAgent(game, ev, seed=seed)
    return AlphaBetaAgent(game, ev, depth=args.depth, seed=seed, time_limit=args.time_limit)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--p1", default="human", choices=["human", "random", "greedy", "alphabeta"])
    ap.add_argument("--p2", default="alphabeta", choices=["human", "random", "greedy", "alphabeta"])
    ap.add_argument("--width", type=int, default=9)
    ap.add_argument("--hats", type=int, default=3)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--time-limit", type=float, default=None, help="seconds per Alpha-Beta move")
    ap.add_argument("--eval", default="learned", choices=["hand", "learned"])
    ap.add_argument("--model", default="models/linear_eval.json")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--watch", action="store_true", help="pause between moves (agent vs agent)")
    args = ap.parse_args()

    cfg = GameConfig(width=args.width, num_hats=args.hats, hat_row_max=max(2, args.width // 2 + 1))
    env = MetrasonEnv(cfg)
    env.reset(seed=args.seed)
    agents = {1: build_agent(args.p1, env.game, args, args.seed),
              2: build_agent(args.p2, env.game, args, None if args.seed is None else args.seed + 1)}
    print(f"orange: {agents[1].name} | pink: {agents[2].name}\n")
    done = False
    while not done:
        print(env.render())
        p = env.current_player
        t0 = time.perf_counter()
        action = agents[p].choose_action(env.state)
        dt = time.perf_counter() - t0
        st = agents[p].last_stats
        extra = f" (nodes={st['nodes']}, {1000 * dt:.0f} ms)" if st.get("nodes") else ""
        print(f"\n{NAMES[p]} [{agents[p].name}] plays: {env.game.action_str(action)}{extra}\n")
        _, _, done, info = env.step(action)
        if args.watch:
            time.sleep(0.4)
    print(env.render())
    w = info["winner"]
    print("\nResult:", "draw" if w == 0 else f"{NAMES[w]} ({agents[w].name}) wins", f"- reason: {info['reason']}")


if __name__ == "__main__":
    main()
