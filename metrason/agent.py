"""Agents. They depend only on the rules (`MetrasonGame`) and a `State`,
never on the environment (`MetrasonEnv`).

Interface: `agent.choose_action(state) -> action`, plus `agent.name` and
`agent.last_stats` (dict with at least "nodes").
"""
from __future__ import annotations

import random
import time
from typing import Callable, Optional

from .game import PLACE, PLACE_HAT, TAKE, Action, MetrasonGame, State

INF = float("inf")
EXACT, LOWER, UPPER = 0, 1, 2


class _Abort(Exception):
    """Raised inside the search when the time/node budget is exhausted."""


class RandomAgent:
    def __init__(self, game: MetrasonGame, seed: Optional[int] = None, name: str = "Random"):
        self.game, self.rng, self.name = game, random.Random(seed), name
        self.last_stats = {"nodes": 0}

    def choose_action(self, state: State) -> Action:
        return self.rng.choice(self.game.actions(state))


class GreedyAgent:
    """One-ply lookahead: picks the action with the best evaluation of the successor."""

    def __init__(self, game: MetrasonGame, eval_fn, seed: Optional[int] = None,
                 name: str = "Greedy"):
        self.game, self.eval_fn, self.rng, self.name = game, eval_fn, random.Random(seed), name
        self.last_stats = {"nodes": 0}

    def choose_action(self, state: State) -> Action:
        p = state.player
        best, cands = -INF, []
        acts = self.game.actions(state)
        for a in acts:
            ns = self.game.result(state, a)
            o = self.game.outcome(ns)
            if o is None:
                v = self.eval_fn.evaluate(ns, p)
            else:
                v = 0.0 if o == 0 else (2.0 if o == p else -2.0)
            if v > best + 1e-12:
                best, cands = v, [a]
            elif abs(v - best) <= 1e-12:
                cands.append(a)
        self.last_stats = {"nodes": len(acts)}
        return self.rng.choice(cands)


class AlphaBetaAgent:
    """Depth-limited alpha-beta search (negamax formulation).

    Turns strictly alternate, so `value(s) = max_a -value(result(s, a))` is
    exactly minimax with alpha-beta pruning, written in the compact negamax
    form. Values are always from the point of view of the player to move.

    Options (used in the ablation experiments):
      use_pruning   : False -> plain minimax (no cut-offs, no TT)
      use_ordering  : move ordering (TT move, captures, higher rows first)
      use_tt        : transposition table
      iterative     : iterative deepening (depth 1..depth)
      time_limit    : seconds per move (needs iterative=True to be useful)
      node_limit    : maximum nodes per move
    """

    def __init__(self, game: MetrasonGame, eval_fn, depth: int = 3,
                 use_pruning: bool = True, use_ordering: bool = True,
                 use_tt: bool = True, iterative: bool = True,
                 time_limit: Optional[float] = None, node_limit: Optional[int] = None,
                 seed: Optional[int] = None, name: Optional[str] = None):
        self.game, self.eval_fn, self.depth = game, eval_fn, depth
        self.use_pruning = use_pruning
        self.use_ordering = use_ordering
        self.use_tt = use_tt and use_pruning
        self.iterative = iterative
        self.time_limit, self.node_limit = time_limit, node_limit
        self.rng = random.Random(seed)
        self.name = name or f"AlphaBeta(d={depth},{getattr(eval_fn, 'name', 'eval')})"
        self.last_stats = {"nodes": 0}
        self.tt: dict = {}
        self.nodes = self.cutoffs = 0
        self._deadline = None

    # ------------------------------------------------------------------ public
    def choose_action(self, state: State) -> Action:
        t0 = time.perf_counter()
        self.tt.clear()
        self.nodes = self.cutoffs = 0
        self._deadline = t0 + self.time_limit if self.time_limit else None
        acts = self.game.actions(state)
        if len(acts) == 1:
            self.last_stats = {"nodes": 1, "cutoffs": 0, "depth": 0, "value": None,
                               "time": time.perf_counter() - t0}
            return acts[0]
        self.rng.shuffle(acts)                      # random tie-breaking at the root
        best_action, best_value, reached = acts[0], 0.0, 0
        depths = range(1, self.depth + 1) if self.iterative else [self.depth]
        for d in depths:
            try:
                a, v = self._root(state, acts, d)
            except _Abort:
                break
            best_action, best_value, reached = a, v, d
            acts.remove(a)
            acts.insert(0, a)                       # best move first in the next iteration
            if abs(v) > 1.0:                        # forced win/loss found
                break
        self.last_stats = {"nodes": self.nodes, "cutoffs": self.cutoffs, "depth": reached,
                           "value": best_value, "time": time.perf_counter() - t0}
        return best_action

    # ------------------------------------------------------------------ search
    def _root(self, state: State, acts, depth: int):
        alpha, beta = -INF, INF
        best_a, best_v = None, -INF
        ordered = self._order(state, acts, acts[0] if self.iterative and depth > 1 else None)
        for a in ordered:
            v = -self._search(self.game.result(state, a), depth - 1, -beta, -alpha)
            if v > best_v:
                best_v, best_a = v, a
            if best_v > alpha:
                alpha = best_v
        return best_a, best_v

    def _search(self, state: State, depth: int, alpha: float, beta: float) -> float:
        self.nodes += 1
        if self.node_limit and self.nodes > self.node_limit:
            raise _Abort
        if self._deadline and (self.nodes & 255) == 0 and time.perf_counter() > self._deadline:
            raise _Abort
        alpha0 = alpha
        key, tt_move = None, None
        if self.use_tt:
            key = state.key()
            e = self.tt.get(key)
            if e is not None:
                tt_move = e[3]
                if e[0] >= depth:
                    if e[1] == EXACT:
                        return e[2]
                    if e[1] == LOWER and e[2] > alpha:
                        alpha = e[2]
                    elif e[1] == UPPER and e[2] < beta:
                        beta = e[2]
                    if alpha >= beta:
                        return e[2]
        acts = self.game.actions(state)
        if not acts:                                # terminal: exact value, prefer fast wins
            u = self.game.utility(state, state.player)
            return u * (1.0 + 0.001 * depth)
        if depth == 0:
            return self.eval_fn.evaluate(state, state.player)
        if self.use_ordering:
            acts = self._order(state, acts, tt_move)
        best, best_a = -INF, None
        for a in acts:
            v = -self._search(self.game.result(state, a), depth - 1, -beta, -alpha)
            if v > best:
                best, best_a = v, a
            if best > alpha:
                alpha = best
            if self.use_pruning and alpha >= beta:
                self.cutoffs += 1
                break
        if self.use_tt:
            flag = UPPER if best <= alpha0 else (LOWER if best >= beta else EXACT)
            self.tt[key] = (depth, flag, best, best_a)
        return best

    def _order(self, state: State, acts, tt_move):
        if not self.use_ordering:
            return acts
        inside, margin = self.game.capture_spots(state)
        mrows = set(margin)

        def score(a):
            k, r, i = a
            if a == tt_move:
                return 100.0
            if k == PLACE:
                if (r, i) in inside or r in mrows:
                    return 10.0 + r                 # hat capture
                return 2.0 + r / 100.0
            if k == PLACE_HAT:
                return 1.5 + r / 100.0
            return 0.0                              # TAKE
        return sorted(acts, key=score, reverse=True)
