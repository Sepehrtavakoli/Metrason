"""Rules of Metrason.

`MetrasonGame` is a *pure* rules engine: it never stores a current state. All
methods take a `State` and return new values, so agents can search with it
without any dependency on the simulation environment (`env.py`).

Coordinates
-----------
Row 0 is the ground and has `width` brick slots (index 0 .. width-1).
Row r has `width - r` slots; slot i of row r rests on slots i and i+1 of
row r-1 (half-brick offset masonry). Rows therefore form a pyramid.

Players are 1 (orange) and 2 (pink).
Actions are tuples `(kind, row, index)`:
    PLACE     (0): add a new brick at (row, index)
    TAKE      (1): remove the own hat sitting on brick (row, index) to the reserve
    PLACE_HAT (2): add a new brick at (row, index) and put a reserved hat on it
"""
from __future__ import annotations

import random
from typing import List, NamedTuple, Optional, Set, Tuple

from .config import GameConfig

PLACE, TAKE, PLACE_HAT = 0, 1, 2
KIND_NAMES = {PLACE: "B", TAKE: "T", PLACE_HAT: "H"}
ORANGE, PINK = 1, 2

Action = Tuple[int, int, int]


class State(NamedTuple):
    bricks: Tuple[Tuple[int, ...], ...]  # bricks[r][i] in {0, 1, 2}
    hats: Tuple[Tuple[int, ...], ...]    # owner of the hat on brick (r, i), 0 = none
    reserve: Tuple[int, int]             # hats in reserve of player 1 / 2
    free: Tuple[Tuple[int, int], ...]    # free hats in the sky as (row, index)
    player: int                          # player to move (1 or 2)
    plies: int                           # number of moves made so far

    def key(self):
        """Hashable key for transposition tables (ignores the ply counter)."""
        return self[:5]


def _set(t: Tuple[int, ...], i: int, v: int) -> Tuple[int, ...]:
    return t[:i] + (v,) + t[i + 1:]


class MetrasonGame:
    def __init__(self, config: Optional[GameConfig] = None):
        self.cfg = config or GameConfig()
        self.W = self.cfg.width
        self.need = self.cfg.hats_needed

    # ------------------------------------------------------------------ setup
    def initial_state(self, seed: Optional[int] = None,
                      free_hats: Optional[List[Tuple[int, int]]] = None) -> State:
        """Empty ground, random free hats, orange moves first."""
        W = self.W
        bricks = tuple(tuple([0] * (W - r)) for r in range(W))
        hats = tuple(tuple([0] * (W - r)) for r in range(W))
        if free_hats is None:
            free_hats = self._random_hats(random.Random(seed))
        return State(bricks, hats, (0, 0), tuple(sorted(free_hats)), ORANGE, 0)

    def _random_hats(self, rng: random.Random):
        cfg, W = self.cfg, self.W
        rmax = cfg.hat_row_max if cfg.hat_row_max is not None else W // 2 + 1
        rmax = max(1, min(rmax, W - 1))
        rmin = max(1, min(cfg.hat_row_min, rmax))
        hats = set()
        while len(hats) < cfg.num_hats:
            r = rng.randint(rmin, rmax)
            i = rng.randint(-cfg.hat_margin, W - 1 - r + cfg.hat_margin)
            hats.add((r, i))
        return list(hats)

    # ---------------------------------------------------------------- queries
    def hats_owned(self, state: State, player: int) -> int:
        """Hats owned by `player`: on the wall plus in the reserve."""
        return state.reserve[player - 1] + sum(row.count(player) for row in state.hats)

    def wall_hats(self, state: State, player: int) -> int:
        return sum(row.count(player) for row in state.hats)

    def height_leader(self, state: State) -> int:
        """Tallest-row rule: 1 or 2 if only that colour is in the tallest row, else 0."""
        for r in range(self.W - 1, -1, -1):
            row = state.bricks[r]
            if any(row):
                has1, has2 = 1 in row, 2 in row
                if has1 and not has2:
                    return ORANGE
                if has2 and not has1:
                    return PINK
                return 0
        return 0

    def top_row(self, state: State) -> int:
        for r in range(self.W - 1, -1, -1):
            if any(state.bricks[r]):
                return r
        return -1

    def placements(self, state: State) -> List[Tuple[int, int]]:
        """All legal brick positions (independent of the player)."""
        bricks, hats = state.bricks, state.hats
        strict = self.cfg.hat_blocks_support
        out = []
        for r in range(self.W):
            if r > 0 and not any(bricks[r - 1]):
                break
            row, hr = bricks[r], hats[r]
            n = len(row)
            if r > 0:
                below, hb = bricks[r - 1], hats[r - 1]
            for i in range(n):
                if row[i]:
                    continue
                if r > 0:
                    if not (below[i] and below[i + 1]):
                        continue            # needs two supporting bricks
                    if strict and (hb[i] or hb[i + 1]):
                        continue
                if i > 0 and hr[i - 1]:
                    continue                # hat effect (rule 7), left neighbour
                if i + 1 < n and hr[i + 1]:
                    continue                # hat effect (rule 7), right neighbour
                out.append((r, i))
        return out

    def capture_spots(self, state: State):
        """Returns (inside_coords, margin_rows) of the free hats."""
        W = self.W
        inside, margin = set(), []
        for r, i in state.free:
            if 0 <= i <= W - 1 - r:
                inside.add((r, i))
            else:
                margin.append(r)
        return inside, margin

    def terminal_info(self, state: State, placements=None):
        """None if the game continues, else (winner, reason). winner 0 = draw."""
        for p in (ORANGE, PINK):
            if self.hats_owned(state, p) >= self.need:
                return p, "hats"
        if state.plies >= self.cfg.max_plies:
            return self.height_leader(state), "max_plies"
        if placements is None:
            placements = self.placements(state)
        if placements:
            return None
        # The mover cannot add any brick (rule 8.2)
        mover = state.player
        lead = self.height_leader(state)
        if lead == mover:
            return mover, "no_moves"          # already winning -> game ends
        if self.wall_hats(state, mover) > 0:
            return None                      # may continue by taking a hat
        return lead, "no_moves"              # opponent wins, or draw (lead == 0)

    def outcome(self, state: State) -> Optional[int]:
        info = self.terminal_info(state)
        return None if info is None else info[0]

    def is_terminal(self, state: State) -> bool:
        return self.terminal_info(state) is not None

    def utility(self, state: State, player: int) -> float:
        """+1 win, 0 draw, -1 loss for `player` (state must be terminal)."""
        o = self.outcome(state)
        if o is None:
            raise ValueError("utility() called on a non-terminal state")
        if o == 0:
            return 0.0
        return 1.0 if o == player else -1.0

    # ---------------------------------------------------------------- actions
    def actions(self, state: State) -> List[Action]:
        """Legal actions of the player to move ([] iff the state is terminal)."""
        pl = self.placements(state)
        if self.terminal_info(state, pl) is not None:
            return []
        p = state.player
        acts: List[Action] = [(PLACE, r, i) for r, i in pl]
        if state.reserve[p - 1] > 0:
            acts += [(PLACE_HAT, r, i) for r, i in pl]
        for r, row in enumerate(state.hats):
            for i, h in enumerate(row):
                if h == p:
                    acts.append((TAKE, r, i))
        return acts

    def result(self, state: State, action: Action) -> State:
        """Transition function (assumes the action is legal)."""
        kind, r, i = action
        p, W = state.player, self.W
        bricks, hats = list(state.bricks), list(state.hats)
        reserve, free = list(state.reserve), state.free
        if kind == TAKE:
            hats[r] = _set(hats[r], i, 0)
            reserve[p - 1] += 1
        else:
            bricks[r] = _set(bricks[r], i, p)
            if kind == PLACE_HAT:
                hats[r] = _set(hats[r], i, p)
                reserve[p - 1] -= 1
            else:
                cap = None
                if (r, i) in free:                    # rule 5.1 (and 5.3: has priority)
                    cap = (r, i)
                else:                                 # rule 5.2: margin hat in the same row
                    for f in free:
                        if f[0] == r and not (0 <= f[1] <= W - 1 - r):
                            cap = f
                            break
                if cap is not None:
                    free = tuple(f for f in free if f != cap)
                    hats[r] = _set(hats[r], i, p)
        return State(tuple(bricks), tuple(hats), (reserve[0], reserve[1]),
                     free, 3 - p, state.plies + 1)

    def is_legal(self, state: State, action: Action) -> bool:
        return tuple(action) in set(self.actions(state))

    # ---------------------------------------------------------------- display
    @staticmethod
    def action_str(action: Action) -> str:
        k, r, i = action
        return f"{KIND_NAMES[k]} {r} {i}"

    def render(self, state: State) -> str:
        W = self.W
        legal = set(self.placements(state))
        inside, margin = self.capture_spots(state)
        top = max([self.top_row(state) + 2] + [r for r, _ in state.free] + [1])
        top = min(top, W - 1)
        lines = []
        for r in range(top, -1, -1):
            cells = []
            for i in range(W - r):
                b, h = state.bricks[r][i], state.hats[r][i]
                if b:
                    s = ("O" if b == ORANGE else "P") + ("^" if h else " ")
                elif (r, i) in inside:
                    s = "*"
                elif (r, i) in legal:
                    s = "."
                else:
                    s = " "
                cells.append(f"{s:^4}")
            note = ""
            if r in margin:
                note = f"  <- {margin.count(r)} margin hat(s) in this row"
            lines.append(f"{r:2d} " + " " * (2 * r) + "".join(cells) + note)
        lines.append("   " + "".join(f"{i:^4d}" for i in range(W)))
        lines.append(f"   O=orange P=pink ^=hat on brick *=free hat here .=legal slot")
        lines.append(f"   to move: {'orange' if state.player == ORANGE else 'pink'} | "
                     f"hats(O,P)=({self.hats_owned(state, 1)},{self.hats_owned(state, 2)}) "
                     f"reserve={state.reserve} free={len(state.free)} plies={state.plies}")
        return "\n".join(lines)
