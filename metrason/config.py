"""Configuration of a Metrason game.

Only two things are changed relative to the original game in the *proposed*
variant: the board width (length of the ground line) and the number of hats.
All other rules are exactly the original ones.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional


@dataclass(frozen=True)
class GameConfig:
    # Number of bricks on the ground row (original game: 15).
    width: int = 15
    # Number of hats floating in the sky at the start (original game: 3).
    num_hats: int = 3
    # Number of hats a player must own to win immediately.
    # None -> all hats (original rule: "capture all three hats").
    hats_to_win: Optional[int] = None
    # Rows (>= 1) in which hats may be generated at the start.
    hat_row_min: int = 2
    hat_row_max: Optional[int] = None  # None -> width // 2 + 1
    # How far (in brick indices) outside the potential pyramid a "margin" hat
    # may be generated.
    hat_margin: int = 3
    # Optional stricter reading of rule 7: a brick whose support carries a hat
    # can never be used. Original text only forbids placing bricks
    # horizontally adjacent to a hatted brick, so this is False by default.
    hat_blocks_support: bool = False
    # Safety cap on game length (plies). When reached, the tallest-row rule
    # decides the winner.
    max_plies: int = 1000

    @property
    def hats_needed(self) -> int:
        return self.hats_to_win if self.hats_to_win else self.num_hats

    @property
    def total_cells(self) -> int:
        return self.width * (self.width + 1) // 2

    def to_dict(self) -> dict:
        return asdict(self)


# The game exactly as described in the assignment file.
ORIGINAL_CONFIG = GameConfig(width=15, num_hats=3)

# Proposed variant: larger field and more hats (rules otherwise unchanged).
PROPOSED_CONFIG = GameConfig(width=21, num_hats=5)
