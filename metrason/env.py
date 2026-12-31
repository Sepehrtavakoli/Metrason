"""Gym-style simulation environment for Metrason.

The environment owns the *current* state and the episode bookkeeping, and
delegates every rule to `MetrasonGame`. Agents never need the environment:
they only receive a `State` and return an action.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .config import GameConfig
from .game import Action, MetrasonGame, State


class MetrasonEnv:
    def __init__(self, config: Optional[GameConfig] = None, seed: Optional[int] = None):
        self.game = MetrasonGame(config)
        self._base_seed = seed
        self._episode = 0
        self.state: Optional[State] = None
        self.done = True
        self.info: Dict = {}

    # ------------------------------------------------------------------- API
    def reset(self, seed: Optional[int] = None) -> State:
        """Start a new episode. `seed` controls the random initial hat layout."""
        if seed is None and self._base_seed is not None:
            seed = self._base_seed + self._episode
        self._episode += 1
        self.state = self.game.initial_state(seed=seed)
        self.done = False
        self.info = {"winner": None, "reason": None}
        return self.state

    @property
    def current_player(self) -> int:
        return self.state.player

    def legal_actions(self) -> List[Action]:
        return [] if self.done else self.game.actions(self.state)

    def step(self, action: Action) -> Tuple[State, float, bool, Dict]:
        """Apply `action` for the player to move.

        Returns (state, reward, done, info). The reward is from the point of
        view of the player who just acted: +1 win, -1 loss, 0 otherwise.
        """
        if self.done:
            raise RuntimeError("Episode finished; call reset().")
        action = tuple(action)
        if action not in set(self.game.actions(self.state)):
            raise ValueError(f"Illegal action {action}")
        actor = self.state.player
        self.state = self.game.result(self.state, action)
        term = self.game.terminal_info(self.state)
        reward = 0.0
        self.info = {"winner": None, "reason": None, "actor": actor}
        if term is not None:
            self.done = True
            winner, reason = term
            self.info.update(winner=winner, reason=reason)
            reward = 0.0 if winner == 0 else (1.0 if winner == actor else -1.0)
        return self.state, reward, self.done, self.info

    def render(self) -> str:
        return self.game.render(self.state)
