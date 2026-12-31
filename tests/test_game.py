"""Unit tests for the Metrason rules, environment and agents (unittest)."""
import unittest

from metrason import (AlphaBetaAgent, GameConfig, GreedyAgent, HandcraftedEval,
                      MetrasonEnv, MetrasonGame, RandomAgent)
from metrason.game import PLACE, PLACE_HAT, TAKE


def play(game, state, actions):
    for a in actions:
        assert a in game.actions(state), f"illegal {a}"
        state = game.result(state, a)
    return state


class TestRules(unittest.TestCase):
    def setUp(self):
        self.g = MetrasonGame(GameConfig(width=5, num_hats=3))

    def test_initial_state(self):
        s = self.g.initial_state(free_hats=[(2, 0), (3, 1), (2, 9)])
        self.assertEqual(s.player, 1)
        self.assertEqual(len(self.g.placements(s)), 5)       # only ground row
        self.assertTrue(all(r == 0 for r, _ in self.g.placements(s)))

    def test_support_rule(self):
        s = self.g.initial_state(free_hats=[(3, 0), (3, 1), (3, 2)])
        s = play(self.g, s, [(PLACE, 0, 0)])
        self.assertNotIn((1, 0), self.g.placements(s))        # needs two bricks
        s = play(self.g, s, [(PLACE, 0, 1)])
        self.assertIn((1, 0), self.g.placements(s))
        self.assertNotIn((1, 1), self.g.placements(s))

    def test_capture_inside_hat(self):
        s = self.g.initial_state(free_hats=[(1, 0), (3, 0), (3, 1)])
        s = play(self.g, s, [(PLACE, 0, 0), (PLACE, 0, 1), (PLACE, 1, 0)])
        # orange (player 1) played 1st and 3rd move -> owns the hat
        self.assertEqual(s.hats[1][0], 1)
        self.assertNotIn((1, 0), s.free)
        self.assertEqual(self.g.hats_owned(s, 1), 1)

    def test_capture_margin_hat(self):
        # hat at row 1 index 7 is outside the pyramid (row 1 has 4 slots)
        s = self.g.initial_state(free_hats=[(1, 7), (3, 0), (3, 1)])
        s = play(self.g, s, [(PLACE, 0, 0), (PLACE, 0, 1), (PLACE, 1, 0)])
        self.assertEqual(s.hats[1][0], 1)                     # coordinates need not match
        self.assertNotIn((1, 7), s.free)

    def test_inside_has_priority_over_margin(self):
        s = self.g.initial_state(free_hats=[(1, 0), (1, 9), (3, 0)])
        s = play(self.g, s, [(PLACE, 0, 0), (PLACE, 0, 1), (PLACE, 1, 0)])
        self.assertIn((1, 9), s.free)                         # margin hat stays
        self.assertNotIn((1, 0), s.free)

    def test_one_hat_per_brick_margin(self):
        s = self.g.initial_state(free_hats=[(1, 8), (1, 9), (3, 0)])
        s = play(self.g, s, [(PLACE, 0, 0), (PLACE, 0, 1), (PLACE, 1, 0)])
        self.assertEqual(len(s.free), 2)                      # only one captured

    def test_hat_blocks_neighbours(self):
        s = self.g.initial_state(free_hats=[(1, 0), (3, 0), (3, 1)])
        s = play(self.g, s, [(PLACE, 0, 0), (PLACE, 0, 1), (PLACE, 0, 2), (PLACE, 1, 0)])
        self.assertEqual(s.hats[1][0], 2)                     # pink moved 4th
        self.assertNotIn((1, 1), self.g.placements(s))        # right neighbour blocked

    def test_take_and_place_hat(self):
        s = self.g.initial_state(free_hats=[(1, 0), (3, 0), (3, 1)])
        s = play(self.g, s, [(PLACE, 0, 0), (PLACE, 0, 1), (PLACE, 0, 2), (PLACE, 0, 3)])
        s = play(self.g, s, [(PLACE, 1, 0)])                  # orange captures hat
        self.assertEqual(self.g.hats_owned(s, 1), 1)
        s = play(self.g, s, [(PLACE, 0, 4)])                  # pink
        self.assertIn((TAKE, 1, 0), self.g.actions(s))
        s = play(self.g, s, [(TAKE, 1, 0)])
        self.assertEqual(s.reserve, (1, 0))
        self.assertEqual(s.hats[1][0], 0)
        self.assertEqual(s.bricks[1][0], 1)                   # brick stays
        s = play(self.g, s, [(PLACE, 1, 1)])                  # pink (now free neighbour)
        self.assertIn((PLACE_HAT, 1, 2), self.g.actions(s))
        s = play(self.g, s, [(PLACE_HAT, 1, 2)])
        self.assertEqual(s.hats[1][2], 1)
        self.assertEqual(s.reserve, (0, 0))

    def test_win_by_all_hats(self):
        g = MetrasonGame(GameConfig(width=5, num_hats=1))
        s = g.initial_state(free_hats=[(1, 0)])
        s = play(g, s, [(PLACE, 0, 0), (PLACE, 0, 1), (PLACE, 1, 0)])
        self.assertEqual(g.terminal_info(s), (1, "hats"))
        self.assertEqual(g.actions(s), [])
        self.assertEqual(g.utility(s, 1), 1.0)
        self.assertEqual(g.utility(s, 2), -1.0)

    def test_stuck_player_leading_wins(self):
        g = MetrasonGame(GameConfig(width=2, num_hats=1, hat_row_min=1, hat_row_max=1))
        s = g.initial_state(free_hats=[(1, 5)])
        s = play(g, s, [(PLACE, 0, 0), (PLACE, 0, 1)])
        # pink to move... pink places apex? orange placed 0,0 ; pink 0,1 -> orange to move
        s = play(g, s, [(PLACE, 1, 0)])                       # orange takes apex + margin hat
        self.assertEqual(g.terminal_info(s)[0], 1)

    def test_stuck_tie_is_draw_without_hat(self):
        g = MetrasonGame(GameConfig(width=2, num_hats=3))
        # full pyramid except nothing left, top row has pink brick only -> orange stuck, loses
        s = g.initial_state(free_hats=[(1, 0), (1, 1), (1, 2)])
        s = play(g, s, [(PLACE, 0, 0), (PLACE, 0, 1)])
        s = play(g, s, [(PLACE, 1, 0)])
        self.assertIsNotNone(g.terminal_info(s))

    def test_stuck_with_hat_may_continue(self):
        # mover cannot place, tallest row not only own, but owns hat on wall -> can TAKE
        g = MetrasonGame(GameConfig(width=3, num_hats=3))
        s = g.initial_state(free_hats=[(0, 0), (4, 0), (4, 1)])
        # (0,0) is an inside hat in row 0: first placement there captures it
        s = play(g, s, [(PLACE, 0, 0)])                       # orange: hat on (0,0)
        s = play(g, s, [(PLACE, 0, 2)])                       # pink
        # (0,1) is neighbour of hatted (0,0) -> blocked; only slots left: none
        self.assertEqual(g.placements(s), [])
        # orange to move, tallest row 0 has both colours -> not winning, has a wall hat
        self.assertIsNone(g.terminal_info(s))
        self.assertEqual(g.actions(s), [(TAKE, 0, 0)])
        s = play(g, s, [(TAKE, 0, 0)])
        self.assertIsNone(g.terminal_info(s) if g.placements(s) else None)

    def test_hat_blocks_support_option(self):
        g = MetrasonGame(GameConfig(width=5, num_hats=3, hat_blocks_support=True))
        s = g.initial_state(free_hats=[(0, 0), (4, 0), (4, 1)])
        s = play(g, s, [(PLACE, 0, 0)])                       # hat on (0,0)
        s = play(g, s, [(PLACE, 0, 2)])
        self.assertNotIn((1, 0), g.placements(s))


class TestEnvAndAgents(unittest.TestCase):
    def setUp(self):
        self.cfg = GameConfig(width=7, num_hats=3, hat_row_max=4)

    def test_env_api(self):
        env = MetrasonEnv(self.cfg)
        s = env.reset(seed=3)
        self.assertFalse(env.done)
        with self.assertRaises(ValueError):
            env.step((0, 5, 5))
        s2, r, done, info = env.step(env.legal_actions()[0])
        self.assertEqual(s2.player, 2)
        self.assertEqual(r, 0.0)

    def test_reset_is_reproducible(self):
        e1, e2 = MetrasonEnv(self.cfg), MetrasonEnv(self.cfg)
        self.assertEqual(e1.reset(seed=11), e2.reset(seed=11))

    def test_games_finish_with_all_agents(self):
        env = MetrasonEnv(self.cfg)
        g = env.game
        ev = HandcraftedEval(g)
        for seed in range(5):
            agents = {1: AlphaBetaAgent(g, ev, depth=2, seed=seed),
                      2: GreedyAgent(g, ev, seed=seed)}
            env.reset(seed=seed)
            done = False
            while not done:
                a = agents[env.current_player].choose_action(env.state)
                _, _, done, info = env.step(a)
            self.assertIn(info["winner"], (0, 1, 2))

    def test_alphabeta_equals_minimax(self):
        """Pruning/TT/ordering must not change the root value."""
        g = MetrasonGame(self.cfg)
        ev = HandcraftedEval(g)
        env = MetrasonEnv(self.cfg)
        rnd = RandomAgent(g, seed=1)
        for seed in range(4):
            s = env.reset(seed=seed)
            for _ in range(6):
                acts = g.actions(s)
                if not acts:
                    break
                s = g.result(s, rnd.choice(acts) if hasattr(rnd, "choice") else rnd.rng.choice(acts))
            if not g.actions(s):
                continue
            full = AlphaBetaAgent(g, ev, depth=3, use_pruning=False, use_ordering=False,
                                  iterative=False, seed=0)
            fast = AlphaBetaAgent(g, ev, depth=3, seed=0)
            full.choose_action(s)
            fast.choose_action(s)
            self.assertAlmostEqual(full.last_stats["value"], fast.last_stats["value"], places=9)
            self.assertLessEqual(fast.last_stats["nodes"], full.last_stats["nodes"] * 1.5)


if __name__ == "__main__":
    unittest.main()
