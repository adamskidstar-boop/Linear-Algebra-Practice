from __future__ import annotations

import random
import unittest

from math_tutor.snake import SnakeGameState, create_game, place_food, step_game


class SnakeLogicTests(unittest.TestCase):
    def test_moves_forward_one_cell(self) -> None:
        state = SnakeGameState(
            width=8,
            height=8,
            snake=((4, 4), (3, 4), (2, 4)),
            direction="RIGHT",
            food=(0, 0),
        )

        next_state = step_game(state)

        self.assertEqual(next_state.snake, ((5, 4), (4, 4), (3, 4)))
        self.assertEqual(next_state.score, 0)
        self.assertFalse(next_state.game_over)

    def test_reverse_direction_is_ignored(self) -> None:
        state = SnakeGameState(
            width=8,
            height=8,
            snake=((4, 4), (3, 4), (2, 4)),
            direction="RIGHT",
            food=(0, 0),
        )

        next_state = step_game(state, requested_direction="LEFT")

        self.assertEqual(next_state.direction, "RIGHT")
        self.assertEqual(next_state.snake[0], (5, 4))

    def test_eating_food_grows_snake_and_increments_score(self) -> None:
        state = SnakeGameState(
            width=8,
            height=8,
            snake=((4, 4), (3, 4), (2, 4)),
            direction="RIGHT",
            food=(5, 4),
        )

        next_state = step_game(state, rng=random.Random(7))

        self.assertEqual(next_state.snake, ((5, 4), (4, 4), (3, 4), (2, 4)))
        self.assertEqual(next_state.score, 1)
        self.assertNotIn(next_state.food, next_state.snake)

    def test_wall_collision_ends_game(self) -> None:
        state = SnakeGameState(
            width=6,
            height=6,
            snake=((5, 2), (4, 2), (3, 2)),
            direction="RIGHT",
            food=(0, 0),
        )

        next_state = step_game(state)

        self.assertTrue(next_state.game_over)

    def test_self_collision_ends_game(self) -> None:
        state = SnakeGameState(
            width=8,
            height=8,
            snake=((4, 4), (4, 5), (3, 5), (3, 4), (3, 3), (4, 3)),
            direction="UP",
            food=(0, 0),
        )

        next_state = step_game(state, requested_direction="LEFT")

        self.assertTrue(next_state.game_over)

    def test_food_placement_skips_snake_cells(self) -> None:
        snake = ((0, 0), (1, 0), (2, 0), (0, 1), (1, 1))

        food = place_food(3, 3, snake, rng=random.Random(1))

        self.assertNotIn(food, snake)
        self.assertIn(food, {(2, 1), (0, 2), (1, 2), (2, 2)})

    def test_create_game_starts_with_food_off_snake(self) -> None:
        state = create_game(width=10, height=10, rng=random.Random(3))

        self.assertEqual(len(state.snake), 3)
        self.assertNotIn(state.food, state.snake)


if __name__ == "__main__":
    unittest.main()
