from __future__ import annotations

from dataclasses import dataclass, replace
import random

Point = tuple[int, int]

DIRECTION_VECTORS: dict[str, Point] = {
    "UP": (0, -1),
    "DOWN": (0, 1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}

OPPOSITE_DIRECTIONS = {
    "UP": "DOWN",
    "DOWN": "UP",
    "LEFT": "RIGHT",
    "RIGHT": "LEFT",
}


@dataclass(frozen=True)
class SnakeGameState:
    width: int
    height: int
    snake: tuple[Point, ...]
    direction: str
    food: Point | None
    score: int = 0
    game_over: bool = False
    paused: bool = False


def create_game(width: int = 14, height: int = 14, rng: random.Random | None = None) -> SnakeGameState:
    if width < 4 or height < 4:
        raise ValueError("Snake board must be at least 4x4.")

    center_x = width // 2
    center_y = height // 2
    snake = (
        (center_x, center_y),
        (center_x - 1, center_y),
        (center_x - 2, center_y),
    )
    food = place_food(width, height, snake, rng=rng)
    return SnakeGameState(
        width=width,
        height=height,
        snake=snake,
        direction="RIGHT",
        food=food,
    )


def change_direction(current_direction: str, requested_direction: str | None, snake_length: int) -> str:
    if requested_direction not in DIRECTION_VECTORS:
        return current_direction
    if snake_length > 1 and requested_direction == OPPOSITE_DIRECTIONS[current_direction]:
        return current_direction
    return requested_direction


def step_game(
    state: SnakeGameState,
    requested_direction: str | None = None,
    rng: random.Random | None = None,
) -> SnakeGameState:
    if state.game_over or state.paused:
        return state

    direction = change_direction(state.direction, requested_direction, len(state.snake))
    dx, dy = DIRECTION_VECTORS[direction]
    head_x, head_y = state.snake[0]
    next_head = (head_x + dx, head_y + dy)

    if not in_bounds(next_head, state.width, state.height):
        return replace(state, direction=direction, game_over=True)

    ate_food = next_head == state.food
    occupied = state.snake if ate_food else state.snake[:-1]
    if next_head in occupied:
        return replace(state, direction=direction, game_over=True)

    next_snake = (next_head,) + (state.snake if ate_food else state.snake[:-1])
    next_score = state.score + 1 if ate_food else state.score
    next_food = state.food
    next_game_over = False

    if ate_food:
        next_food = place_food(state.width, state.height, next_snake, rng=rng)
        if next_food is None:
            next_game_over = True

    return SnakeGameState(
        width=state.width,
        height=state.height,
        snake=next_snake,
        direction=direction,
        food=next_food,
        score=next_score,
        game_over=next_game_over,
        paused=False,
    )


def toggle_pause(state: SnakeGameState) -> SnakeGameState:
    if state.game_over:
        return state
    return replace(state, paused=not state.paused)


def place_food(
    width: int,
    height: int,
    snake: tuple[Point, ...],
    rng: random.Random | None = None,
) -> Point | None:
    occupied = set(snake)
    available = [
        (x, y)
        for y in range(height)
        for x in range(width)
        if (x, y) not in occupied
    ]
    if not available:
        return None
    generator = rng or random.Random()
    return available[generator.randrange(len(available))]


def in_bounds(point: Point, width: int, height: int) -> bool:
    x, y = point
    return 0 <= x < width and 0 <= y < height
