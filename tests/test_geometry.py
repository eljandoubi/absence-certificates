import numpy as np
import pytest

from absentcert.canvas import BLUE_MASK, RED_MASK
from absentcert.geometry import GAP_TABLE, OFFSET, fold, pixel_gap, trajectory


def gap_at(dy, dx):
    """Gap for a blue centre at (dy, dx) from the red centre."""
    return int(pixel_gap(np.array([0, 0]), np.array([dy, dx])))


@pytest.mark.parametrize(
    ("dy", "dx", "expected"),
    [
        (0, 5, -1),
        (0, 6, 0),
        (0, 7, 1),
        (0, 10, 4),
        (0, -5, -1),
        (0, -6, 0),
        (5, 0, -1),
        (6, 0, 0),
        (4, 4, -1),
        (4, 5, 0),
        (5, 5, 0),
        (6, 6, 1),
    ],
)
def test_gap_on_hand_drawn_offsets(dy, dx, expected):
    assert gap_at(dy, dx) == expected


def test_same_centre_is_a_contact():
    assert gap_at(0, 0) == -1


def test_table_is_symmetric_under_flips_and_swap():
    for dy, dx in [(3, 8), (7, 2), (10, 10), (0, 9)]:
        values = {
            gap_at(dy, dx),
            gap_at(-dy, dx),
            gap_at(dy, -dx),
            gap_at(dx, dy),
        }
        assert len(values) == 1


def test_contact_matches_mask_overlap_on_random_placements():
    rng = np.random.default_rng(0)
    for _ in range(200):
        dy, dx = rng.integers(-12, 13, size=2)
        canvas_red = np.zeros((64, 64), dtype=bool)
        canvas_blue = np.zeros((64, 64), dtype=bool)
        canvas_red[30 - 2 : 30 + 3, 30 - 2 : 30 + 3] = RED_MASK
        canvas_blue[30 + dy - 3 : 30 + dy + 4, 30 + dx - 3 : 30 + dx + 4] = BLUE_MASK
        assert (canvas_red & canvas_blue).any() == (gap_at(dy, dx) < 0)


def test_table_shape_covers_every_offset():
    assert GAP_TABLE.shape == (2 * OFFSET + 1, 2 * OFFSET + 1)


def test_fold_reflects_at_both_walls():
    u = np.array([5, 29, 30, 31, 1, 2, 56])
    assert fold(u, 2, 29).tolist() == [5, 29, 28, 27, 3, 2, 2]


def test_trajectory_rounds_and_bounces():
    rows = trajectory(np.array([5.0, 3.0]), np.array([0.2, 2.0]), 5, 2)
    assert rows[:, 0].tolist() == [5, 5, 5, 6, 6]
    assert rows[:, 1].tolist() == [3, 5, 7, 9, 11]
    bounce = trajectory(np.array([5.0, 27.0]), np.array([0.0, 2.0]), 5, 2)
    assert bounce[:, 1].tolist() == [27, 29, 27, 25, 23]


def test_trajectory_keeps_sprites_inside_the_canvas():
    rng = np.random.default_rng(1)
    start = rng.uniform(-50, 80, size=(50, 2))
    velocity = rng.uniform(-9, 9, size=(50, 2))
    for half in (2, 3):
        paths = trajectory(start, velocity, 24, half)
        assert paths.min() >= half
        assert paths.max() <= 31 - half
