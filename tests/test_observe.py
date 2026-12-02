import numpy as np

from absentcert.canvas import BLUE, BLUE_MASK, GREY, RED
from absentcert.observe import cover_fraction, grow, pixel_observable, true_observable


def paint(red, blue, grey_boxes):
    """One frame: sprites at (row, col) centres, grey boxes as (y0, y1, x0, x1)."""
    frame = np.zeros((1, 32, 32), dtype=np.uint8)
    (cy, cx), (by, bx) = red, blue
    frame[0, by - 3 : by + 4, bx - 3 : bx + 4][BLUE_MASK] = BLUE
    frame[0, cy - 2 : cy + 3, cx - 2 : cx + 3] = RED
    for y0, y1, x0, x1 in grey_boxes:
        frame[0, y0 : y1 + 1, x0 : x1 + 1] = GREY
    return frame


def truth(red, blue, grey_boxes):
    frames = paint(red, blue, grey_boxes)
    return bool(true_observable(np.array([red]), np.array([blue]), frames == GREY)[0])


def test_grown_boxes_are_clipped_to_the_canvas():
    box = grow([0], [4], [0], [4])
    assert box.tolist() == [[0, 6, 0, 6]]


def test_covered_fraction_of_disjoint_boxes():
    red_box = grow([8], [12], [8], [12])
    blue_box = grow([7], [13], [17], [23])
    grey = np.zeros((1, 32, 32), dtype=bool)
    grey[0, 6:15, 6:15] = True
    assert cover_fraction(red_box, blue_box, grey)[0] == 81 / 202


def test_overlapping_boxes_count_their_shared_area_once():
    red_box = grow([8], [12], [8], [12])
    blue_box = grow([7], [13], [12], [18])
    grey = np.zeros((1, 32, 32), dtype=bool)
    grey[0, 6:15, 10:15] = True
    assert cover_fraction(red_box, blue_box, grey)[0] == 45 / 157
    grey[:] = False
    grey[0, 6:11, 10:15] = True
    assert cover_fraction(red_box, blue_box, grey)[0] == 25 / 157


def test_threshold_sits_between_40_and_41_of_202_pixels():
    red, blue = (10, 10), (10, 20)
    assert truth(red, blue, [(6, 10, 6, 13)])
    assert not truth(red, blue, [(6, 10, 6, 13), (11, 11, 6, 6)])


def test_occluder_over_the_red_box_hides_the_frame():
    red, blue = (10, 10), (10, 20)
    assert not truth(red, blue, [(6, 14, 6, 14)])
    assert truth(red, blue, [(6, 14, 6, 9)])
    assert not truth(red, blue, [(6, 14, 6, 10)])


def test_far_occluder_and_no_occluder_are_observable():
    red, blue = (10, 10), (10, 20)
    assert truth(red, blue, [])
    assert truth(red, blue, [(20, 30, 0, 5)])


def test_clipping_at_the_border_changes_the_area():
    red, blue = (2, 2), (20, 20)
    assert not truth(red, blue, [(0, 6, 0, 4)])


def test_exactly_twenty_percent_is_not_observable():
    red, blue = (2, 2), (20, 20)
    assert not truth(red, blue, [(0, 3, 0, 6), (4, 4, 0, 5)])
    assert truth(red, blue, [(0, 3, 0, 6), (4, 4, 0, 4)])


def test_pixel_rule_agrees_when_everything_is_visible_or_hidden():
    red, blue = (10, 10), (10, 20)
    clear = paint(red, blue, [])
    hidden = paint(red, blue, [(6, 14, 6, 14)])
    far = paint(red, blue, [(20, 30, 0, 5)])
    assert pixel_observable(clear)[0]
    assert pixel_observable(far)[0]
    assert not pixel_observable(hidden)[0]


def test_pixel_rule_refuses_a_sprite_that_is_only_partly_hidden():
    red, blue = (10, 10), (10, 20)
    sliver = [(6, 14, 6, 9)]
    assert truth(red, blue, sliver)
    assert not pixel_observable(paint(red, blue, sliver))[0]


def test_pixel_rule_accepts_grey_two_pixels_away_from_the_sprite():
    red, blue = (10, 10), (10, 20)
    ring = [(6, 14, 6, 6)]
    assert pixel_observable(paint(red, blue, ring))[0]


def test_pixel_rule_refuses_grey_that_touches_a_sprite_at_a_side_or_a_corner():
    red, blue = (10, 10), (10, 25)
    # the square covers rows 8 to 12 and columns 8 to 12
    assert not pixel_observable(paint(red, blue, [(13, 13, 10, 10)]))[0]
    assert not pixel_observable(paint(red, blue, [(13, 13, 13, 13)]))[0]
    assert pixel_observable(paint(red, blue, [(14, 14, 14, 14)]))[0]


def test_pixel_rule_needs_both_sprites_to_be_seen():
    frame = paint((10, 10), (10, 20), [(4, 16, 14, 26)])
    assert not pixel_observable(frame)[0]
    assert not pixel_observable(np.zeros((1, 32, 32), dtype=np.uint8))[0]
