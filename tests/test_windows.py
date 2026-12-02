import numpy as np

from absentcert.windows import WINDOW, window_all, window_any, window_starts


def test_window_starts_for_the_shortest_and_longest_clip():
    assert window_starts(16).tolist() == [0, 2, 4, 6, 8]
    assert window_starts(24).tolist() == [0, 2, 4, 6, 8, 10, 12, 14, 16]


def test_windows_tile_every_even_clip_length():
    for num_frames in range(16, 25, 2):
        covered = np.zeros(num_frames, dtype=bool)
        for s in window_starts(num_frames):
            covered[s : s + WINDOW] = True
        assert covered.all()


def test_window_any_marks_the_windows_that_hold_a_single_contact_frame():
    flags = np.zeros(16, dtype=bool)
    flags[9] = True
    assert window_any(flags, window_starts(16)).tolist() == [
        False,
        True,
        True,
        True,
        True,
    ]


def test_window_all_needs_every_frame_of_the_window():
    flags = np.ones(16, dtype=bool)
    flags[3] = False
    assert window_all(flags, window_starts(16)).tolist() == [
        False,
        False,
        True,
        True,
        True,
    ]
