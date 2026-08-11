"""Tests for Steps 4-6: qsed.nms, qsed.double_threshold, qsed.edge_tracking."""

import numpy as np

from qsed.double_threshold import NONE, STRONG, WEAK, double_threshold, low_threshold
from qsed.edge_tracking import edge_tracking
from qsed.nms import DIRECTION_OFFSETS, non_max_suppression
from qsed import masks


# --------------------------------------------------------------------- NMS ----

def test_direction_offsets_cover_all_eight_directions():
    assert set(DIRECTION_OFFSETS) == set(masks.DIRECTIONS)


def test_nms_keeps_strict_local_maxima_and_suppresses_others():
    # A single bright ridge running along the X axis (direction "0" uses
    # offset (0,1)): the centre column is a local max along that axis and
    # must be kept; its immediate neighbours along that axis are not.
    g = np.array(
        [
            [0, 0, 0, 0],
            [1, 5, 1, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ]
    )
    direction_index = np.full(g.shape, masks.DIRECTIONS.index("0"))
    g_s, m = non_max_suppression(g, direction_index)

    assert g_s[1, 1] == 5 and m[1, 1] == 1  # local max along (0,1)/(0,-1): kept
    assert g_s[1, 0] == 0 and m[1, 0] == 0  # 1 < 5 on one side: suppressed
    assert g_s[1, 2] == 0 and m[1, 2] == 0


def test_nms_keeps_ties_per_paper_rule_greater_or_equal():
    g = np.array([[3, 3, 3]])
    direction_index = np.full(g.shape, masks.DIRECTIONS.index("0"))
    g_s, m = non_max_suppression(g, direction_index)
    # every pixel is >= both cyclic neighbours (all equal) -> all kept
    assert np.all(m == 1)
    assert np.array_equal(g_s, g)


# ------------------------------------------------------------ double threshold ----

def test_low_threshold_is_one_third_of_high():
    assert low_threshold(9.0) == 3.0


def test_double_threshold_classification():
    g_s = np.array([0.0, 2.9, 3.0, 5.0, 8.9, 9.0, 20.0])
    e = double_threshold(g_s, th=9.0)
    # tl = 3.0
    expected = [NONE, NONE, WEAK, WEAK, WEAK, STRONG, STRONG]
    assert list(e) == expected


# ------------------------------------------------------------------ edge tracking ----

def test_strong_points_always_kept():
    e = np.array([[STRONG, NONE], [NONE, NONE]])
    b = edge_tracking(e)
    assert b[0, 0] == 1


def test_weak_point_kept_only_if_strong_neighbor_present():
    e_isolated_weak = np.zeros((6, 6), dtype=np.int64)
    e_isolated_weak[3, 3] = WEAK
    b = edge_tracking(e_isolated_weak)
    assert b[3, 3] == 0  # no strong point anywhere -> discarded

    e_with_strong_neighbor = e_isolated_weak.copy()
    e_with_strong_neighbor[3, 5] = STRONG  # within the 5x5 (24-)neighbourhood of (3,3)
    b2 = edge_tracking(e_with_strong_neighbor)
    assert b2[3, 3] == 1
    assert b2[3, 5] == 1


def test_weak_point_out_of_range_of_strong_is_discarded():
    e = np.zeros((10, 10), dtype=np.int64)
    e[5, 5] = WEAK
    e[5, 8] = STRONG  # 3 columns away: outside the 5x5 window (max offset 2)
    b = edge_tracking(e)
    assert b[5, 5] == 0
    assert b[5, 8] == 1
