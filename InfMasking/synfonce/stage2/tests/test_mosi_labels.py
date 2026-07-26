"""Unit tests for MOSI continuous → discrete coarse-graining."""

from synfonce.stage2.mosi_labels import coarse_mosi_label, coarse_mosi_labels


def test_binary_threshold():
    assert coarse_mosi_label(-0.1, 2) == 0
    assert coarse_mosi_label(0.0, 2) == 0
    assert coarse_mosi_label(0.1, 2) == 1


def test_five_class_round_clip():
    assert coarse_mosi_label(-3.0, 5) == 0  # clipped to -2 → 0
    assert coarse_mosi_label(-2.0, 5) == 0
    assert coarse_mosi_label(-0.4, 5) == 2  # round → 0 → +2
    assert coarse_mosi_label(0.6, 5) == 3  # round → 1 → +2
    assert coarse_mosi_label(3.0, 5) == 4  # clipped to 2 → 4


def test_seven_class_round_clip():
    assert coarse_mosi_label(-3.0, 7) == 0
    assert coarse_mosi_label(0.0, 7) == 3
    assert coarse_mosi_label(2.4, 7) == 5  # round → 2 → +3
    assert coarse_mosi_label(3.0, 7) == 6


def test_vectorized():
    out = coarse_mosi_labels([-3.0, 0.0, 3.0], 7)
    assert list(out) == [0, 3, 6]
