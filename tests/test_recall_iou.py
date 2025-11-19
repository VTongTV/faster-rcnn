"""baseline proposal generation tests."""
import torch
from src.baseline.sliding_window import sliding_window_proposals


def test_sliding_window_count():
    props = sliding_window_proposals(600, 800, scales=(128,), ratios=(1.0,), stride=128)
    assert props.shape[0] > 0
    assert props.shape[1] == 4


def test_sliding_window_within_image():
    props = sliding_window_proposals(600, 800, scales=(128,), ratios=(1.0,), stride=128)
    assert (props[:, 0] >= 0).all()
    assert (props[:, 1] >= 0).all()
