"""unit tests for voc mAP computation with synthetic predictions."""
import pytest

from src.eval.voc_map import voc_mAP, voc_ap
from src.eval.per_class_ap import per_class_ap


def test_voc_ap_perfect():
    scores = [0.9, 0.8, 0.7]
    labels = [True, True, True]
    ap = voc_ap(scores, labels, 3)
    assert ap == pytest.approx(1.0, abs=0.01)


def test_voc_ap_all_wrong():
    scores = [0.9, 0.8, 0.7]
    labels = [False, False, False]
    ap = voc_ap(scores, labels, 3)
    assert ap == pytest.approx(0.0, abs=0.01)


def test_voc_ap_half_right():
    scores = [0.9, 0.8]
    labels = [True, False]
    ap = voc_ap(scores, labels, 2)
    assert 0.0 < ap < 1.0


def test_voc_map_perfect():
    dets = {1: [(0.9, [0, 0, 100, 100])], 2: [(0.8, [50, 50, 150, 150])]}
    gts = {1: [[0, 0, 100, 100]], 2: [[50, 50, 150, 150]]}
    mAP = voc_mAP(dets, gts, num_classes=3)
    assert mAP == pytest.approx(1.0, abs=0.01)


def test_voc_map_no_detections():
    mAP = voc_mAP({}, {}, num_classes=3)
    assert mAP == 0.0


def test_per_class_ap():
    dets = {1: [(0.9, [0, 0, 100, 100])]}
    gts = {1: [[0, 0, 100, 100]]}
    results = per_class_ap(dets, gts, num_classes=2)
    assert 1 in results
    assert results[1] == pytest.approx(1.0, abs=0.01)
