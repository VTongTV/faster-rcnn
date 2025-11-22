"""evaluation utilities integration test."""
import torch
from src.eval.voc_map import voc_mAP
from src.eval.recall_iou import recall_at_iou
from src.eval.per_class_ap import per_class_ap


def test_recall_at_iou():
    proposals = torch.tensor([[0., 0, 100, 100], [50, 50, 150, 150], [200, 200, 300, 300]])
    gt = torch.tensor([[5., 5, 95, 95], [210, 210, 290, 290]])
    r = recall_at_iou(proposals, gt, 0.5)
    assert r == 1.0


def test_voc_map_with_predictions():
    dets = {1: [(0.9, [0, 0, 100, 100])], 2: [(0.8, [50, 50, 150, 150])]}
    gts = {1: [[0, 0, 100, 100]], 2: [[50, 50, 150, 150]]}
    mAP = voc_mAP(dets, gts, num_classes=3)
    assert mAP > 0.9


def test_per_class_ap_integration():
    dets = {1: [(0.9, [0, 0, 100, 100])]}
    gts = {1: [[0, 0, 100, 100]]}
    results = per_class_ap(dets, gts, num_classes=2)
    assert results[1] > 0.9
