"""unit tests for the proposal layer (decode + clip + NMS + top-N)."""
import torch
import pytest

from src.rpn.proposal import get_proposals, nms, batched_nms
from src.anchors.generate import generate_base_anchors, generate_anchor_grid
from src.anchors.encode_decode import decode_boxes
from src.config import Config


def _make_inputs(feat_h=37, feat_w=50):
    k = 9
    n_anchors = feat_h * feat_w * k
    cls_scores = torch.randn(n_anchors).sigmoid()
    bbox_deltas = torch.randn(n_anchors, 4) * 0.1
    anchors = generate_anchor_grid(600, 800, 16)
    return cls_scores, bbox_deltas, anchors


def test_get_proposals_returns_correct_shape():
    cls_scores, bbox_deltas, anchors = _make_inputs()
    proposals, scores = get_proposals(cls_scores, bbox_deltas, anchors, 600, 800)
    assert proposals.ndim == 2
    assert proposals.shape[1] == 4
    assert proposals.shape[0] <= 2000
    assert scores.shape[0] == proposals.shape[0]


def test_get_proposals_clip_to_image():
    cls_scores, bbox_deltas, anchors = _make_inputs()
    proposals, _ = get_proposals(cls_scores, bbox_deltas, anchors, 600, 800)
    assert (proposals[:, 0] >= 0).all()
    assert (proposals[:, 1] >= 0).all()
    assert (proposals[:, 2] <= 800).all()
    assert (proposals[:, 3] <= 600).all()


def test_nms_removes_overlapping():
    boxes = torch.tensor([[0, 0, 100, 100], [5, 5, 105, 105], [200, 200, 300, 300]], dtype=torch.float32)
    scores = torch.tensor([0.9, 0.8, 0.7])
    keep = nms(boxes, scores, 0.7)
    assert keep.shape[0] == 2
    assert 0 in keep.tolist()
    assert 2 in keep.tolist()


def test_nms_keeps_non_overlapping():
    boxes = torch.tensor([[0, 0, 10, 10], [100, 100, 110, 110]], dtype=torch.float32)
    scores = torch.tensor([0.9, 0.8])
    keep = nms(boxes, scores, 0.5)
    assert keep.shape[0] == 2


def test_batched_nms_independent_per_batch():
    boxes = torch.tensor([[0, 0, 100, 100], [5, 5, 105, 105]], dtype=torch.float32)
    scores = torch.tensor([0.9, 0.8])
    batch_idx = torch.tensor([0, 1])
    keep = batched_nms(boxes, scores, batch_idx, 0.5)
    assert keep.shape[0] == 2


def test_proposal_count_respects_topn():
    cfg = Config(rpn_post_nms_top_n_train=100)
    cls_scores, bbox_deltas, anchors = _make_inputs()
    proposals, _ = get_proposals(cls_scores, bbox_deltas, anchors, 600, 800, cfg=cfg)
    assert proposals.shape[0] <= 100


def test_decode_then_clip_no_neg_dims():
    anchors = generate_base_anchors((128, 256, 512), (0.5, 1.0, 2.0))
    deltas = torch.zeros(anchors.shape)
    boxes = decode_boxes(deltas, anchors)
    assert (boxes[:, 2] >= boxes[:, 0]).all()
    assert (boxes[:, 3] >= boxes[:, 1]).all()


def test_test_mode_uses_test_topn():
    cfg = Config(rpn_post_nms_top_n_test=50)
    cls_scores, bbox_deltas, anchors = _make_inputs()
    proposals, _ = get_proposals(cls_scores, bbox_deltas, anchors, 600, 800, cfg=cfg, training=False)
    assert proposals.shape[0] <= 50
