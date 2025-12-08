"""proposal layer: decode rpn outputs, clip, nms, top-n.

decode the reg deltas against the anchors, clip to the image, optionally
filter cross-boundary anchors (training), nms at iou 0.7, then keep top-n.
"""
import torch
import torchvision.ops as ops

from src.config import Config
from src.anchors.encode_decode import decode_boxes, clip_boxes_to_image
from src.anchors.targets import filter_cross_boundary


def get_proposals(cls_scores, reg_deltas, anchors, img_h, img_w, cfg=None, training=True):
    """return (n, 4) proposals and (n,) scores.

    cls_scores: (n,) objectness scores for each anchor (after softmax).
    reg_deltas: (n, 4) predicted deltas.
    anchors: (n, 4) reference boxes.
    """
    if cfg is None:
        cfg = Config()
    n = anchors.shape[0]
    proposals = decode_boxes(reg_deltas, anchors)
    proposals = clip_boxes_to_image(proposals, img_h, img_w)

    if training:
        inb = filter_cross_boundary(anchors, img_h, img_w, cfg.backbone_stride)
        cls_scores = cls_scores[inb]
        proposals = proposals[inb]

    pre_nms_top_n = cfg.rpn_pre_nms_top_n
    if cls_scores.shape[0] > pre_nms_top_n:
        order = cls_scores.argsort(descending=True)[:pre_nms_top_n]
        proposals = proposals[order]
        cls_scores = cls_scores[order]

    keep = ops.nms(proposals, cls_scores, cfg.rpn_nms_thresh)
    post_nms_top_n = cfg.rpn_post_nms_top_n_train if training else cfg.rpn_post_nms_top_n_test
    keep = keep[:post_nms_top_n]
    return proposals[keep], cls_scores[keep]


def nms(boxes, scores, iou_threshold=0.7):
    """single-class nms via torchvision. returns kept indices."""
    return ops.nms(boxes, scores, iou_threshold)


def batched_nms(boxes, scores, idxs, iou_threshold=0.7):
    """per-class nms via torchvision. idxs give the class per box."""
    return ops.batched_nms(boxes, scores, idxs, iou_threshold)


def get_proposals_batched(cls_scores_list, reg_deltas_list, anchors, img_h, img_w, cfg=None, training=True):
    """batched proposal generation for multiple images."""
    all_proposals = []
    all_scores = []
    for cls_scores, reg_deltas in zip(cls_scores_list, reg_deltas_list):
        p, s = get_proposals(cls_scores, reg_deltas, anchors, img_h, img_w, cfg, training)
        all_proposals.append(p)
        all_scores.append(s)
    return all_proposals, all_scores
