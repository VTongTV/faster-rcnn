"""inference pipeline: model -> detections."""
import torch
import torch.nn.functional as F

from src.anchors.generate import generate_base_anchors
from src.rpn.proposal import get_proposals
from src.anchors.encode_decode import decode_boxes


def inference(model, images, img_h, img_w, cfg=None, score_thresh=0.05, nms_thresh=0.3):
    """run inference. returns list of (boxes, scores, labels) per image."""
    if cfg is None:
        from src.config import Config
        cfg = Config()

    model.eval()
    with torch.no_grad():
        features = model.backbone(images)
        rpn_cls, rpn_reg = model.rpn_head(features)

    all_detections = []
    for i in range(features.shape[0]):
        feat = features[i:i+1]
        cls_feat = rpn_cls[i]
        reg_feat = rpn_reg[i]

        k = cfg.anchors_per_loc
        feat_h, feat_w = feat.shape[2], feat.shape[3]
        stride = cfg.backbone_stride
        base = generate_base_anchors(cfg.anchor_scales_pascal, cfg.anchor_ratios)
        shift_x = torch.arange(0, feat_w) * stride
        shift_y = torch.arange(0, feat_h) * stride
        sy, sx = torch.meshgrid(shift_y, shift_x, indexing="ij")
        shifts = torch.stack([sx, sy, sx, sy], dim=-1).reshape(-1, 4)
        anchors = (shifts.unsqueeze(1) + base.unsqueeze(0)).reshape(-1, 4)

        cls_scores = F.softmax(cls_feat.permute(1, 2, 0).reshape(-1, 2), dim=1)[:, 1]
        reg_deltas = reg_feat.permute(1, 2, 0).reshape(-1, 4)
        proposals, scores = get_proposals(cls_scores, reg_deltas, anchors, img_h, img_w, cfg=cfg, training=False)

        if proposals.shape[0] == 0:
            all_detections.append((torch.zeros(0, 4), torch.zeros(0), torch.zeros(0, dtype=torch.long)))
            continue

        rois = torch.cat([torch.zeros(proposals.shape[0], 1), proposals], dim=1)
        pooled = model.roi_pool(feat, rois)
        cls_out, reg_out = model.roi_head(pooled)

        probs = F.softmax(cls_out, dim=1)
        num_classes = probs.shape[1]

        boxes_list = []
        scores_list = []
        labels_list = []

        for cls_idx in range(1, num_classes):
            cls_probs = probs[:, cls_idx]
            cls_deltas = reg_out[:, cls_idx * 4:(cls_idx + 1) * 4]
            cls_boxes = decode_boxes(cls_deltas, proposals)

            keep = cls_probs > score_thresh
            if keep.sum() == 0:
                continue

            cls_boxes = cls_boxes[keep]
            cls_probs = cls_probs[keep]

            keep_nms = torchvision.ops.nms(cls_boxes, cls_probs, nms_thresh)
            cls_boxes = cls_boxes[keep_nms]
            cls_probs = cls_probs[keep_nms]

            boxes_list.append(cls_boxes)
            scores_list.append(cls_probs)
            labels_list.append(torch.full((cls_probs.shape[0],), cls_idx, dtype=torch.long))

        if boxes_list:
            all_boxes = torch.cat(boxes_list)
            all_scores = torch.cat(scores_list)
            all_labels = torch.cat(labels_list)
        else:
            all_boxes = torch.zeros(0, 4)
            all_scores = torch.zeros(0)
            all_labels = torch.zeros(0, dtype=torch.long)

        all_detections.append((all_boxes, all_scores, all_labels))

    return all_detections


import torchvision.ops
