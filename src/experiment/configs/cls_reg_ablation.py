"""cls/reg disabled ablation.

at test time: _cls_ disabled = random proposals, no nms.
_reg_ disabled = proposals become anchor boxes.
"""
import torch


def disable_cls_ablation(model, images, img_h, img_w, n_proposals=100):
    """disable cls: random proposals without scoring."""
    model.eval()
    with torch.no_grad():
        features = model.backbone(images)
    feat_h, feat_w = features.shape[2], features.shape[3]
    n = min(n_proposals, feat_h * feat_w * 9)
    idx = torch.randperm(feat_h * feat_w * 9)[:n]
    from src.anchors.generate import generate_anchor_grid
    anchors = generate_anchor_grid(img_h, img_w, 16)
    proposals = anchors[idx]
    return proposals


def disable_reg_ablation(model, images, img_h, img_w):
    """disable reg: proposals are anchor boxes (no bbox regression)."""
    model.eval()
    with torch.no_grad():
        features = model.backbone(images)
        rpn_cls, rpn_reg = model.rpn_head(features)
    from src.anchors.generate import generate_anchor_grid
    anchors = generate_anchor_grid(img_h, img_w, 16)
    return anchors
