"""filter anchors that cross the image boundary.

during training, ignore anchors whose centers fall outside the image or
whose extent crosses the boundary. the paper keeps about 6000 of ~20000
anchors after this filter.
"""
import torch


def filter_cross_boundary(anchors, img_h, img_w, stride=16):
    """return a boolean mask of in-bound anchors."""
    x1 = anchors[:, 0]
    y1 = anchors[:, 1]
    x2 = anchors[:, 2]
    y2 = anchors[:, 3]
    margin = stride / 2
    in_x = (x1 >= -margin) & (x2 <= img_w + margin)
    in_y = (y1 >= -margin) & (y2 <= img_h + margin)
    return in_x & in_y


def keep_inbound_anchors(anchors, img_h, img_w, stride=16):
    """return the subset of anchors that lie inside the image."""
    mask = filter_cross_boundary(anchors, img_h, img_w, stride)
    return anchors[mask], mask


def assign_anchor_targets(anchors, gt_boxes, fg_thresh=0.7, bg_thresh=0.3):
    """assign pos/neg labels to anchors by iou with ground truth.

    returns (labels, gt_indices):
      labels: 1 = positive, 0 = negative, -1 = ignored.
      gt_indices: index of the matched gt box for each positive anchor,
                 -1 for negatives.
    a positive anchor has the highest iou with any gt box, or iou above
    fg_thresh. a negative anchor has iou below bg_thresh with all gt.
    """
    if gt_boxes.numel() == 0:
        labels = torch.full((anchors.shape[0],), -1, dtype=torch.long)
        gt_indices = torch.full((anchors.shape[0],), -1, dtype=torch.long)
        labels[:] = 0
        return labels, gt_indices

    from src.data.iou import iou
    overlaps = iou(anchors, gt_boxes)
    max_iou, gt_idx = overlaps.max(dim=1)

    labels = torch.full((anchors.shape[0],), -1, dtype=torch.long)
    labels[max_iou < bg_thresh] = 0

    high = max_iou >= fg_thresh
    labels[high] = 1

    best_anchor_per_gt = overlaps.argmax(dim=0)
    labels[best_anchor_per_gt] = 1

    gt_indices = gt_idx.clone()
    gt_indices[labels != 1] = -1
    return labels, gt_indices


def sample_anchors(labels, batch_size=256, pos_ratio=0.5):
    """sample batch_size anchors with up to 1:1 pos:neg.

    returns a boolean mask of the sampled anchors. if fewer positives
    than batch_size * pos_ratio, pad with negatives. ignored anchors
    do not count toward the batch.
    """
    pos_idx = (labels == 1).nonzero(as_tuple=False).view(-1)
    neg_idx = (labels == 0).nonzero(as_tuple=False).view(-1)

    n_pos = min(int(batch_size * pos_ratio), pos_idx.numel())
    n_neg = batch_size - n_pos
    n_neg = min(n_neg, neg_idx.numel())

    perm_pos = pos_idx[torch.randperm(pos_idx.numel())[:n_pos]] if n_pos > 0 else torch.empty(0, dtype=torch.long)
    perm_neg = neg_idx[torch.randperm(neg_idx.numel())[:n_neg]] if n_neg > 0 else torch.empty(0, dtype=torch.long)

    mask = torch.zeros(labels.shape[0], dtype=torch.bool)
    if perm_pos.numel() > 0:
        mask[perm_pos] = True
    if perm_neg.numel() > 0:
        mask[perm_neg] = True
    return mask
