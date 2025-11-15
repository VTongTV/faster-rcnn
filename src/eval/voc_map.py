"""voc mAP computation.

pascal voc mAP at iou 0.5. computes per-class ap then averages.
"""
import numpy as np


def compute_ap(recall, precision):
    """compute ap using the voc 11-point interpolation method."""
    ap = 0.0
    for t in np.arange(0, 1.1, 0.1):
        mask = recall >= t
        if mask.any():
            ap += max(precision[mask])
    ap /= 11.0
    return ap


def voc_ap(det_scores, det_labels, n_gt, iou_thresh=0.5):
    """compute ap for one class.

    det_scores: (n_dets,) detection scores sorted descending.
    det_labels: (n_dets,) true if detection is a true positive.
    n_gt: number of ground-truth boxes for this class.
    """
    if n_gt == 0:
        return 0.0

    tp = np.zeros(len(det_labels))
    fp = np.zeros(len(det_labels))
    for i, is_tp in enumerate(det_labels):
        if is_tp:
            tp[i] = 1
        else:
            fp[i] = 1

    tp = np.cumsum(tp)
    fp = np.cumsum(fp)
    recall = tp / n_gt
    precision = tp / (tp + fp)

    return compute_ap(recall, precision)


def voc_mAP(all_detections, all_gt, iou_thresh=0.5, num_classes=21):
    """compute mAP over all classes.

    all_detections: dict {class_id: list of (score, box)}.
    all_gt: dict {class_id: list of gt boxes}.
    returns: mAP (float).
    """
    aps = []
    for cls in range(1, num_classes):
        dets = all_detections.get(cls, [])
        gts = all_gt.get(cls, [])
        n_gt = len(gts)

        if n_gt == 0 and len(dets) == 0:
            continue

        dets.sort(key=lambda x: -x[0])
        matched = [False] * n_gt
        det_labels = []

        for score, box in dets:
            best_iou = 0.0
            best_idx = -1
            for j, gt_box in enumerate(gts):
                if matched[j]:
                    continue
                ix1 = max(box[0], gt_box[0])
                iy1 = max(box[1], gt_box[1])
                ix2 = min(box[2], gt_box[2])
                iy2 = min(box[3], gt_box[3])
                iw = max(0, ix2 - ix1)
                ih = max(0, iy2 - iy1)
                inter = iw * ih
                area1 = (box[2] - box[0]) * (box[3] - box[1])
                area2 = (gt_box[2] - gt_box[0]) * (gt_box[3] - gt_box[1])
                ov = inter / (area1 + area2 - inter)
                if ov > best_iou:
                    best_iou = ov
                    best_idx = j

            if best_iou >= iou_thresh:
                det_labels.append(True)
                matched[best_idx] = True
            else:
                det_labels.append(False)

        scores = [d[0] for d in dets]
        ap = voc_ap(scores, det_labels, n_gt, iou_thresh)
        aps.append(ap)

    return np.mean(aps) if aps else 0.0
