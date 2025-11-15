"""per-class ap computation for detailed evaluation."""
from src.eval.voc_map import voc_ap


def per_class_ap(all_detections, all_gt, iou_thresh=0.5, num_classes=21):
    """return dict of class_id -> ap."""
    results = {}
    for cls in range(1, num_classes):
        dets = all_detections.get(cls, [])
        gts = all_gt.get(cls, [])
        n_gt = len(gts)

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
                ov = inter / (area1 + area2 - inter + 1e-10)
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
        results[cls] = ap

    return results
