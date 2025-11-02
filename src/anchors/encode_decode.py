"""bbox encoding and decoding per paper eq. 2.

encode: ground-truth box vs anchor -> 4 deltas (t_x, t_y, t_w, t_h).
decode: predicted deltas vs anchor -> predicted box.
the parameterization is translation and scale invariant.
"""
import torch


def _to_center(boxes):
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    return cx, cy, w, h


def encode_boxes(boxes, anchors):
    """return (n, 4) deltas. boxes and anchors are xyxy, same length n."""
    gx, gy, gw, gh = _to_center(boxes)
    ax, ay, aw, ah = _to_center(anchors)
    dx = (gx - ax) / aw
    dy = (gy - ay) / ah
    dw = torch.log(gw / aw)
    dh = torch.log(gh / ah)
    return torch.stack([dx, dy, dw, dh], dim=1)


def decode_boxes(deltas, anchors):
    """return (n, 4) xyxy boxes from deltas and anchors."""
    ax, ay, aw, ah = _to_center(anchors)
    dx = deltas[:, 0]
    dy = deltas[:, 1]
    dw = deltas[:, 2]
    dh = deltas[:, 3]
    px = dx * aw + ax
    py = dy * ah + ay
    pw = torch.exp(dw) * aw
    ph = torch.exp(dh) * ah
    x1 = px - pw / 2
    y1 = py - ph / 2
    x2 = px + pw / 2
    y2 = py + ph / 2
    return torch.stack([x1, y1, x2, y2], dim=1)


def clip_boxes_to_image(boxes, img_h, img_w):
    """clip xyxy boxes to the image boundary and return the clipped boxes."""
    new = boxes.clone()
    new[:, 0] = new[:, 0].clamp(min=0, max=img_w)
    new[:, 1] = new[:, 1].clamp(min=0, max=img_h)
    new[:, 2] = new[:, 2].clamp(min=0, max=img_w)
    new[:, 3] = new[:, 3].clamp(min=0, max=img_h)
    return new
