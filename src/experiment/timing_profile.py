"""timing breakdown profiling per component."""
import torch
import time


def profile_timing(model, img_h=600, img_w=800, num_runs=50):
    """profile backbone, rpn, and roi head separately."""
    model.eval()
    x = torch.randn(1, 3, img_h, img_w)
    device = next(model.parameters()).device
    x = x.to(device)

    for _ in range(5):
        with torch.no_grad():
            _ = model.backbone(x)

    times = {"backbone": 0, "rpn": 0, "roi": 0}
    for _ in range(num_runs):
        with torch.no_grad():
            t0 = time.time()
            features = model.backbone(x)
            times["backbone"] += time.time() - t0

            t0 = time.time()
            rpn_cls, rpn_reg = model.rpn_head(features)
            times["rpn"] += time.time() - t0

            t0 = time.time()
            proposals, scores, cls, reg = model(x, img_h, img_w)
            times["roi"] += time.time() - t0

    for k in times:
        times[k] = times[k] / num_runs * 1000
    return times
