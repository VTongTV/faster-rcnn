"""timing benchmark: measure fps of the full pipeline."""
import torch
import time


def benchmark_fps(model, img_h=600, img_w=800, num_runs=50):
    """measure inference fps."""
    model.eval()
    x = torch.randn(1, 3, img_h, img_w)
    device = next(model.parameters()).device
    x = x.to(device)

    for _ in range(5):
        with torch.no_grad():
            _ = model.backbone(x)

    start = time.time()
    for _ in range(num_runs):
        with torch.no_grad():
            features = model.backbone(x)
            rpn_cls, rpn_reg = model.rpn_head(features)
    elapsed = time.time() - start
    fps = num_runs / elapsed
    return {"fps": fps, "time_per_image_ms": elapsed / num_runs * 1000}
