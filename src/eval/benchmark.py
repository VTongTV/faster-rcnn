"""benchmark inference speed."""
import torch
import time


def benchmark_inference(model, img_h=600, img_w=800, num_warmup=10, num_runs=100):
    model.eval()
    x = torch.randn(1, 3, img_h, img_w)
    device = next(model.parameters()).device
    x = x.to(device)
    for _ in range(num_warmup):
        with torch.no_grad():
            _ = model(x, img_h, img_w)
    t0 = time.time()
    for _ in range(num_runs):
        with torch.no_grad():
            _ = model(x, img_h, img_w)
    elapsed = (time.time() - t0) / num_runs * 1000
    return {"ms_per_image": elapsed, "fps": 1000 / elapsed}
