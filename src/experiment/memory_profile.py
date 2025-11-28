"""gpu memory profiling."""
import torch


def profile_memory(model, img_h=600, img_w=800):
    """measure peak gpu memory usage."""
    if not torch.cuda.is_available():
        return {"peak_mb": 0, "allocated_mb": 0}
    device = torch.device("cuda")
    model = model.to(device)
    x = torch.randn(1, 3, img_h, img_w, device=device)
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        _ = model(x, img_h, img_w)
    peak = torch.cuda.max_memory_allocated() / 1e6
    alloc = torch.cuda.memory_allocated() / 1e6
    return {"peak_mb": peak, "allocated_mb": alloc}
