"""profile memory usage during training."""
import torch


def profile_training_memory(model, dataloader, cfg=None, max_iters=10):
    if not torch.cuda.is_available():
        return {"peak_mb": 0}
    device = torch.device("cuda")
    model = model.to(device)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    for i, (images, gt_boxes, gt_labels, img_h, img_w) in enumerate(dataloader):
        if i >= max_iters:
            break
        images = images.to(device)
        features = model.backbone(images)
        _ = model(images, img_h[0].item(), img_w[0].item())
    peak = torch.cuda.max_memory_allocated() / 1e6
    return {"peak_mb": peak}
