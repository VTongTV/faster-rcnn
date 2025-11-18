"""selective search baseline using opencv."""
import torch


def selective_search(image, mode="fast"):
    """generate proposals using opencv selective search."""
    import cv2
    if isinstance(image, torch.Tensor):
        image = image.permute(1, 2, 0).cpu().numpy().astype("uint8")
    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(image)
    if mode == "fast":
        ss.switchToSelectiveSearchFast()
    else:
        ss.switchToSelectiveSearchQuality()
    rects = ss.process()
    return torch.tensor(rects, dtype=torch.float32)
