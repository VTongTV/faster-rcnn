"""edge boxes baseline using opencv."""
import torch


def edge_boxes(image, max_proposals=2000):
    """generate proposals using opencv edge boxes."""
    import cv2
    if isinstance(image, torch.Tensor):
        image = image.permute(1, 2, 0).cpu().numpy().astype("uint8")
    edge_detection = cv2.ximgproc.createStructuredEdgeDetection()
    rgb = image.astype("float32") / 255.0
    edges = edge_detection.detectEdges(rgb)
    boxes = cv2.ximgproc.getStructuredEdgeBoxes(edges)
    return torch.tensor(boxes[:max_proposals], dtype=torch.float32)
