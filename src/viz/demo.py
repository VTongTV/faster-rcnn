"""inference demo script."""
import torch
from src.models.faster_rcnn import FasterRCNN
from src.models.vgg16 import VGG16Backbone
from src.config import Config
from src.data.transforms import resize_to_short_side


def run_demo(image_path, checkpoint_path=None):
    cfg = Config()
    model = FasterRCNN(VGG16Backbone(), cfg)
    if checkpoint_path:
        state = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(state["model"])
    model.eval()
    from PIL import Image
    import torchvision.transforms.functional as F
    img = Image.open(image_path).convert("RGB")
    img_t = F.to_tensor(img)
    img_t, _, scale = resize_to_short_side(img_t, torch.zeros(0, 4))
    with torch.no_grad():
        proposals, scores, cls, reg = model(img_t.unsqueeze(0), 600, int(600 / scale))
    return proposals, scores, cls


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("usage: python -m src.viz.demo <image_path> [checkpoint]")
        sys.exit(1)
    ckpt = sys.argv[2] if len(sys.argv) > 2 else None
    proposals, scores, cls = run_demo(sys.argv[1], ckpt)
    print(f"found {proposals.shape[0]} proposals")
