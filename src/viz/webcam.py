"""webcam demo for real-time detection."""
import torch
from src.models.faster_rcnn import FasterRCNN
from src.models.vgg16 import VGG16Backbone
from src.config import Config


def run_webcam(checkpoint_path=None, camera_id=0):
    import cv2
    cfg = Config()
    model = FasterRCNN(VGG16Backbone(), cfg)
    if checkpoint_path:
        state = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(state["model"])
    model.eval()
    cap = cv2.VideoCapture(camera_id)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        img = torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
        h, w = frame.shape[:2]
        with torch.no_grad():
            proposals, scores, cls, reg = model(img.unsqueeze(0), h, w)
        for box in proposals[:20]:
            x1, y1, x2, y2 = box.int().tolist()
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.imshow("faster r-cnn", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    import sys
    ckpt = sys.argv[1] if len(sys.argv) > 1 else None
    run_webcam(ckpt)
