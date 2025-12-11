"""final validation run with vgg-16 on voc 07+12."""


def run_final_validation():
    from src.models.faster_rcnn import FasterRCNN
    from src.models.vgg16 import VGG16Backbone
    from src.config import Config
    cfg = Config()
    model = FasterRCNN(VGG16Backbone(), cfg)
    return model
