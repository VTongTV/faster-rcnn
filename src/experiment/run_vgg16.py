"""run VGG-16 experiments on VOC 2007."""


def run_vgg16_experiment():
    from src.models.faster_rcnn import FasterRCNN
    from src.models.vgg16 import VGG16Backbone
    from src.config import Config
    cfg = Config()
    model = FasterRCNN(VGG16Backbone(), cfg)
    return model
