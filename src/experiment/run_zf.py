"""run ZF experiments on VOC 2007."""


def run_zf_experiment():
    from src.models.faster_rcnn import FasterRCNN
    from src.models.zf import ZFBackbone
    from src.config import Config
    cfg = Config()
    model = FasterRCNN(ZFBackbone(), cfg)
    return model
