"""experiment configs for ZF and VGG-16 backbones."""
from src.config import Config


def zf_config():
    return Config(
        rpn_layer_dim_zf=256,
        anchors_per_loc=9,
        rpn_post_nms_top_n_test=300,
    )


def vgg16_config():
    return Config(
        rpn_layer_dim_vgg=512,
        anchors_per_loc=9,
        rpn_post_nms_top_n_test=300,
    )
