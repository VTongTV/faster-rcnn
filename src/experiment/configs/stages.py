"""one-stage vs two-stage comparison experiment."""
from src.config import Config


def one_stage_config():
    return Config(rpn_post_nms_top_n_train=20000, rpn_post_nms_top_n_test=20000)


def two_stage_config():
    return Config(rpn_post_nms_top_n_train=2000, rpn_post_nms_top_n_test=300)
