from dataclasses import dataclass, field


@dataclass
class Config:
    sgd_momentum: float = 0.9
    weight_decay: float = 5e-4

    lr_initial: float = 1e-3
    lr_decayed: float = 1e-4
    lr_pascal_iters: int = 80_000

    lr_coco_initial: float = 3e-3
    lr_coco_decayed: float = 3e-4
    lr_coco_iters: int = 320_000

    rpn_batch_size: int = 256
    rpn_pos_ratio: float = 0.5
    rpn_fg_thresh: float = 0.7
    rpn_bg_thresh: float = 0.3
    rpn_nms_thresh: float = 0.7
    rpn_pre_nms_top_n: int = 12_000
    rpn_post_nms_top_n_train: int = 2_000
    rpn_post_nms_top_n_test: int = 300

    fast_rcnn_batch_size: int = 64
    fast_rcnn_fg_ratio: float = 0.25
    fast_rcnn_fg_thresh: float = 0.5
    fast_rcnn_bg_thresh_hi: float = 0.5
    fast_rcnn_bg_thresh_lo_pascal: float = 0.1
    fast_rcnn_bg_thresh_lo_coco: float = 0.0

    lam: float = 10.0

    image_short_side: int = 600
    backbone_stride: int = 16

    num_classes_pascal: int = 21
    num_classes_coco: int = 81

    anchor_scales_pascal: tuple = (128, 256, 512)
    anchor_ratios: tuple = (0.5, 1.0, 2.0)
    anchors_per_loc: int = 9

    anchor_scales_coco: tuple = (64, 128, 256, 512)
    anchors_per_loc_coco: int = 12

    rpn_layer_dim_zf: int = 256
    rpn_layer_dim_vgg: int = 512
    rpn_window_size: int = 3

    roi_pool_size: int = 6

    bbox_reg_inside_weights: tuple = (1.0, 1.0, 1.0, 1.0)

    def __post_init__(self):
        assert 0 < self.rpn_fg_thresh <= 1.0
        assert 0 <= self.rpn_bg_thresh < self.rpn_fg_thresh
        assert self.rpn_batch_size > 0
        assert self.anchors_per_loc == len(self.anchor_scales_pascal) * len(self.anchor_ratios)
        assert self.lr_initial > self.lr_decayed > 0
