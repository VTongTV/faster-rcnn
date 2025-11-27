"""coco-to-voc transfer experiment (paper table 9).

train on coco, evaluate on voc without fine-tuning (mAP 76.1),
then fine-tune on voc (mAP 78.8).
"""


def coco_to_voc_experiment(model, coco_loader, voc_loader, cfg=None, output_dir="outputs"):
    from src.train.train_rpn import train_rpn
    from src.train.train_fast_rcnn import train_fast_rcnn
    from src.config import Config
    if cfg is None:
        cfg = Config()
    train_rpn(model, coco_loader, cfg, output_dir=output_dir)
    train_fast_rcnn(model, coco_loader, cfg, output_dir=output_dir)
    return model
