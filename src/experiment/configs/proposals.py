"""proposal count ablation. tests 100, 300, 1000, 2000 proposals at test time."""
from src.config import Config


def proposal_count_configs():
    return {f"top{n}": Config(rpn_post_nms_top_n_test=n) for n in [100, 300, 1000, 2000]}
