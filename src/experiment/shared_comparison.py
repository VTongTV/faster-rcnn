"""shared vs unshared features comparison.

unshared: stop after step 2 of 4-step training (two separate networks).
shared: complete all 4 steps (shared conv features).
"""
from src.train.alternating import alternating_steps_1_2, alternating_steps_3_4


def run_unshared(model, dataloader, cfg=None, output_dir="outputs"):
    return alternating_steps_1_2(model, dataloader, cfg, output_dir)


def run_shared(model, dataloader, cfg=None, output_dir="outputs"):
    alternating_steps_1_2(model, dataloader, cfg, output_dir)
    alternating_steps_3_4(model, dataloader, cfg, output_dir)
    return model
