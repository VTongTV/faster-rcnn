"""run baseline experiments (SS, EB)."""


def run_baseline_ss(model, dataloader, cfg=None, output_dir="outputs"):
    from src.baseline.train_ss import train_with_ss
    train_with_ss(model, dataloader, cfg, output_dir=output_dir)


def run_baseline_eb(model, dataloader, cfg=None, output_dir="outputs"):
    from src.baseline.train_eb import train_with_eb
    train_with_eb(model, dataloader, cfg, output_dir=output_dir)
