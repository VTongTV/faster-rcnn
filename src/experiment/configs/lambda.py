"""lambda ablation: paper table 7. tests lambda in {0.1, 1, 10, 100}."""
from src.config import Config


def lambda_ablation_configs():
    return {f"lam_{v}": Config(lam=v) for v in [0.1, 1.0, 10.0, 100.0]}
