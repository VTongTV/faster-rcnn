"""config-driven experiment runner."""
import logging
from src.config import Config

logger = logging.getLogger(__name__)


class ExperimentRunner:
    def __init__(self, cfg=None, output_dir="outputs"):
        if cfg is None:
            cfg = Config()
        self.cfg = cfg
        self.output_dir = output_dir
        self.results = []

    def run(self, model, dataloader, train_fn, name="experiment"):
        logger.info(f"running experiment: {name}")
        train_fn(model, dataloader, cfg=self.cfg, output_dir=self.output_dir)
        logger.info(f"experiment {name} complete")

    def log_result(self, name, metric, value):
        self.results.append({"name": name, "metric": metric, "value": value})
