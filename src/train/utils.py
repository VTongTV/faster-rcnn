"""shared training utilities."""
import logging

logger = logging.getLogger(__name__)


def log_iter(iter_count, lr, loss, interval=100):
    if iter_count % interval == 0:
        logger.info(f"iter {iter_count} lr={lr:.6f} loss={loss.item():.4f}")
