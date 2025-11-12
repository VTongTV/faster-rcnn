"""training logger. logs metrics, lr, and time to csv and console."""
import logging
import csv
import time
import os


class TrainingLogger:
    def __init__(self, log_dir="outputs", name="train"):
        os.makedirs(log_dir, exist_ok=True)
        self.csv_path = os.path.join(log_dir, f"{name}.csv")
        self.logger = logging.getLogger(name)
        self.fields = ["iteration", "loss", "lr", "time"]
        self._start = time.time()
        with open(self.csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(self.fields)

    def log(self, iteration, loss, lr):
        elapsed = time.time() - self._start
        row = [iteration, f"{loss:.6f}", f"{lr:.6f}", f"{elapsed:.2f}"]
        with open(self.csv_path, "a", newline="") as f:
            w = csv.writer(f)
            w.writerow(row)
        self.logger.info(f"iter {iteration} loss={loss:.4f} lr={lr:.6f} time={elapsed:.1f}s")
