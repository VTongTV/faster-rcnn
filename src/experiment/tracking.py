"""results tracking to csv."""
import csv
import os


class ResultsTracker:
    def __init__(self, path="outputs/results.csv"):
        self.path = path
        self.fields = ["name", "metric", "value"]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(self.fields)

    def log(self, name, metric, value):
        with open(self.path, "a", newline="") as f:
            w = csv.writer(f)
            w.writerow([name, metric, value])
