"""generate final results table from tracking csv."""
import csv


def generate_results_table(csv_path="outputs/results.csv"):
    rows = []
    try:
        with open(csv_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)
    except FileNotFoundError:
        pass
    return rows
