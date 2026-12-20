"""Export scores for the fixed archive, without distributing the observations."""

import argparse
from hashlib import sha256
from pathlib import Path

import pandas as pd

from src import weather_models as models
from src.weather_data import DATA_PATH, load_weather


def build(source, destination):
    digest = sha256(source.read_bytes()).hexdigest()
    if digest != "573fd715cd69fcacc4df32024d823b450ae3edaae7e8ff2eeb623adbed424014":
        raise ValueError("Expected the original Rain in Australia v2 CSV. See data/README.md.")
    data = load_weather(source)
    destination.mkdir(parents=True, exist_ok=False)
    for task, expected in (("rain", 25974), ("temperature", 26241), ("clusters", 3000)):
        rows, metrics = models.run_experiment(task, data)
        scores = rows.drop(columns=data.columns).drop(columns="Month", errors="ignore")
        if len(rows) != expected or not rows.index.is_unique or scores.isna().any().any():
            raise ValueError(f"Unexpected output for {task}")
        file = destination / f"{task}.csv.gz"
        scores.to_csv(file, index_label="row_id", lineterminator="\n",
                      compression={"method": "gzip", "mtime": 0})
        restored = pd.read_csv(file, index_col="row_id")
        pd.testing.assert_frame_equal(scores, restored, check_names=False,
                                      check_dtype=False, check_exact=True)
        metrics.to_json(destination / f"{task}.json", orient="records",
                        force_ascii=False, double_precision=15, indent=2)
        print(task, len(rows), metrics.round(4).to_string(index=False), flush=True)
    (destination / "archive.sha256").write_text(digest + "\n", encoding="ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA_PATH)
    parser.add_argument("--out", type=Path, required=True, help="New directory for scores")
    args = parser.parse_args()
    build(args.source, args.out)
