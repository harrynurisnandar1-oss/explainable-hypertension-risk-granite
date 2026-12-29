"""Offline results: train and evaluate a logistic-regression baseline (no API needed).

Example:
    python scripts/run_baseline.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from hypertension_llm.baseline import run_baseline
from hypertension_llm.config import DEFAULT_DATA_PATH, PROJECT_ROOT
from hypertension_llm.data import load_dataset
from hypertension_llm.evaluate import evaluate_predictions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline logistic-regression baseline.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results")
    args = parser.parse_args(argv)

    df = load_dataset(args.data)
    results, weights, _ = run_baseline(df, test_size=args.test_size, seed=args.seed)
    report = evaluate_predictions(results)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output_dir / "baseline_predictions.csv", index_label="patient_id")
    (args.output_dir / "baseline_metrics.json").write_text(json.dumps(report.to_dict(), indent=2))

    print(report.summary())
    print("\nMost influential features (positive = raises hypertension risk):")
    print(weights.head(10).round(3).to_string())
    print(f"\nResults saved to {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
