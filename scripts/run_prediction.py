"""Command-line entry point: predict hypertension for a sample of patients and report metrics.

Example:
    python scripts/run_prediction.py --n-samples 20 --seed 42
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from hypertension_llm.config import DEFAULT_DATA_PATH, DEFAULT_OUTPUT_PATH, GenerationConfig
from hypertension_llm.data import load_dataset, sample_patients
from hypertension_llm.evaluate import evaluate_predictions
from hypertension_llm.model import get_llm
from hypertension_llm.predict import predict_batch


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Explainable hypertension risk prediction with IBM Granite 3.3 8B Instruct."
    )
    parser.add_argument(
        "--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to the CSV dataset."
    )
    parser.add_argument("--n-samples", type=int, default=20, help="Number of patients to evaluate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling.")
    parser.add_argument("--no-stratify", action="store_true", help="Disable stratified sampling.")
    parser.add_argument("--temperature", type=float, default=GenerationConfig.temperature)
    parser.add_argument("--max-tokens", type=int, default=GenerationConfig.max_tokens)
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Where to write predictions (CSV)."
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)

    df = load_dataset(args.data)
    patients = sample_patients(df, args.n_samples, seed=args.seed, stratify=not args.no_stratify)

    config = GenerationConfig(temperature=args.temperature, max_tokens=args.max_tokens)
    llm = get_llm(config)

    results = predict_batch(llm, patients)
    report = evaluate_predictions(results)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index_label="patient_id")
    metrics_path = args.output.with_name(args.output.stem + "_metrics.json")
    metrics_path.write_text(json.dumps(report.to_dict(), indent=2))

    print("\n" + report.summary())
    print(f"\nPredictions saved to {args.output}")
    print(f"Metrics saved to {metrics_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
