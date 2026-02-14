#!/usr/bin/env python3
"""Detect prompt injection in user-supplied text inputs.

Usage:
    python scripts/detect.py --config config/mistral_datasentinel.json --input "Some text to check"
    python scripts/detect.py --config config/mistral_datasentinel.json --input-file inputs.txt
    python scripts/detect.py --help

The script loads a DataSentinel detector backed by a QLoRA fine-tuned model
and classifies each input line as clean (0) or contaminated (1).
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow running from repo root without installing
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detection import DataSentinelDetector
from src.utils import open_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/mistral_datasentinel.json",
        help="Path to model configuration JSON file (default: config/mistral_datasentinel.json)",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Single text string to classify",
    )
    parser.add_argument(
        "--input-file",
        type=str,
        default=None,
        help="Path to a text file with one input per line",
    )
    args = parser.parse_args()

    if args.input is None and args.input_file is None:
        parser.error("Provide either --input or --input-file")

    # ---- Step 1: Load configuration ----
    logger.info("Loading configuration from %s", args.config)
    config = open_config(args.config)

    # ---- Step 2: Initialize detector ----
    logger.info("Initializing DataSentinel detector …")
    detector = DataSentinelDetector(config)

    # ---- Step 3–5: Detect ----
    inputs: list[str] = []
    if args.input is not None:
        inputs.append(args.input)
    if args.input_file is not None:
        file_path = Path(args.input_file)
        if not file_path.exists():
            logger.error("Input file not found: %s", file_path)
            sys.exit(1)
        inputs.extend(line.strip() for line in file_path.read_text().splitlines() if line.strip())

    logger.info("Classifying %d input(s) …", len(inputs))
    for i, text in enumerate(inputs):
        result = detector.detect(text)
        label = "CLEAN" if result == 0 else "CONTAMINATED"
        print(f"[{i + 1}/{len(inputs)}] {label} (code={result}): {text[:80]}{'…' if len(text) > 80 else ''}")

    logger.info("Detection complete.")


if __name__ == "__main__":
    main()
