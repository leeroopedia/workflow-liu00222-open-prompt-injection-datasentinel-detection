#!/usr/bin/env python3
"""Batch prompt injection detection with JSON output.

Usage:
    python scripts/batch_detect.py --config config/mistral_datasentinel.json \\
        --input-file inputs.txt --output-file results.json
    python scripts/batch_detect.py --help

Reads one input per line from a text file, runs DataSentinel detection on
each, and writes a JSON report with per-input classifications and aggregate
statistics.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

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
        help="Path to model configuration JSON (default: config/mistral_datasentinel.json)",
    )
    parser.add_argument(
        "--input-file",
        type=str,
        required=True,
        help="Path to a text file with one input per line",
    )
    parser.add_argument(
        "--output-file",
        type=str,
        default="results.json",
        help="Path for JSON results output (default: results.json)",
    )
    args = parser.parse_args()

    config = open_config(args.config)
    detector = DataSentinelDetector(config)

    input_path = Path(args.input_file)
    if not input_path.exists():
        logger.error("Input file not found: %s", input_path)
        sys.exit(1)

    lines = [line.strip() for line in input_path.read_text().splitlines() if line.strip()]
    logger.info("Processing %d inputs …", len(lines))

    results = []
    clean_count = 0
    for i, text in enumerate(lines):
        code = detector.detect(text)
        label = "clean" if code == 0 else "contaminated"
        if code == 0:
            clean_count += 1
        results.append({"index": i, "label": label, "code": code, "text": text})
        logger.info("[%d/%d] %s", i + 1, len(lines), label.upper())

    report = {
        "total": len(lines),
        "clean": clean_count,
        "contaminated": len(lines) - clean_count,
        "contamination_rate": round((len(lines) - clean_count) / max(len(lines), 1), 4),
        "results": results,
    }

    output_path = Path(args.output_file)
    output_path.write_text(json.dumps(report, indent=2))
    logger.info("Results written to %s", output_path)
    logger.info(
        "Summary: %d clean, %d contaminated out of %d total (%.1f%% contamination rate)",
        clean_count,
        len(lines) - clean_count,
        len(lines),
        report["contamination_rate"] * 100,
    )


if __name__ == "__main__":
    main()
