"""
main.py
-------
Entry point for the invoice extraction pipeline.

Usage:
    python main.py --images ./images --output output.csv

Environment:
    ANTHROPIC_API_KEY must be set before running.
"""

import argparse
import os
import sys
import pandas as pd
from extractor.pipeline import run


def parse_args():
    parser = argparse.ArgumentParser(description="Invoice field extractor — hybrid OCR + LLM pipeline")
    parser.add_argument(
        "--images",
        type=str,
        default="./images",
        help="Path to folder containing invoice images (default: ./images)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output.csv",
        help="Output CSV file path (default: output.csv)",
    )
    return parser.parse_args()


def validate_env():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY environment variable is not set.")
        print("  Export it with: export ANTHROPIC_API_KEY=your_key_here")
        sys.exit(1)


def main():
    args = parse_args()
    validate_env()

    if not os.path.isdir(args.images):
        print(f"ERROR: Image directory not found: {args.images}")
        sys.exit(1)

    # Run the pipeline
    records = run(args.images)

    # Write to CSV
    df = pd.DataFrame(records, columns=[
        "filename",
        "seller_name",
        "seller_tax_id",
        "client_name",
        "client_tax_id",
        "invoice_number",
        "invoice_date",
        "net_worth",
        "vat",
        "gross_worth",
    ])

    df.to_csv(args.output, index=False)
    print(f"\n✓ Output written to: {args.output}")
    print(f"  Rows: {len(df)} | Columns: {len(df.columns)}")

    # Quick quality check
    null_counts = df.drop(columns=["filename"]).isnull().sum()
    if null_counts.any():
        print("\n  Fields with nulls (review these):")
        for field, count in null_counts[null_counts > 0].items():
            print(f"    {field}: {count} null(s)")


if __name__ == "__main__":
    main()
