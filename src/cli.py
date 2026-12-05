import argparse
import json
from src.pipeline import run_pipeline

def main():
    parser = argparse.ArgumentParser(description="Train and evaluate illiquid bond valuation")
    parser.add_argument("--rows", type=int, default=5000,
                        help="Synthetic demonstration row count; ignored when --input-csv is supplied")
    parser.add_argument("--input-csv", default=None,
                        help="Timestamped observation CSV conforming to README data contract")
    parser.add_argument("--output", default="artifacts")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = run_pipeline(args.rows, args.output, args.seed, input_csv=args.input_csv)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
