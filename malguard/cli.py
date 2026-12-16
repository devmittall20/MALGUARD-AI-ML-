"""Command-line entry points for MalGuard."""
import argparse
import json
from pathlib import Path
from .core import collect_labeled_files, train_model, predict_file

def main():
    parser = argparse.ArgumentParser(description="MalGuard static PE triage")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train from data/raw/{benign,malicious}")
    train.add_argument("--data-dir", default="data")
    train.add_argument("--model", default="models/malguard.joblib")
    scan = commands.add_parser("scan", help="Statically inspect a file with a trained model")
    scan.add_argument("file")
    scan.add_argument("--model", default="models/malguard.joblib")
    args = parser.parse_args()
    if args.command == "train":
        dataset = collect_labeled_files(args.data_dir)
        metrics = train_model(dataset, args.model)
        print(json.dumps(metrics, indent=2))
    else:
        print(json.dumps(predict_file(args.file, args.model), indent=2))

if __name__ == "__main__":
    main()
