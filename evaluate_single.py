#!/usr/bin/env python3
"""Evaluate a single interaction log using the project's `judge.evaluate_log`.

Usage examples:
  python evaluate_single.py logs/your_log.json
  python evaluate_single.py logs/your_log.json --save
  python evaluate_single.py logs/None_20251225_104625_4a9255.json --model mistral-nemo:12b --save
  python evaluate_single.py logs/your_log.json --model llama3.1 --out evaluations/custom.json
"""
import sys
import json
import argparse
import os
from pathlib import Path

sys.path.append('.')

# Override default judge model before importing
os.environ['LLM_MODEL_NAME'] = os.environ.get('JUDGE_MODEL', 'mistral-nemo:12b')

from judge import evaluate_log


def main():
    p = argparse.ArgumentParser(description='Evaluate a single log file with the LLM judge')
    p.add_argument('log', help='path to the log JSON file')
    p.add_argument('--model', help='optional model name to pass to the judge', default='mistral-nemo:12b')
    p.add_argument('--out', help='optional output file path to write the evaluation JSON')
    p.add_argument('--save', action='store_true', help='save evaluation under evaluations/ as <logstem>.eval.json')
    args = p.parse_args()

    log_path = Path(args.log)
    if not log_path.exists():
        print('Log file not found:', log_path)
        raise SystemExit(2)

    out = evaluate_log(str(log_path), model=args.model)

    # Print pretty output to stdout
    print(json.dumps(out, indent=2))

    # Save if requested
    if args.out or args.save:
        out_dir = Path('logs')
        out_dir.mkdir(exist_ok=True)

        if args.out:
            out_path = Path(args.out)
        else:
            out_path = out_dir / (log_path.stem + '.eval.json')

        with out_path.open('w', encoding='utf-8') as fh:
            json.dump(out, fh, indent=2)

        print('Saved evaluation to', out_path)


if __name__ == '__main__':
    main()
