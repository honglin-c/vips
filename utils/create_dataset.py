#!/usr/bin/env python3
import argparse
from pathlib import Path

from data_loaders.truebones.truebones_utils.motion_process import create_data_samples
from data_loaders.truebones.truebones_utils.param_utils import RAW_DATA_DIR, DATASET_DIR


def parse_args():
    p = argparse.ArgumentParser()

    # Defaults come from param_utils "macros"
    p.add_argument(
        "--raw_data_dir",
        default=RAW_DATA_DIR,
        help="Root RAW_DATA_DIR (default: RAW_DATA_DIR from param_utils)",
    )
    p.add_argument(
        "--dataset_dir",
        default=DATASET_DIR,
        help="Output DATASET_DIR (default: DATASET_DIR from param_utils)",
    )

    return p.parse_args()


def main():
    args = parse_args()

    raw_data_dir = str(Path(args.raw_data_dir).expanduser().resolve())
    dataset_dir  = str(Path(args.dataset_dir).expanduser().resolve())

    # Assumes create_data_samples accepts these kwargs
    create_data_samples(raw_data_dir=raw_data_dir, dataset_dir=dataset_dir)


if __name__ == "__main__":
    main()