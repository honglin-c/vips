#!/usr/bin/env python3
import argparse
from pathlib import Path

from data_loaders.truebones.truebones_utils.motion_process import create_test_data_samples
from data_loaders.truebones.truebones_utils.param_utils import (
    TEST_RAW_DATA_DIR,
    TEST_DATASET_DIR,
    DATASET_DIR,   # training dataset output dir macro (default)
)


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--raw_data_dir",
        default=TEST_RAW_DATA_DIR,
        help="Root TEST_RAW_DATA_DIR (default: TEST_RAW_DATA_DIR from param_utils)",
    )
    p.add_argument(
        "--dataset_dir",
        default=TEST_DATASET_DIR,
        help="Output TEST_DATASET_DIR (default: TEST_DATASET_DIR from param_utils)",
    )
    p.add_argument(
        "--train_dataset_dir",
        default=DATASET_DIR,
        help="Training dataset output dir containing cond.npy (default: DATASET_DIR from param_utils)",
    )

    return p.parse_args()


def main():
    args = parse_args()

    raw_data_dir = str(Path(args.raw_data_dir).expanduser().resolve())
    dataset_dir  = str(Path(args.dataset_dir).expanduser().resolve())
    train_dataset_dir = str(Path(args.train_dataset_dir).expanduser().resolve())

    create_test_data_samples(
        test_raw_data_dir=raw_data_dir,
        test_dataset_dir=dataset_dir,
        train_dataset_dir=train_dataset_dir,
    )


if __name__ == "__main__":
    main()