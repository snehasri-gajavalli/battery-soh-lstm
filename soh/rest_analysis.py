"""Do sudden SOH recoveries follow long rests?  python -m soh.rest_analysis --data-dir data

A "jump" is a cycle-to-cycle SOH rise of at least 0.01. A "long rest" is more than 8 hours between
the starts of consecutive discharges (the median is about 5 hours).
"""
import argparse
import numpy as np
from .data import load_all_rest

JUMP, LONG_HOURS = 0.01, 8.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    for name, series in load_all_rest(ap.parse_args().data_dir).items():
        change = np.diff(series[:, 0])
        jump = change >= JUMP
        long_rest = np.exp(series[1:, 1]) > LONG_HOURS
        print(f"{name}: {(jump & long_rest).sum()} of {jump.sum()} jumps follow a long rest; "
              f"long rests are {long_rest.sum()} of {len(change)} steps")


if __name__ == "__main__":
    main()
