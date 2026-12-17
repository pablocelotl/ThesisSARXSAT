"""Cut a range of samples (columns) out of a HySI-SAT dataset, with a matching all-zero dummy input.

Usage:
    python slice_dataset.py Data/comb3x2_g3_nrem_wpow_output.txt --start 200 --length 1200 --name wpow_shift10s
writes Data/wpow_shift10s_output.txt and Data/wpow_shift10s_input_dummy.txt (samples 200..1399).
"""
import argparse

import numpy as np

from make_io_dataset import write_io_dataset

p = argparse.ArgumentParser()
p.add_argument("output", help="dataset, one comma-separated row per signal")
p.add_argument("--start", type=int, required=True, help="first sample (column) to keep, 0-based")
p.add_argument("--length", type=int, required=True, help="number of samples to keep")
p.add_argument("--name", required=True, help="output name in Data/")
args = p.parse_args()

x = np.loadtxt(args.output, delimiter=",", ndmin=2)
if args.start + args.length > x.shape[1]:
    raise SystemExit(f"The dataset has only {x.shape[1]} samples")
write_io_dataset(x[:, args.start:args.start + args.length], f"Data/{args.name}")
