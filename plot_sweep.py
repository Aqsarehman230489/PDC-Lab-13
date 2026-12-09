#!/usr/bin/env python3
"""plot_sweep.py - read the 'csv,...' lines of the block-size sweep and draw two charts."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def read(path):
    rows = []
    for line in open(path):
        parts = line.strip().split(",")
        if parts[0] == "csv" and parts[1] != "block_size":
            rows.append((int(parts[1]), float(parts[3]), float(parts[4])))
    return sorted(rows)

def main():
    if len(sys.argv) < 2:
        sys.exit("usage: plot_sweep.py sweep.txt [-o prefix]")
    prefix = sys.argv[sys.argv.index("-o") + 1] if "-o" in sys.argv else "sweep"
    rows = read(sys.argv[1])
    if not rows:
        sys.exit("no csv lines found")
    sizes = [str(r[0]) for r in rows]
    best = min(r[1] for r in rows)
    print(f"{'block':>6} {'kernel ms':>10} {'GB/s':>8} {'vs best':>8}")
    for b, ms, gbs in rows:
        print(f"{b:>6} {ms:>10.4f} {gbs:>8.1f} {ms / best:>7.2f}x")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].bar(sizes, [r[1] for r in rows], color="#2F5496")
    ax[0].set_xlabel("threads per block")
    ax[0].set_ylabel("kernel time (ms)")
    ax[0].set_title("Kernel time")
    ax[1].bar(sizes, [r[2] for r in rows], color="#9C1C28")
    ax[1].set_xlabel("threads per block")
    ax[1].set_ylabel("bandwidth (GB/s)")
    ax[1].set_title("Effective bandwidth")
    fig.tight_layout()
    fig.savefig(prefix + "_blocks.png", dpi=150)
    print("wrote", prefix + "_blocks.png")

main()
