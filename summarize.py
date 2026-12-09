#!/usr/bin/env python3
"""summarize.py - read the saved outputs and print the numbers the report tables need."""
import os
import re
import sys

out = sys.argv[1] if len(sys.argv) > 1 else "outputs"


def read(name):
    path = os.path.join(out, name)
    return open(path, errors="replace").read() if os.path.exists(path) else ""


print("---- environment ----")
q = read("gpu_query.txt").strip().splitlines()
if len(q) > 1:
    print("gpu query :", q[1])
m = re.search(r"CUDA Version:\s*([\d.]+)", read("nvidia_smi.txt"))
print("CUDA version (nvidia-smi):", m.group(1) if m else "?")
m = re.search(r"release ([\d.]+), (V[\d.]+)", read("nvcc_version.txt"))
print("nvcc version:", f"{m.group(1)} ({m.group(2)})" if m else "?")

# ---------------- task 1
print("\n---- task 1: launch configurations ----")
print("blocks x threads | total | warps/block | each index once? | lines in block order?")
for b, t in [(3, 4), (2, 8), (1, 40), (4, 32)]:
    txt = read(f"thread_index_{b}x{t}.txt")
    rows = re.findall(r"block (\d+) thread (\d+) -> global (\d+) \(warp (\d+), lane (\d+)\)", txt)
    total = b * t
    gids = sorted(int(r[2]) for r in rows)
    once = gids == list(range(total))
    blocks_seq = [int(r[0]) for r in rows]
    in_order = blocks_seq == sorted(blocks_seq)
    warps = (t + 31) // 32
    print(f"{b} x {t:<14} | {total:<5} | {warps:<11} | {'Y' if once else 'N':<16} | {'Y' if in_order else 'N'}")
    if (b, t) == (1, 40):
        for r in rows:
            if int(r[2]) == 35:
                print(f"   thread 35 in the 1 x 40 run: warp {r[3]}, lane {r[4]}")
a, b2 = read("thread_index.txt"), read("thread_index_run2.txt")
body = lambda s: [l for l in s.splitlines() if l.startswith("block")]
print("two runs of the original config:",
      "same line order" if body(a) == body(b2) else "line order differs between the runs")

# ---------------- task 3
print("\n---- task 3: vector addition (ms), second run ----")
print("N | H2D | kernel | D2H | GPU total | CPU | correct")
for n in (1048576, 4194304, 16777216, 33554432):
    txt = read(f"vecadd_{n}.txt")
    g = lambda pat: (re.search(pat, txt).group(1) if re.search(pat, txt) else "?")
    print(n, "|", g(r"H2D\s*:\s*([\d.]+)"), "|", g(r"kernel\s*:\s*([\d.]+)"), "|", g(r"D2H\s*:\s*([\d.]+)"),
          "|", g(r"GPU total.*?:\s*([\d.]+)"), "|", g(r"CPU\s*:\s*([\d.]+)"), "|",
          "Y" if "correct=YES" in txt else "N")
txt = read("vecadd_16777216.txt")
bw = re.search(r"effective kernel bandwidth\s*:\s*([\d.]+)", txt)
h2d = re.search(r"H2D\s*:\s*([\d.]+)", txt)
if bw and h2d:
    nbytes = 16777216 * 4
    rate = 2 * nbytes / (float(h2d.group(1)) * 1e6)     # two arrays are copied
    print(f"N = 16777216: effective kernel bandwidth {bw.group(1)} GB/s, "
          f"H2D rate {rate:.1f} GB/s (2 x {nbytes} bytes in {h2d.group(1)} ms)")

# ---------------- task 4
print("\n---- task 4: block size sweep ----")
for label, name in (("run 1", "sweep_run1.txt"), ("run 2 (recorded)", "sweep.txt")):
    rows = []
    for line in read(name).splitlines():
        p = line.strip().split(",")
        if p[0] == "csv" and p[1] != "block_size":
            rows.append((int(p[1]), int(p[2]), float(p[3]), float(p[4]), float(p[6]), p[7]))
    print(label)
    print("block | grid | kernel ms | GB/s | occupancy % | correct")
    for r in sorted(rows):
        print(f"{r[0]:<5} | {r[1]:<8} | {r[2]:<9} | {r[3]:<6} | {r[4]:<5} | {r[5]}")
    if rows and label.startswith("run 2"):
        best = min(rows, key=lambda r: r[2])
        worst = max(rows, key=lambda r: r[2])
        print(f"best block size {best[0]} ({best[2]} ms), slowest {worst[0]} ({worst[2]} ms), "
              f"slowest/best = {worst[2] / best[2]:.2f}x")

# ---------------- task 5
print("\n---- task 5 (optional): image kernels, second run ----")
print("block | grayscale ms | box blur ms | correct")
for s in (8, 16, 32):
    txt = read(f"image_{s}x{s}.txt")
    gm = re.search(r"grayscale:\s*([\d.]+) ms correct=(\w+)", txt)
    bm = re.search(r"box blur\s*:\s*([\d.]+) ms correct=(\w+)", txt)
    if gm and bm:
        ok = "Y" if gm.group(2) == "YES" and bm.group(2) == "YES" else "N"
        print(f"{s} x {s} | {gm.group(1)} | {bm.group(1)} | {ok}")
