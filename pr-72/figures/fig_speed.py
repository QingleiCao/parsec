#!/usr/bin/env python3
"""Figure 1 of the report of QingleiCao/parsec#72: tiles that are only read are sent once, and GEMM is back at its old rate.
Data: ../results/gpu-fixpr.csv (rates; the test does not time pass 1, and pass 2, rep 1 in the file, is left out) and ../results/stats.txt (bytes)."""
import csv, collections, os, re, statistics as st, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import figtools as ft  # noqa: E402
plt.style.use(os.path.join(HERE, "paper.mplstyle"))
OLD, BASE, HEAD = "8bd668a17", "e444c7805", "fb2b426b4"
sent = {}
for block in open(os.path.join(HERE, "..", "results", "stats.txt")).read().split("=== ")[1:]:
    c, n = re.match(r"(\w+), (\d+) passes", block).groups()
    # the row of the GPU: required in, then transferred from the host
    sent[c, int(n)] = float(re.findall(r"([\d.]+)GB", block.split("Dev  1")[1].split("\n")[0])[1])
rate = collections.defaultdict(list)
for x in csv.DictReader(open(os.path.join(HERE, "..", "results", "gpu-fixpr.csv"))):
    if x["bench"].startswith("gemm") and x["rep"] != "1":
        rate[x["bench"], x["commit"]].append(float(x["value"]) / 1000)
print(sent, {k: (len(v), round(st.median(v), 3)) for k, v in rate.items()})
fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.45), gridspec_kw=dict(width_ratios=[1, 1.75]))
for i, n in enumerate((1, 6)):
    for c, dx, col in ((BASE, -0.19, ft.GRAY), (HEAD, 0.19, ft.BLUE)):
        a.bar(i + dx, sent[c, n], width=0.34, color=col, zorder=3)
        a.text(i + dx, sent[c, n] + 0.12, f"{sent[c, n]:.1f}", ha="center", va="bottom", fontsize=8, color=ft.INK)
a.set_xticks([0, 1]); a.set_xticklabels(["1 pass", "6 passes"]); a.set_ylabel("Sent to the GPU (GB)"); a.set_ylim(0, 7.6); a.tick_params(axis="x", length=0)
B = ["gemm-n8192-b512", "gemm-n8192-b1024", "gemm-n16384-b2048"]
for c, dx, col, mk, lab in ((OLD, -0.2, ft.TEAL, "s", "before #931"), (BASE, 0, ft.GRAY, "^", "master"), (HEAD, 0.2, ft.BLUE, "o", "this PR")):
    for i, bench in enumerate(B):
        v = sorted(rate[bench, c]); m = st.median(v); lo, hi = v[len(v) // 4], v[3 * len(v) // 4]
        b.errorbar(i + dx, m, yerr=[[m - lo], [hi - m]], fmt=mk, color=col, ms=5, elinewidth=1.0, capsize=2.2, label=lab if i == 0 else None, zorder=3)
        if c == HEAD:
            d = 100 * (m / st.median(rate[bench, BASE]) - 1)
            b.text(i + dx + 0.09, m, f"{d:+.0f}%" if abs(d) >= 1 else "same", ha="left", va="center", fontsize=8, color=ft.INK)
b.set_xticks(range(3)); b.set_xticklabels(["512", "1024", "2048"]); b.set_xlabel("Tile size (n = 8192, 8192, 16384)"); b.set_ylabel("GEMM rate (TFlop/s)")
b.set_ylim(0, 8.2); b.set_xlim(-0.5, 2.6); b.legend(loc="lower right", frameon=False, ncol=3, handletextpad=0.1, columnspacing=0.9)
a.text(-0.28, 1.04, "(a)", transform=a.transAxes, fontsize=9, fontweight="bold"); b.text(-0.14, 1.04, "(b)", transform=b.transAxes, fontsize=9, fontweight="bold")
fig.tight_layout(w_pad=1.4)
ft.save(fig, os.path.join(HERE, "fig_speed"))
