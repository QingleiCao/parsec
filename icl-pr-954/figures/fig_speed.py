#!/usr/bin/env python3
"""Figure 1 of the report of ICLDisco/parsec#954: tiles that are only read are sent to the GPU once, and what that is
worth in GEMM rate depends on whether the application registered its memory with the devices.
Data: ../results/stats.txt (bytes) and ../results/gpu-up-*.csv (rates; the test does not time pass 1, and pass 2,
rep 1 in the file, is left out). Labels with a u: the benchmark as it was before ICLDisco/parsec#950 (no registration)."""
import os, re, statistics as st, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import figtools as ft  # noqa: E402
import gpu_rates as g  # noqa: E402
plt.style.use(os.path.join(HERE, "paper.mplstyle"))
BASE, HEAD = "e4db313f1", "4faba33c0"
sent = {}
for block in open(os.path.join(HERE, "..", "results", "stats.txt")).read().split("=== ")[1:]:
    c, n = re.match(r"(\w+), (\d+) passes", block).groups()
    # the row of the GPU: required in, then transferred from the host
    sent[c, int(n)] = float(re.findall(r"([\d.]+)GB", block.split("Dev  1")[1].split("\n")[0])[1])
r, run, nf = g.load(os.path.join(HERE, "..", "results", "gpu-up-*.csv"))
print(sent, {k: (len(v), round(st.median(v))) for k, v in r.items() if k[0].startswith("gemm")})
fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.5), gridspec_kw=dict(width_ratios=[1, 2.1]))
for i, n in enumerate((1, 6)):
    for c, dx, col in ((BASE, -0.19, ft.GRAY), (HEAD, 0.19, ft.BLUE)):
        a.bar(i + dx, sent[c, n], width=0.34, color=col, zorder=3)
        a.text(i + dx, sent[c, n] + 0.12, f"{sent[c, n]:.1f}", ha="center", va="bottom", fontsize=8, color=ft.INK)
a.set_xticks([0, 1]); a.set_xticklabels(["1 pass", "6 passes"]); a.set_ylabel("Sent to the GPU (GB)"); a.set_ylim(0, 7.6); a.tick_params(axis="x", length=0)
# (b): two groups per tile size, memory registered or not; in each, master and the PR
X = {}; pos = 0.0
for bench, n, t in g.BENCH:
    for u in ("", "u"):
        X[bench, u] = pos; pos += 1.0
    pos += 0.55
for (bench, u), x in X.items():
    for c, dx, col, mk, lab in ((BASE, -0.2, ft.GRAY, "^", "master"), (HEAD, 0.2, ft.BLUE, "o", "this PR")):
        v = sorted(y / 1000 for y in r[bench, c + u]); m = st.median(v); lo, hi = v[len(v) // 4], v[3 * len(v) // 4]
        b.errorbar(x + dx, m, yerr=[[m - lo], [hi - m]], fmt=mk, color=col, ms=5, elinewidth=1.0, capsize=2.2, zorder=3,
                   mfc=col if not u else "white", label=lab if (bench, u) == (g.BENCH[0][0], "") else None)
    d = st.median(g.pairs(run, bench, HEAD + u, BASE + u)); top = max(sorted(y / 1000 for y in r[bench, c + u])[3 * len(r[bench, c + u]) // 4] for c in (BASE, HEAD))
    b.text(x, top + 0.28, f"{d:+.0f}%" if abs(d) >= 0.5 else "same", ha="center", va="bottom", fontsize=8, color=ft.INK)
b.set_xticks(list(X.values())); b.set_xticklabels(["reg.", "not reg."] * 3)
for (bench, n, t) in g.BENCH:
    b.text((X[bench, ""] + X[bench, "u"]) / 2, -0.21, f"tile {t}", transform=b.get_xaxis_transform(), ha="center", va="top", fontsize=8.5, color=ft.INK)
b.set_ylabel("GEMM rate (TFlop/s)"); b.set_ylim(0, 8.6); b.set_xlim(-0.6, pos - 0.95)
b.legend(loc="lower right", frameon=False, ncol=2, handletextpad=0.1, columnspacing=0.9)
a.text(-0.28, 1.04, "(a)", transform=a.transAxes, fontsize=9, fontweight="bold"); b.text(-0.11, 1.04, "(b)", transform=b.transAxes, fontsize=9, fontweight="bold")
fig.tight_layout(w_pad=1.4); fig.subplots_adjust(bottom=0.24)
ft.save(fig, os.path.join(HERE, "fig_speed"))
