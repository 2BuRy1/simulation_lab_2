
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

LAMBDA = 0.5
p1, p2 = 0.7, 0.2
lam1 = LAMBDA * p1  # 0.35
lam2 = LAMBDA * p2  # 0.10
mu   = 1 / 10.0     # 0.10

states = ["S0","S1","S2","S3","S4","S5","S6","S7","S8","S9","S10","S11"]
idx = {s:i for i,s in enumerate(states)}

def add(tr, u, v, rate):
    tr.setdefault(u, []).append((v, rate))

transitions = {}

for u, v in [
    ("S0","S1"), ("S1","S2"), ("S2","S3"),
    ("S4","S6"), ("S6","S7"), ("S7","S8"),
    ("S5","S9"), ("S9","S10"), ("S10","S11"),
]:
    add(transitions, u, v, lam1)

for u, v in [
    ("S0","S4"), ("S1","S6"), ("S2","S7"), ("S3","S8"),
    ("S4","S5"), ("S6","S9"), ("S7","S10"), ("S8","S11"),
]:
    add(transitions, u, v, lam2)

for u, v in [
    ("S1","S0"), ("S2","S1"), ("S3","S2"),
    ("S6","S4"), ("S7","S6"), ("S8","S7"),
    ("S9","S5"), ("S10","S9"), ("S11","S10"),
]:
    add(transitions, u, v, mu)

for u, v in [
    ("S4","S0"), ("S5","S4"),
    ("S6","S1"), ("S7","S2"), ("S8","S3"),
    ("S9","S6"), ("S10","S7"), ("S11","S8"),
]:
    add(transitions, u, v, mu)

n = len(states)
Q = np.zeros((n, n), dtype=float)
for u, outs in transitions.items():
    i = idx[u]
    for v, rate in outs:
        j = idx[v]
        Q[i, j] += rate
for i in range(n):
    Q[i, i] = -Q[i].sum()

dfQ = pd.DataFrame(Q, index=states, columns=states)

A = Q.T.copy()
A[-1, :] = 1.0
b = np.zeros(n)
b[-1] = 1.0
pi = np.linalg.lstsq(A, b, rcond=None)[0]
df_pi = pd.DataFrame({"state": states, "pi": pi})

out_dir = Path("./output")
out_dir.mkdir(exist_ok=True, parents=True)

dfQ.to_csv(out_dir / "system1_Q.csv", float_format="%.5f")
df_pi.to_csv(out_dir / "system1_stationary_pi.csv", index=False, float_format="%.8f")

plt.savefig(out_dir / "system1_Q_heatmap.png", dpi=200)

csv_q = out_dir / "system1_Q_colored.csv"
csv_pi = out_dir / "system1_stationary.csv"
png_q = out_dir / "system1_Q_heatmap.png"
pdf_q = out_dir / "system1_Q_heatmap.pdf"

dfQ.to_csv(csv_q, float_format="%.5f")
df_pi.to_csv(csv_pi, index=False, float_format="%.8f")

fig, ax = plt.subplots(figsize=(12, 5.5))

from matplotlib.colors import TwoSlopeNorm
norm = TwoSlopeNorm(vmin=Q.min(), vcenter=0.0, vmax=Q.max())
cmap = plt.cm.RdYlGn

im = ax.imshow(Q, cmap=cmap, norm=norm)

ax.set_xticks(np.arange(n), labels=states, rotation=45, ha="right")
ax.set_yticks(np.arange(n), labels=states)

ax.set_xticks(np.arange(-.5, n, 1), minor=True)
ax.set_yticks(np.arange(-.5, n, 1), minor=True)
ax.grid(which="minor", color="#dddddd", linewidth=0.8)
ax.tick_params(which="both", bottom=False, left=False)

for i in range(n):
    for j in range(n):
        val = Q[i, j]
        s = f"{val:.2f}" if abs(val) > 1e-10 else "0"
        ax.text(j, i, s, ha="center", va="center", fontsize=9, color="#111111")

cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.ax.set_ylabel("rate (1/s)", rotation=270, labelpad=12)

ax.set_title("Infinitesimal Generator Q — System 1 (P=2, EN=2/1)")
plt.tight_layout()
plt.savefig(png_q, dpi=220, bbox_inches="tight")
plt.savefig(pdf_q, bbox_inches="tight")
plt.show()


(str(csv_q), str(csv_pi), str(png_q), str(pdf_q))