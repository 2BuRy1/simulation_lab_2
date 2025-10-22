
import numpy as np
import pandas as pd
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

LAMBDA = 0.5
p1, p2 = 0.7, 0.2
lam1 = LAMBDA * p1  # к П1
lam2 = LAMBDA * p2  # к П2

alpha = 0.6
mu1   = 0.15
mu2   = 0.05
print("E[S] =", alpha/mu1 + (1-alpha)/mu2)

pairs1 = [(0,0)] + [(f,q) for f in (1,2) for q in (0,1,2,3)]
pairs2 = [(0,0)] + [(1,0),(2,0),(1,1),(2,1)]

states = []
for (f1,q1),(f2,q2) in product(pairs1, pairs2):
    if q1>0 and f1==0:
        continue
    if q2>0 and f2==0:
        continue
    states.append((f1,q1,f2,q2))

def order_key(s):
    f1,q1,f2,q2 = s
    grp2 = { (0,0):0, (1,0):1, (2,0):2, (1,1):3, (2,1):4 }[(f2,q2)]
    return (grp2, q1, 0 if f1==1 else (1 if f1==2 else -1))

states = sorted(states, key=order_key)
assert len(states) == 45

names = [f"S{i}" for i in range(len(states))]
index = {s:i for i,s in enumerate(states)}

def add(Q, i_from, i_to, rate):
    Q[i_from, i_to] += rate

def arrival_P1(s):
    f1,q1,f2,q2 = s
    if q1 == 3:
        return []
    if f1 == 0:
        t1 = (1,0,f2,q2)
        t2 = (2,0,f2,q2)
        return [(t1, alpha*lam1), (t2, (1-alpha)*lam1)]
    else:
        t = (f1, q1+1, f2, q2)
        return [(t, lam1)]

def arrival_P2(s):
    f1,q1,f2,q2 = s
    if q2 == 1:    # отказ
        return []
    if f2 == 0:
        t1 = (f1,q1,1,0)
        t2 = (f1,q1,2,0)
        return [(t1, alpha*lam2), (t2, (1-alpha)*lam2)]
    else:
        t = (f1,q1,f2,1)
        return [(t, lam2)]

def service_P1(s):
    f1,q1,f2,q2 = s
    if f1 == 0: return []
    rate = mu1 if f1==1 else mu2
    if q1 == 0:
        t = (0,0,f2,q2)
        return [(t, rate)]
    else:
        t1 = (1, q1-1, f2, q2)
        t2 = (2, q1-1, f2, q2)
        return [(t1, rate*alpha), (t2, rate*(1-alpha))]

def service_P2(s):
    f1,q1,f2,q2 = s
    if f2 == 0: return []
    rate = mu1 if f2==1 else mu2
    if q2 == 0:
        t = (f1,q1,0,0)
        return [(t, rate)]
    else:
        t1 = (f1,q1,1,0)
        t2 = (f1,q1,2,0)
        return [(t1, rate*alpha), (t2, rate*(1-alpha))]

n = len(states)
Q = np.zeros((n,n), dtype=float)
for s in states:
    i = index[s]
    for t, r in arrival_P1(s) + arrival_P2(s) + service_P1(s) + service_P2(s):
        j = index[t]
        add(Q, i, j, r)

for i in range(n):
    Q[i,i] = -Q[i].sum()

dfQ = pd.DataFrame(Q, index=names, columns=names)

A = Q.T.copy()
b = np.zeros(n)
A[-1,:] = 1.0
b[-1] = 1.0
pi = np.linalg.lstsq(A, b, rcond=None)[0]

dfPi = pd.DataFrame({
    "state": names,
    "f1": [s[0] for s in states], "q1":[s[1] for s in states],
    "f2": [s[2] for s in states], "q2":[s[3] for s in states],
    "pi": pi
})

out = Path("./output"); out.mkdir(parents=True, exist_ok=True)
dfQ.to_csv(out/"system2_H2_Q.csv", float_format="%.6f")
dfPi.to_csv(out/"system2_H2_stationary.csv", index=False, float_format="%.10f")

FIG_W, FIG_H = 20, 12
TICK_STEP = 2
ANNOT_THR = 0.08

fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))

norm = TwoSlopeNorm(vmin=Q.min(), vcenter=0.0, vmax=Q.max())
im = ax.imshow(Q, cmap="RdYlGn", norm=norm, aspect="auto")

xticks = np.arange(0, n, TICK_STEP)
yticks = np.arange(0, n, TICK_STEP)
ax.set_xticks(xticks, labels=[names[i] for i in xticks], rotation=45, ha="right", fontsize=8)
ax.set_yticks(yticks, labels=[names[i] for i in yticks], fontsize=8)

ax.set_xticks(np.arange(-.5, n, 1), minor=True)
ax.set_yticks(np.arange(-.5, n, 1), minor=True)
ax.grid(which="minor", color="#dddddd", linewidth=0.6)
ax.tick_params(which="both", bottom=False, left=False)


for cut in [8.5, 17.5, 26.5, 35.5]:
    ax.axhline(cut, color="#555", lw=1.2)
    ax.axvline(cut, color="#555", lw=1.2)

for i in range(n):
    for j in range(n):
        val = Q[i, j]
        if abs(val) >= ANNOT_THR:
            txt = f"{val:.2f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.2, color="#111")

cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
cbar.ax.set_ylabel("rate (1/s)", rotation=270, labelpad=12)

ax.set_title("Infinitesimal Generator Q — System 2 (H2 with phases)\n(sparse annotations, grouped)", pad=12)
plt.tight_layout()
out_png = out / "system2_H2_Q_heatmap.png"
out_pdf = out / "system2_H2_Q_heatmap.pdf"
plt.savefig(out_png, dpi=240, bbox_inches="tight")
plt.savefig(out_pdf, bbox_inches="tight")
plt.show()

print("Saved heatmap to", out_png, "and", out_pdf)