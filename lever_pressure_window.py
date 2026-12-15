"""Pressure lever: utilization of each constraint against separator pressure at a
fixed tie-in rate (the case-B maximum), with 60 t/h Feed 1 on the design vessel.
The operating window is where all utilizations are below one."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from tiein import *
from separator_case import phi_from_h

DERATE_P = np.array([0.0, 1034.0, 2068.0, 4137.0, 7929.0])
DERATE_F = np.array([1.00, 0.90, 0.85, 0.80, 0.75])
def f_P(p_bara):
    return float(np.interp((p_bara - 1.01325) * 100.0, DERATE_P, DERATE_F))

geom = size_vessel(flash(CASE), CASE, BASIS)
M_TIE = 40.7                     # t/h Feed 2, maximum at case B (50 bara)
P = np.arange(30.0, 70.0 + 0.5, 0.5)
names = ["Gravity section", "Mesh pad", "Retention time"]

def U_at(p):
    c = mix(dict(AGED_B, p=float(p), f_P=f_P(p)), FEED_2, M_TIE)
    U, _ = utilization(geom, flash(c), c, BASIS)
    return U

U = np.array([[U_at(p)[n] for n in names] for p in P])

# window edges: mesh pad = 1 (low p), retention time = 1 (high p)
i_m, i_r = names.index("Mesh pad"), names.index("Retention time")
p_lo = brentq(lambda p: U_at(p)["Mesh pad"] - 1.0, 30.0, 50.0, xtol=0.01)
p_hi = brentq(lambda p: U_at(p)["Retention time"] - 1.0, 40.0, 70.0, xtol=0.01)
print(f"tie-in {M_TIE} t/h: window {p_lo:.1f} - {p_hi:.1f} bara")
for p in (30, 40, 43, 50, 60, 70):
    print(p, {n: round(v, 2) for n, v in U_at(p).items()})

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif", "font.size": 11})
fig, ax = plt.subplots(figsize=(6.3, 3.8))
styles = [("#1f4e79", "-", "o"), ("#e08a3c", "--", "s"), ("#6a9f3a", "-.", "^")]
for i, (n, (col, ls, mk)) in enumerate(zip(names, styles)):
    ax.plot(P, U[:, i], color=col, ls=ls, lw=2, marker=mk, markevery=10, ms=6, label=n, zorder=3)
ax.axhline(1.0, color="black", ls=":", lw=1.2, zorder=2)
ax.axvline(50.0, color="0.35", lw=1.0, zorder=1)
ax.text(50.4, 1.22, "Case B", fontsize=9.5, va="bottom")

ax.set_xlim(P[0], P[-1])
ax.set_ylim(0, 1.4)
ax.set_xlabel(r"Separator pressure, $p$ [bara]")
ax.set_ylabel(r"Utilization, $U$ [-]")
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, fontsize=10)
ax.grid(color="0.88", lw=0.8, zorder=0)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig("lever_pressure_window.pdf"); fig.savefig("lever_pressure_window.png", dpi=200)