"""
Operating levers for the tie-in to the aged plant.

All levers are evaluated on the design vessel, with 60 t/h of Feed 1 at the
Aged B operating point and an increasing rate of Feed 2 (the tie-in).

  0. Reference      no levers, 50 bara, design level settings
  1. Pressure       separator pressure chosen to maximise the tie-in rate
  2. Levels         LAHH kept fixed, the two surge intervals above NLL reduced
                    from 60 s to the NORSOK minimum of 30 s, NLL raised
  3. Levels + p     new level settings, pressure chosen to maximise the tie-in

Level settings: the liquid volume below LAHH is fixed and must hold the
retention time plus the two surge intervals above NLL, all at the same liquid
flow, so that
    Q_L,max = V_LAHH / (t_r,min + 2 t_s)
    phi_NLL = phi_LAHH - 2 Q_L,max t_s / V_cyl
    phi_LAH = phi_LAHH -   Q_L,max t_s / V_cyl
"""
import copy
import csv
import numpy as np
from scipy.optimize import brentq, minimize_scalar

from separator_case import (CASE, BASIS, flash, size_vessel, utilization,
                            phi_from_h, h_from_phi)
from tiein import FEED_2, AGED_B, mix

# =====================================================================
# Inputs
# =====================================================================
T_S_NEW = 30.0            # s, surge interval above NLL with the level lever
P_RANGE = (35.0, 65.0)    # bara, search range for the pressure lever
M_MAX_SEARCH = 120.0      # t/h, upper limit for the tie-in search
M_STEP = 2.0              # t/h, grid step before the root is refined

# Mesh pad de-rating, GPSA (tab:mesh_derating), pressure in kPa(g)
DERATE_P = np.array([0.0, 1034.0, 2068.0, 4137.0, 7929.0])
DERATE_F = np.array([1.00, 0.90, 0.85, 0.80, 0.75])


def f_P(p_bara):
    """Mesh pad de-rating factor, linear interpolation in GPSA table."""
    return float(np.interp((p_bara - 1.01325) * 100.0, DERATE_P, DERATE_F))


# =====================================================================
# Tie-in limit on a given vessel and operating point
# =====================================================================
def evaluate(geom, base, m_2):
    """Utilization with m_2 t/h of Feed 2 added to base."""
    c = mix(base, FEED_2, m_2) if m_2 > 0 else base
    props = flash(c)
    U, detail = utilization(geom, props, c, BASIS)
    return U, detail, props


def max_tiein(geom, base):
    """Tie-in rate at which the separator utilization reaches 1."""
    def U_sep(m_2):
        return max(evaluate(geom, base, m_2)[0].values())

    grid = np.arange(0.0, M_MAX_SEARCH + 1e-9, M_STEP)
    for a, b in zip(grid[:-1], grid[1:]):
        if U_sep(b) >= 1.0:
            return brentq(lambda m: U_sep(m) - 1.0, a, b, xtol=0.01)
    return np.nan


def at_pressure(p):
    """Aged B operating point at another separator pressure."""
    return dict(AGED_B, p=float(p), f_P=f_P(p))


def best_pressure(geom):
    """Separator pressure that gives the largest tie-in rate."""
    res = minimize_scalar(lambda p: -max_tiein(geom, at_pressure(p)),
                          bounds=P_RANGE, method="bounded",
                          options={"xatol": 0.1})
    return res.x, -res.fun


# =====================================================================
# Level lever
# =====================================================================
def relevel(geom, t_r, t_s):
    """New NLL and LAH with LAHH fixed and surge interval t_s above NLL."""
    D, V_cyl = geom["D"], geom["V_cyl"]
    phi_LAHH = phi_from_h(geom["levels"]["LAHH"], D)
    V_LAHH = phi_LAHH * V_cyl
    Q_L_max = V_LAHH / (t_r + 2.0 * t_s)          # m3/s

    g = copy.deepcopy(geom)
    g["levels"]["LAH"] = h_from_phi(phi_LAHH - Q_L_max * t_s / V_cyl, D)
    g["levels"]["NLL"] = h_from_phi(phi_LAHH - 2.0 * Q_L_max * t_s / V_cyl, D)
    g["set_by"]["NLL"] = "Retention time (level lever)"
    g["set_by"]["LAH"] = f"Surge time {t_s:.0f} s (level lever)"
    return g, Q_L_max


# =====================================================================
# Output
# =====================================================================
def row(lever, geom, base, m_max):
    """Result of one lever, with the state at the maximum tie-in rate."""
    U, detail, props = evaluate(geom, base, m_max)
    U_sep = max(U.values())
    active = [k for k, v in U.items() if np.isclose(v, U_sep, atol=0.01)]
    return {
        "Lever": lever,
        "p (bara)": round(base["p"], 1),
        "f_P (-)": round(base["f_P"], 3),
        "NLL (mm)": round(geom["levels"]["NLL"] * 1000, 0),
        "LAH (mm)": round(geom["levels"]["LAH"] * 1000, 0),
        "LAHH (mm)": round(geom["levels"]["LAHH"] * 1000, 0),
        "m_F2,max (t/h)": round(m_max, 2),
        "Q_G (m3/h)": round(props["Q_G"] * 3600, 1),
        "Q_L (m3/h)": round(props["Q_L"] * 3600, 2),
        "t_r (s)": round(detail["t_r"], 1),
        "U gravity section (-)": round(U["Gravity section"], 3),
        "U mesh pad (-)": round(U["Mesh pad"], 3),
        "U retention time (-)": round(U["Retention time"], 3),
        "Limited by": " and ".join(active),
    }


def write_csv(rows, filename):
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def show(r):
    print(f"  {r['Lever']:28s} p = {r['p (bara)']:5.1f} bara   "
          f"m_F2,max = {r['m_F2,max (t/h)']:5.1f} t/h   "
          f"U = {r['U gravity section (-)']:.2f} / {r['U mesh pad (-)']:.2f} / "
          f"{r['U retention time (-)']:.2f}   ({r['Limited by']})")


# =====================================================================
# Run
# =====================================================================
if __name__ == "__main__":
    geom0 = size_vessel(flash(CASE), CASE, BASIS)   # design vessel
    rows = []

    # 0. Reference
    m0 = max_tiein(geom0, AGED_B)
    rows.append(row("None (reference)", geom0, AGED_B, m0))

    # 1. Separator pressure
    p1, m1 = best_pressure(geom0)
    rows.append(row("Separator pressure", geom0, at_pressure(p1), m1))

    # 2. Level settings
    g2, Q_L_max = relevel(geom0, BASIS["t_r"], T_S_NEW)
    _, Q_L_old = relevel(geom0, BASIS["t_r"], BASIS["t_s"])
    m2 = max_tiein(g2, AGED_B)
    rows.append(row("Level settings", g2, AGED_B, m2))

    # 3. Level settings and pressure
    p3, m3 = best_pressure(g2)
    rows.append(row("Level settings and pressure", g2, at_pressure(p3), m3))

    print("\nLevel lever (LAHH fixed)")
    print(f"  Q_L,max: {Q_L_old*3600:.1f} m3/h (60 s) -> {Q_L_max*3600:.1f} m3/h (30 s)")
    print(f"  NLL: {geom0['levels']['NLL']*1000:.0f} -> {g2['levels']['NLL']*1000:.0f} mm   "
          f"LAH: {geom0['levels']['LAH']*1000:.0f} -> {g2['levels']['LAH']*1000:.0f} mm   "
          f"LAHH: {geom0['levels']['LAHH']*1000:.0f} mm")
    print(f"  Interval heights above NLL: "
          f"{(g2['levels']['LAH']-g2['levels']['NLL'])*1000:.0f} mm and "
          f"{(g2['levels']['LAHH']-g2['levels']['LAH'])*1000:.0f} mm "
          f"(min {BASIS['dh_min']*1000:.0f} mm)")

    print("\nMaximum tie-in rate of Feed 2 (U = gravity / mesh pad / retention time)")
    for r in rows:
        show(r)
    print(f"\n  Gain with levels and pressure: {m3 - m0:.1f} t/h "
          f"({(m3 / m0 - 1) * 100:.0f} %)")

    write_csv(rows, "results_levers.csv")
    print("\nSaved results_levers.csv")