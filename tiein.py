"""
Tie-in to the aged plant.

The existing feed (Feed 1) is held at the operating point of Aged B, and an
increasing rate of the tie-in stream (Feed 2) is mixed in upstream of the
separator. Both streams are at separator conditions, so the mixture is found
by a molar balance and flashed at the separator pressure and temperature.
For each tie-in rate, the utilization is evaluated on the vessel sized for
the design case.

For comparison, the same is done with extra Feed 1 instead of Feed 2, to
show the effect of the heavier tie-in composition.
"""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")   # save figures to file only, no GUI window
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from neqsim import jneqsim

from separator_case import (FEED_1, CASE, BASIS, flash, size_vessel,
                            utilization)

# =====================================================================
# Inputs
# =====================================================================
FEED_2 = {  # mol %, Feed 2 in tab:feed_composition
    "nitrogen": 0.5, "CO2": 3.0, "methane": 60.0, "ethane": 8.0,
    "propane": 6.0, "i-butane": 1.5, "n-butane": 2.5, "i-pentane": 1.0,
    "n-pentane": 1.2, "n-hexane": 2.0, "n-heptane": 3.5, "n-octane": 3.5,
    "n-nonane": 2.8, "nC10": 4.5,
}

AGED_B = dict(CASE, name="Aged B", m_F=60.0, p=50.0, f_P=0.79)

M_TIE = np.arange(0.0, 80.0 + 0.5, 0.5)   # t/h, tie-in rates in the sweep


# =====================================================================
# Mixing
# =====================================================================
def molar_mass(composition):
    """Molar mass of a feed (kg/mol)."""
    fluid = jneqsim.thermo.system.SystemSrkEos(288.15, 1.01325)
    for comp, z in composition.items():
        fluid.addComponent(comp, z)
    fluid.init(0)
    return fluid.getMolarMass()


def mix(case, comp_2, m_2):
    """Case for the mixed feed: existing feed in case + m_2 t/h of comp_2."""
    z1 = {k: v / sum(case["composition"].values()) for k, v in case["composition"].items()}
    z2 = {k: v / sum(comp_2.values()) for k, v in comp_2.items()}
    n1 = case["m_F"] / molar_mass(z1)    # kmol/h-proportional, same units both
    n2 = m_2 / molar_mass(z2)
    keys = sorted(set(z1) | set(z2))
    z_mix = {k: (n1 * z1.get(k, 0.0) + n2 * z2.get(k, 0.0)) / (n1 + n2) * 100.0
             for k in keys}
    return dict(case, composition=z_mix, m_F=case["m_F"] + m_2)


# =====================================================================
# Sweep
# =====================================================================
def sweep(geom, base_case, comp_2, rates):
    """Utilization and phase properties for each added rate of comp_2."""
    rows = []
    for m_2 in rates:
        c = mix(base_case, comp_2, m_2) if m_2 > 0 else base_case
        props = flash(c)
        U, detail = utilization(geom, props, c, BASIS)
        rows.append({"m_2": m_2, "U": U, "props": props, "detail": detail})
    return rows


def max_rate(geom, base_case, comp_2, rows):
    """Added rate at which the separator utilization reaches 1, and which constraint."""
    U_sep = np.array([max(r["U"].values()) for r in rows])
    i = np.argmax(U_sep >= 1.0)
    if U_sep[i] < 1.0:
        return None, None
    lo, hi = rows[i - 1]["m_2"], rows[i]["m_2"]

    def f(m_2):
        c = mix(base_case, comp_2, m_2)
        U, _ = utilization(geom, flash(c), c, BASIS)
        return max(U.values()) - 1.0

    m_max = brentq(f, lo, hi, xtol=0.01)
    c = mix(base_case, comp_2, m_max)
    U, _ = utilization(geom, flash(c), c, BASIS)
    return m_max, max(U, key=U.get)


# =====================================================================
# CSV output
# =====================================================================
def write_csv(rows, filename):
    """Write a list of dicts to a CSV file, one row per dict."""
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def state_row(added, m_2, case, props, U, detail):
    """Phase properties and utilization at one added rate."""
    U_sep = max(U.values())
    return {
        "Added stream": added,
        "m_added (t/h)": round(m_2, 2),
        "m_F total (t/h)": round(case["m_F"], 2),
        "beta (-)": round(props["beta"], 4),
        "beta_m (-)": round(props["beta_m"], 4),
        "rho_G (kg/m3)": round(props["rho_G"], 2),
        "rho_L (kg/m3)": round(props["rho_L"], 2),
        "Q_G (m3/h)": round(props["Q_G"] * 3600, 1),
        "Q_L (m3/h)": round(props["Q_L"] * 3600, 2),
        "t_r (s)": round(detail["t_r"], 1),
        "U gravity section (-)": round(U["Gravity section"], 3),
        "U mesh pad (-)": round(U["Mesh pad"], 3),
        "U retention time (-)": round(U["Retention time"], 3),
        "U separator (-)": round(U_sep, 3),
        "Active constraint": max(U, key=U.get),
    }


def sweep_rows(added, base_case, comp_2, rows):
    """One CSV row per point in a sweep."""
    out = []
    for r in rows:
        c = mix(base_case, comp_2, r["m_2"]) if r["m_2"] > 0 else base_case
        out.append(state_row(added, r["m_2"], c, r["props"], r["U"], r["detail"]))
    return out


# =====================================================================
# Plot
# =====================================================================
def plot_sweep(rows, m_max, filename):
    """Utilization of each constraint against tie-in rate. Colour, line style
    and marker all separate the constraints, so it reads in black and white."""
    styles = {
        "Gravity section": ("#1f4e79", "-", "o"),
        "Mesh pad":        ("#e08a3c", "--", "s"),
        "Retention time":  ("#6a9f3a", "-.", "^"),
    }
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif",
                         "font.size": 11})
    fig, ax = plt.subplots(figsize=(6.3, 3.6))
    m = np.array([r["m_2"] for r in rows])
    for name, (col, ls, mk) in styles.items():
        U = np.array([r["U"][name] for r in rows])
        ax.plot(m, U, color=col, ls=ls, lw=2, marker=mk, markevery=20,
                ms=6, label=name, zorder=3)
    ax.axhline(1.0, color="black", ls=":", lw=1.2, zorder=2)
    if m_max is not None:
        ax.axvline(m_max, color="0.4", lw=1.0, zorder=2)
        ax.text(m_max + 1.0, 0.25, rf"$\dot m_{{F2,\max}} = {m_max:.0f}$ t/h",
                fontsize=10, va="bottom")
    ax.set_xlim(m[0], m[-1])
    ax.set_ylim(0, 1.3)
    ax.set_xlabel(r"Tie-in rate, $\dot m_{F2}$ [t/h]")
    ax.set_ylabel(r"Utilization, $U$ [-]")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3,
              fontsize=10)
    ax.grid(color="0.88", lw=0.8, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(filename + ".pdf")
    fig.savefig(filename + ".png", dpi=200)
    plt.close(fig)


# =====================================================================
# Run
# =====================================================================
if __name__ == "__main__":
    geom = size_vessel(flash(CASE), CASE, BASIS)   # design vessel

    rows_2 = sweep(geom, AGED_B, FEED_2, M_TIE)
    m_max_2, active_2 = max_rate(geom, AGED_B, FEED_2, rows_2)

    rows_1 = sweep(geom, AGED_B, FEED_1, M_TIE)
    m_max_1, active_1 = max_rate(geom, AGED_B, FEED_1, rows_1)

    print(f"Aged B: {AGED_B['m_F']:.0f} t/h Feed 1, {AGED_B['p']:.0f} bara, {AGED_B['T']:.0f} degC")
    U0 = rows_2[0]["U"]
    print("  U without tie-in: " + ", ".join(f"{k} {v:.2f}" for k, v in U0.items()))
    print(f"\nMax tie-in, Feed 2: {m_max_2:.1f} t/h  (limited by {active_2})")
    print(f"Max extra Feed 1:   {m_max_1:.1f} t/h  (limited by {active_1})")

    # phase properties and utilization at selected points
    def at(rows, m):
        return min(rows, key=lambda r: abs(r["m_2"] - m))

    print("\nFeed 2 sweep, selected points")
    print(f"  {'m_F2':>5s} {'beta_m':>7s} {'rho_G':>6s} {'rho_L':>6s} {'Q_G':>7s} {'Q_L':>6s}"
          f" {'U_grav':>7s} {'U_mesh':>7s} {'U_ret':>6s}")
    for m in (0, 10, 20, 30, 40, 50, 60):
        r = at(rows_2, m)
        p, U = r["props"], r["U"]
        print(f"  {r['m_2']:5.0f} {p['beta_m']:7.3f} {p['rho_G']:6.1f} {p['rho_L']:6.1f}"
              f" {p['Q_G']*3600:7.0f} {p['Q_L']*3600:6.1f}"
              f" {U['Gravity section']:7.2f} {U['Mesh pad']:7.2f} {U['Retention time']:6.2f}")

    # state at the maximum tie-in rate
    c = mix(AGED_B, FEED_2, m_max_2)
    p = flash(c)
    U, d = utilization(geom, p, c, BASIS)
    print(f"\nAt max tie-in ({m_max_2:.1f} t/h Feed 2, total {c['m_F']:.1f} t/h)")
    print(f"  beta = {p['beta']:.3f}  beta_m = {p['beta_m']:.3f}  rho_G = {p['rho_G']:.1f}  rho_L = {p['rho_L']:.1f}")
    print(f"  Q_G = {p['Q_G']*3600:.0f} m3/h  Q_L = {p['Q_L']*3600:.1f} m3/h")
    print("  U: " + ", ".join(f"{k} {v:.2f}" for k, v in U.items()))
    print(f"  t_r = {d['t_r']:.0f} s")

    plot_sweep(rows_2, m_max_2, "utilization_tiein")

    # Same data as printed above, saved to CSV
    write_csv(sweep_rows("Feed 2", AGED_B, FEED_2, rows_2)
              + sweep_rows("Feed 1", AGED_B, FEED_1, rows_1),
              "results_tiein_sweep.csv")
    c1 = mix(AGED_B, FEED_1, m_max_1)
    p1 = flash(c1)
    U1, d1 = utilization(geom, p1, c1, BASIS)
    write_csv([state_row("Feed 2", m_max_2, c, p, U, d),
               state_row("Feed 1", m_max_1, c1, p1, U1, d1)],
              "results_tiein_max.csv")
    print("\nSaved results_tiein_sweep.csv and results_tiein_max.csv")