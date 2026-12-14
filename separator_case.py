"""
Sizing and utilization of a horizontal two-phase separator.

Base case: the design case from the method chapter. The script
  1. flashes the feed at separator conditions (NeqSim, SRK, classic mixing rule)
  2. sizes the vessel at the design flow (actual flow + margin)
  3. evaluates the utilization of the gravity section, the mesh pad and the
     retention time at the actual flow
  4. plots the utilization

Everything that describes one case is in CASE, everything that describes the
design basis is in BASIS. To run another case on the same vessel, call
flash() for the new case and utilization() with the geometry from size_vessel().
"""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")   # save figures to file only, no GUI window
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from neqsim import jneqsim

# =====================================================================
# Inputs
# =====================================================================
FEED_1 = {  # mol %, Feed 1 in tab:feed_composition
    "nitrogen": 1.0, "CO2": 2.5, "methane": 72.0, "ethane": 7.0,
    "propane": 4.5, "i-butane": 1.0, "n-butane": 1.6, "i-pentane": 0.6,
    "n-pentane": 0.7, "n-hexane": 1.0, "n-heptane": 2.0, "n-octane": 2.0,
    "n-nonane": 1.5, "nC10": 2.6,
}

CASE = {
    "name": "Design",
    "composition": FEED_1,
    "m_F": 100.0,     # t/h, actual feed rate
    "p": 70.0,        # bara
    "T": 50.0,        # degC
    "f_P": 0.76,      # mesh pad pressure de-rating at this pressure (assumed)
}

BASIS = {
    "margin": 0.10,          # design margin on flow
    "L_over_D": 3.0,
    "h_LALL": 0.300,         # m, LALL above vessel bottom
    "t_r": 180.0,            # s, retention time, bottom to NLL
    "t_s": 60.0,             # s, time between neighbouring levels (sizing)
    "dh_min": 0.100,         # m, minimum distance between neighbouring levels
    "phi_LAHH_max": 0.70,    # maximum volume fraction at LAHH
    "K_grav": 0.15,          # m/s, gravity section
    "K_mesh_0": 0.11,        # m/s, mesh pad before de-rating
    "J_in_max": 8000.0,      # kg/(m s^2), inlet momentum
    "J_out_max": 5400.0,     # kg/(m s^2), gas outlet momentum
    "D_start": 1.00,         # m, first diameter tried
    "D_step": 0.05,          # m
}


# =====================================================================
# Thermodynamics
# =====================================================================
def flash(case):
    """Isothermal flash at separator conditions. Returns phase flows and properties."""
    fluid = jneqsim.thermo.system.SystemSrkEos(273.15 + case["T"], case["p"])
    for comp, z in case["composition"].items():
        fluid.addComponent(comp, z)
    fluid.setMixingRule("classic")
    fluid.setTotalFlowRate(case["m_F"] * 1000.0, "kg/hr")

    ops = jneqsim.thermodynamicoperations.ThermodynamicOperations(fluid)
    ops.TPflash()
    fluid.initProperties()

    gas, liq = fluid.getPhase("gas"), fluid.getPhase("oil")
    m_G = gas.getFlowRate("kg/sec")
    m_L = liq.getFlowRate("kg/sec")
    rho_G = gas.getDensity("kg/m3")
    rho_L = liq.getDensity("kg/m3")
    Q_G, Q_L = m_G / rho_G, m_L / rho_L
    return {
        "beta": fluid.getBeta(),            # molar vapour fraction
        "beta_m": m_G / (m_G + m_L),        # mass-based vapour fraction
        "m_G": m_G, "m_L": m_L,             # kg/s
        "rho_G": rho_G, "rho_L": rho_L,     # kg/m3
        "Q_G": Q_G, "Q_L": Q_L,             # m3/s, actual
        "rho_m": (m_G + m_L) / (Q_G + Q_L), # kg/m3, inlet mixture
    }


def scale(props, factor):
    """Same phase split and densities, all flows multiplied by factor."""
    out = dict(props)
    for k in ("m_G", "m_L", "Q_G", "Q_L"):
        out[k] = props[k] * factor
    return out


# =====================================================================
# Vessel geometry
# =====================================================================
def phi_from_h(h, D):
    """Volume fraction (segment area / full area) below liquid height h."""
    h = min(max(h, 0.0), D)   # a level above the top means a full vessel
    theta = 2.0 * np.arccos(1.0 - 2.0 * h / D)
    return (theta - np.sin(theta)) / (2.0 * np.pi)


def h_from_phi(phi, D):
    """Liquid height for a given volume fraction (numerical inverse)."""
    return brentq(lambda h: phi_from_h(h, D) - phi, 0.0, D)


def place_levels(D, Q_L, basis):
    """Place LALL..LAHH from the bottom up. Returns heights (m) and what set each level."""
    L_eff = (basis["L_over_D"] - 1.0) * D
    V_cyl = np.pi * D**2 / 4.0 * L_eff
    V_surge = Q_L * basis["t_s"]

    def next_level(h_below, V_required, reason):
        # higher of: the volume requirement and the minimum distance
        phi_req = V_required / V_cyl
        h_vol = h_from_phi(phi_req, D) if phi_req < 1.0 else D
        h_min = h_below + basis["dh_min"]
        return (h_vol, reason) if h_vol >= h_min else (h_min, "Minimum distance")

    def V(h):
        return phi_from_h(h, D) * V_cyl

    levels, set_by = {}, {}
    levels["LALL"], set_by["LALL"] = basis["h_LALL"], "Assumed"
    levels["LAL"], set_by["LAL"] = next_level(
        levels["LALL"], V(levels["LALL"]) + V_surge, "Surge time above LALL")

    # NLL: higher of surge time above LAL and retention time below NLL
    V_NLL_surge = V(levels["LAL"]) + V_surge
    V_NLL_ret = Q_L * basis["t_r"]
    if V_NLL_ret > V_NLL_surge:
        levels["NLL"], set_by["NLL"] = next_level(levels["LAL"], V_NLL_ret, "Retention time")
    else:
        levels["NLL"], set_by["NLL"] = next_level(levels["LAL"], V_NLL_surge, "Surge time above LAL")

    levels["LAH"], set_by["LAH"] = next_level(
        levels["NLL"], V(levels["NLL"]) + V_surge, "Surge time above NLL")
    levels["LAHH"], set_by["LAHH"] = next_level(
        levels["LAH"], V(levels["LAH"]) + V_surge, "Surge time above LAH")
    return levels, set_by, L_eff, V_cyl


def density_term(props):
    return np.sqrt((props["rho_L"] - props["rho_G"]) / props["rho_G"])


# =====================================================================
# Sizing
# =====================================================================
def size_vessel(props_actual, case, basis):
    """Smallest diameter that passes the liquid and gas checks at the design flow."""
    des = scale(props_actual, 1.0 + basis["margin"])
    u_grav_max = basis["K_grav"] * density_term(des)

    D = basis["D_start"]
    while D < 10.0:
        levels, set_by, L_eff, V_cyl = place_levels(D, des["Q_L"], basis)
        phi_LAHH = phi_from_h(levels["LAHH"], D)
        if phi_LAHH <= basis["phi_LAHH_max"]:      # liquid check first
            A_G = (1.0 - phi_LAHH) * np.pi * D**2 / 4.0
            u_G = des["Q_G"] / A_G
            if u_G <= u_grav_max:                    # then gas check
                break
        D = round(D + basis["D_step"], 4)

    # mesh pad: face area at the design flow
    K_mesh = basis["K_mesh_0"] * case["f_P"]
    A_mesh = des["Q_G"] / (K_mesh * density_term(des))

    # nozzles: minimum diameter from the momentum limit at the design flow
    # J = rho * u^2  ->  A = Q * sqrt(rho / J_max)
    A_in = (des["Q_G"] + des["Q_L"]) * np.sqrt(des["rho_m"] / basis["J_in_max"])
    A_out = des["Q_G"] * np.sqrt(des["rho_G"] / basis["J_out_max"])

    return {
        "D": D, "L": basis["L_over_D"] * D, "L_eff": L_eff, "V_cyl": V_cyl,
        "levels": levels, "set_by": set_by,
        "A_G": A_G, "u_G_des": u_G, "u_grav_max_des": u_grav_max,
        "K_mesh": K_mesh, "A_mesh": A_mesh,
        "d_in": np.sqrt(4.0 * A_in / np.pi), "d_out": np.sqrt(4.0 * A_out / np.pi),
    }


# =====================================================================
# Utilization (fixed geometry, actual flow)
# =====================================================================
def utilization(geom, props, case, basis):
    """Utilization of gravity section, mesh pad and retention time."""
    D = geom["D"]
    S = density_term(props)

    # gravity section, gas area above LAHH
    u_G = props["Q_G"] / geom["A_G"]
    K_grav_act = u_G / S

    # mesh pad, de-rated at this case's pressure
    K_mesh_lim = basis["K_mesh_0"] * case["f_P"]
    K_mesh_act = props["Q_G"] / geom["A_mesh"] / S

    # retention time, liquid below NLL over the effective length
    V_NLL = phi_from_h(geom["levels"]["NLL"], D) * geom["V_cyl"]
    t_r = V_NLL / props["Q_L"]

    U = {
        "Gravity section": K_grav_act / basis["K_grav"],
        "Mesh pad": K_mesh_act / K_mesh_lim,
        "Retention time": basis["t_r"] / t_r,
    }
    detail = {"K_grav_act": K_grav_act, "K_mesh_act": K_mesh_act,
              "K_mesh_lim": K_mesh_lim, "t_r": t_r, "u_G": u_G}
    return U, detail


# =====================================================================
# Output
# =====================================================================
def report(case, props, geom, U, detail, basis):
    print(f"\n=== {case['name']}: {case['m_F']:.0f} t/h, {case['p']:.0f} bara, {case['T']:.0f} degC ===")
    print("\nPhase properties (actual flow)")
    print(f"  beta = {props['beta']:.3f}   beta_m = {props['beta_m']:.3f}")
    print(f"  Gas:    m = {props['m_G']*3.6:6.1f} t/h   Q = {props['Q_G']*3600:7.1f} m3/h   rho = {props['rho_G']:6.1f} kg/m3")
    print(f"  Liquid: m = {props['m_L']*3.6:6.1f} t/h   Q = {props['Q_L']*3600:7.1f} m3/h   rho = {props['rho_L']:6.1f} kg/m3")
    print(f"  Inlet mixture density = {props['rho_m']:.1f} kg/m3")

    print("\nGeometry")
    print(f"  D = {geom['D']:.2f} m   L = {geom['L']:.2f} m   L_eff = {geom['L_eff']:.2f} m   V_cyl = {geom['V_cyl']:.2f} m3")
    print(f"  A_G at LAHH = {geom['A_G']:.3f} m2   u_G (design) = {geom['u_G_des']:.3f} m/s"
          f"   allowable = {geom['u_grav_max_des']:.3f} m/s")
    print(f"  K_mesh = {geom['K_mesh']:.4f} m/s   A_mesh = {geom['A_mesh']:.3f} m2")
    print(f"  d_in = {geom['d_in']*1000:.0f} mm   d_out = {geom['d_out']*1000:.0f} mm")

    print("\nLevels")
    print(f"  {'Level':5s} {'h (mm)':>7s} {'h/D':>6s} {'phi':>6s}  Set by")
    for name in ("LAHH", "LAH", "NLL", "LAL", "LALL"):
        h = geom["levels"][name]
        print(f"  {name:5s} {h*1000:7.0f} {h/geom['D']:6.3f} {phi_from_h(h, geom['D']):6.3f}  {geom['set_by'][name]}")

    print("\nUtilization (actual flow)")
    print(f"  Gravity section: K = {detail['K_grav_act']:.3f} / {basis['K_grav']:.3f} m/s     U = {U['Gravity section']:.2f}")
    print(f"  Mesh pad:        K = {detail['K_mesh_act']:.3f} / {detail['K_mesh_lim']:.3f} m/s     U = {U['Mesh pad']:.2f}")
    print(f"  Retention time:  t_r = {detail['t_r']:.0f} s (min {basis['t_r']:.0f} s)      U = {U['Retention time']:.2f}")
    U_sep = max(U.values())
    active = [k for k, v in U.items() if np.isclose(v, U_sep, atol=0.005)]
    print(f"  Separator:       U = {U_sep:.2f}  ({', '.join(active)})")


def write_csv(rows, filename):
    """Write a list of dicts to a CSV file, one row per dict."""
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def case_row(case, props, U, detail, basis):
    """Phase properties and utilization of one case, in the units printed by report()."""
    U_sep = max(U.values())
    active = [k for k, v in U.items() if np.isclose(v, U_sep, atol=0.005)]
    return {
        "Case": case["name"],
        "m_F (t/h)": case["m_F"],
        "p (bara)": case["p"],
        "T (degC)": case["T"],
        "f_P (-)": case["f_P"],
        "beta (-)": round(props["beta"], 4),
        "beta_m (-)": round(props["beta_m"], 4),
        "m_G (t/h)": round(props["m_G"] * 3.6, 2),
        "Q_G (m3/h)": round(props["Q_G"] * 3600, 1),
        "rho_G (kg/m3)": round(props["rho_G"], 2),
        "m_L (t/h)": round(props["m_L"] * 3.6, 2),
        "Q_L (m3/h)": round(props["Q_L"] * 3600, 2),
        "rho_L (kg/m3)": round(props["rho_L"], 2),
        "rho_m (kg/m3)": round(props["rho_m"], 2),
        "Density term (-)": round(density_term(props), 3),
        "K_grav,act (m/s)": round(detail["K_grav_act"], 4),
        "K_grav,max (m/s)": basis["K_grav"],
        "K_mesh,act (m/s)": round(detail["K_mesh_act"], 4),
        "K_mesh,max (m/s)": round(detail["K_mesh_lim"], 4),
        "t_r (s)": round(detail["t_r"], 1),
        "t_r,min (s)": basis["t_r"],
        "U gravity section (-)": round(U["Gravity section"], 3),
        "U mesh pad (-)": round(U["Mesh pad"], 3),
        "U retention time (-)": round(U["Retention time"], 3),
        "U separator (-)": round(U_sep, 3),
        "Active constraint": " and ".join(active),
    }


def geometry_row(geom):
    """Vessel geometry from size_vessel()."""
    return {
        "D (m)": round(geom["D"], 3),
        "L (m)": round(geom["L"], 3),
        "L_eff (m)": round(geom["L_eff"], 3),
        "V_cyl (m3)": round(geom["V_cyl"], 3),
        "A_G at LAHH (m2)": round(geom["A_G"], 4),
        "u_G design (m/s)": round(geom["u_G_des"], 4),
        "u_G allowable design (m/s)": round(geom["u_grav_max_des"], 4),
        "K_mesh (m/s)": round(geom["K_mesh"], 4),
        "A_mesh (m2)": round(geom["A_mesh"], 4),
        "d_in (mm)": round(geom["d_in"] * 1000, 1),
        "d_out (mm)": round(geom["d_out"] * 1000, 1),
    }


def level_rows(geom):
    """Liquid levels from size_vessel(), highest first."""
    rows = []
    for name in ("LAHH", "LAH", "NLL", "LAL", "LALL"):
        h = geom["levels"][name]
        rows.append({
            "Level": name,
            "h (mm)": round(h * 1000, 1),
            "h/D (-)": round(h / geom["D"], 4),
            "phi (-)": round(phi_from_h(h, geom["D"]), 4),
            "Set by": geom["set_by"][name],
        })
    return rows


def plot_utilization(U, filename):
    names, values = list(U.keys()), list(U.values())
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif",
                         "font.size": 11})
    fig, ax = plt.subplots(figsize=(6.3, 0.55 * len(names) + 0.55))
    y = range(len(names))
    ax.barh(y, values, height=0.6, color="#1f4e79", zorder=2)
    ax.axvline(1.0, color="black", ls="--", lw=1.2, zorder=3)
    ax.text(1.0, -0.65, r"$U = 1$", ha="center", va="bottom", fontsize=10)
    for yi, u in zip(y, values):
        ax.text(u + 0.008, yi, f"{u:.2f}", va="center", ha="left", fontsize=9, zorder=4)
    ax.set_yticks(list(y), names)
    ax.invert_yaxis()
    ax.set_xlim(0, max(1.1, max(values) + 0.1))
    ax.set_xlabel(r"Utilization, $U$ [-]")
    ax.grid(axis="x", color="0.88", lw=0.8, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(filename + ".pdf")
    fig.savefig(filename + ".png", dpi=200)
    plt.close(fig)


def plot_comparison(results, filename):
    """Grouped horizontal bars, one group per constraint, one bar per case.
    In colour, but still readable in black and white: the fills differ
    clearly in lightness, and hatching separates the cases as well."""
    styles = [("#1f4e79", ""),     # dark blue, same as the other figures
              ("#e08a3c", "//"),   # orange, mid lightness
              ("#cfe3f2", ".."),   # pale blue, light
              ("#7a7a7a", "xx")]
    names = list(next(iter(results.values())).keys())
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif",
                         "font.size": 11, "hatch.linewidth": 0.6})
    fig, ax = plt.subplots(figsize=(6.3, 3.2))
    n = len(results)
    h = 0.8 / n
    y = np.arange(len(names))
    for i, ((case_name, U), (fill, hatch)) in enumerate(zip(results.items(), styles)):
        pos = y - 0.4 + h / 2 + i * h
        vals = [U[k] for k in names]
        ax.barh(pos, vals, height=h * 0.9, color=fill, hatch=hatch,
                edgecolor="black", lw=0.8, label=case_name, zorder=2)
        for p, u in zip(pos, vals):
            ax.text(u + 0.008, p, f"{u:.2f}", va="center", fontsize=8, zorder=4)
    ax.axvline(1.0, color="black", ls="--", lw=1.0, zorder=3)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.1)
    ax.set_xlabel(r"Utilization, $U$ [-]")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0),
              ncol=len(results), fontsize=10)
    ax.grid(axis="x", color="0.88", lw=0.8, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(filename + ".pdf")
    fig.savefig(filename + ".png", dpi=200)
    plt.close(fig)


# =====================================================================
# Run base case
# =====================================================================
if __name__ == "__main__":
    props = flash(CASE)
    geom = size_vessel(props, CASE, BASIS)
    U, detail = utilization(geom, props, CASE, BASIS)
    report(CASE, props, geom, U, detail, BASIS)
    plot_utilization(U, "utilization_design")

    # Aged plant: same vessel (geom from the design case), new operating points
    AGED = [
        dict(CASE, name="Aged A", m_F=60.0),
        dict(CASE, name="Aged B", m_F=60.0, p=50.0, f_P=0.79),
    ]
    results = {CASE["name"]: U}
    rows = [case_row(CASE, props, U, detail, BASIS)]
    for case in AGED:
        props_c = flash(case)
        U_c, detail_c = utilization(geom, props_c, case, BASIS)
        report(case, props_c, geom, U_c, detail_c, BASIS)
        results[case["name"]] = U_c
        rows.append(case_row(case, props_c, U_c, detail_c, BASIS))
    plot_comparison(results, "utilization_cases")

    # Same data as printed above, saved to CSV
    write_csv(rows, "results_cases.csv")
    write_csv([geometry_row(geom)], "results_geometry.csv")
    write_csv(level_rows(geom), "results_levels.csv")
    print("\nSaved results_cases.csv, results_geometry.csv and results_levels.csv")
    