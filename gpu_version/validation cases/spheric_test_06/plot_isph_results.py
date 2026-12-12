import os
import numpy as np
import matplotlib.pyplot as plt

case_dir = os.path.dirname(os.path.abspath(__file__))

# 1. Load FD reference Force_Re100.dat
ref_path = os.path.join(case_dir, "reference", "Force_Re100.dat")
ref_t, ref_cd, ref_cdp, ref_cdv = [], [], [], []
with open(ref_path, "r") as f:
    for line in f:
        s = line.strip()
        if not s or s[0].isalpha() or s[0] == "#":
            continue
        parts = s.split()
        if len(parts) >= 3:
            t_v = float(parts[0])
            cdp_v = float(parts[1])
            cdv_v = float(parts[2])
            ref_t.append(t_v)
            ref_cdp.append(cdp_v)
            ref_cdv.append(cdv_v)
            ref_cd.append(cdp_v + cdv_v)
ref_t = np.array(ref_t)
ref_cd = np.array(ref_cd)
ref_cdp = np.array(ref_cdp)
ref_cdv = np.array(ref_cdv)

# 2. Load ISPH drag CSV
isph_path = os.path.join(case_dir, "isph_drag_re100.csv")
data = np.loadtxt(isph_path, delimiter=",", skiprows=1)
t, cd, cdp, cdv = data[:, 0], data[:, 1], data[:, 2], data[:, 3]

# Compute NRMSE against FD reference
ref_cd_i = np.interp(t, ref_t, ref_cd)
ref_cdp_i = np.interp(t, ref_t, ref_cdp)
ref_cdv_i = np.interp(t, ref_t, ref_cdv)
nrmse_tot = 100.0 * np.sqrt(np.mean((cd - ref_cd_i) ** 2)) / (np.max(ref_cd_i) - np.min(ref_cd_i))
nrmse_p = 100.0 * np.sqrt(np.mean((cdp - ref_cdp_i) ** 2)) / (np.max(ref_cdp_i) - np.min(ref_cdp_i))
nrmse_v = 100.0 * np.sqrt(np.mean((cdv - ref_cdv_i) ** 2)) / (np.max(ref_cdv_i) - np.min(ref_cdv_i))
print(f"ISPH vs FD NRMSE: Total={nrmse_tot:.2f}%, Pressure={nrmse_p:.2f}%, Viscous={nrmse_v:.2f}%")

# Figure 1: Drag comparison
fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
axes[0].plot(ref_t, ref_cd, "k-", lw=2, label="FD Reference (Re=100)")
axes[0].plot(t, cd, "r-", lw=1.4, label=f"GPU ISPH (PPE) — NRMSE {nrmse_tot:.1f}%")
axes[0].set_ylabel("Total $C_d$")
axes[0].legend(loc="upper right")
axes[0].grid(True, alpha=0.3)
axes[0].set_title("SPHERIC Test 06 (Moving Square, Re = 100): Matrix-Free GPU ISPH (PPE) vs FD Reference")

axes[1].plot(ref_t, ref_cdp, "k-", lw=2, label="FD Reference $C_{d,p}$")
axes[1].plot(t, cdp, "b-", lw=1.4, label=f"GPU ISPH $C_{{d,p}}$ — NRMSE {nrmse_p:.1f}%")
axes[1].set_ylabel("Pressure $C_{d,p}$")
axes[1].legend(loc="upper right")
axes[1].grid(True, alpha=0.3)

axes[2].plot(ref_t, ref_cdv, "k-", lw=2, label="FD Reference $C_{d,v}$")
axes[2].plot(t, cdv, "g-", lw=1.4, label=f"GPU ISPH $C_{{d,v}}$ — NRMSE {nrmse_v:.1f}%")
axes[2].set_ylabel("Viscous $C_{d,v}$")
axes[2].set_xlabel("Time $t$ [s]")
axes[2].legend(loc="upper right")
axes[2].grid(True, alpha=0.3)

fig.tight_layout()
out1 = os.path.join(case_dir, "fig_isph_drag_vs_fd.png")
fig.savefig(out1, dpi=150)
print(f"Saved {out1}")

# Figure 2: Snapshot at t = 4.0 s
snap_path = os.path.join(case_dir, "isph_snapshot_t4.csv")
if os.path.exists(snap_path):
    snap = np.loadtxt(snap_path, delimiter=",", skiprows=1)
    x, y, vx, vy, p, m = snap[:, 0], snap[:, 1], snap[:, 2], snap[:, 3], snap[:, 4], snap[:, 5]
    fluid = m == 1
    body = m == 3
    speed = np.hypot(vx, vy)
    p_shift = p[fluid] - np.median(p[fluid])

    fig2, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, sharey=True)
    sc1 = ax1.scatter(x[fluid], y[fluid], c=p_shift, s=4, cmap="RdBu_r", vmin=-1000, vmax=1000)
    ax1.scatter(x[body], y[body], c="black", s=4)
    ax1.set_aspect("equal")
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 5)
    ax1.set_ylabel("y [m]")
    ax1.set_title("GPU ISPH (PPE) at t = 4.0 s: Gauge Pressure $p - p_{\\mathrm{med}}$ [Pa]")
    plt.colorbar(sc1, ax=ax1, label="Pa")

    sc2 = ax2.scatter(x[fluid], y[fluid], c=speed[fluid], s=4, cmap="viridis", vmin=0, vmax=1.5)
    ax2.scatter(x[body], y[body], c="black", s=4)
    ax2.set_aspect("equal")
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 5)
    ax2.set_xlabel("x [m]")
    ax2.set_ylabel("y [m]")
    ax2.set_title("GPU ISPH (PPE) at t = 4.0 s: Velocity Magnitude $\\|\\mathbf{v}\\|$ [m/s] (No Wake Cavitation)")
    plt.colorbar(sc2, ax=ax2, label="m/s")

    fig2.tight_layout()
    out2 = os.path.join(case_dir, "fig_isph_fields_t4.png")
    fig2.savefig(out2, dpi=150)
    print(f"Saved {out2}")
