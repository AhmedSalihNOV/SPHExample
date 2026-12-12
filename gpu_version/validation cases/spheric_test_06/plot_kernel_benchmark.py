"""Generate publication-quality graphs for the Moving Square (SPHERIC Test 06, Re=100)
multi-resolution kernel accuracy & speed benchmark."""

from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
BENCH_DIR = ROOT / "runs" / "kernel_benchmark"
REF_PATH = ROOT / "reference" / "Force_Re100.dat"


def load_reference(path: Path):
    ts, cdp, cdv = [], [], []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or not (s[0].isdigit() or s[0] in "+-."):
                continue
            cols = s.split()
            ts.append(float(cols[0]))
            cdp.append(float(cols[1]))
            cdv.append(float(cols[2]))
    return np.array(ts), np.array(cdp), np.array(cdv)


def load_drag_csv(path: Path):
    ts, cdp, cdv = [], [], []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ts.append(float(row["time"]))
            cdp.append(float(row["cd_pressure"]))
            cdv.append(float(row["cd_viscous"]))
    return np.array(ts), np.array(cdp), np.array(cdv)


def load_summary(path: Path):
    rows = {}
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows[row["kernel"]] = {
                k: (float(v) if k != "kernel" else v) for k, v in row.items()
            }
    return rows


COLORS = {
    "WendlandC2": "#1f77b4",
    "WendlandC4": "#2ca02c",
    "WendlandCM05": "#ff7f0e",
    "WendlandCM04": "#9467bd",
    "WendlandC6": "#d62728",
    "WendlandC0": "#8c564b",
    "CubicSpline": "#e377c2",
}


def make_fig1_drag_histories(ref_t, ref_cdp, ref_cdv):
    stable = ["WendlandC2", "WendlandC4", "WendlandCM05", "WendlandCM04"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), sharex=True)

    configs = [
        (0, "n020", "dx = 0.05 (n = 20, N = 19,600)"),
        (1, "n025", "dx = 0.04 (n = 25, N = 30,625)"),
    ]

    for col, ntag, title in configs:
        ax_p = axes[0, col]
        ax_v = axes[1, col]

        ax_p.plot(ref_t, ref_cdp, color="black", lw=2.2, ls="--", label="Reference (SPHERIC)", zorder=10)
        ax_v.plot(ref_t, ref_cdv, color="black", lw=2.2, ls="--", label="Reference (SPHERIC)", zorder=10)

        for k in stable:
            p = BENCH_DIR / f"Re100_{ntag}_{k}" / "drag_history.csv"
            if not p.exists():
                continue
            t, cdp, cdv = load_drag_csv(p)
            ax_p.plot(t, cdp, color=COLORS[k], lw=1.5, alpha=0.9, label=k)
            ax_v.plot(t, cdv, color=COLORS[k], lw=1.5, alpha=0.9, label=k)

        ax_p.set_title(f"Pressure Drag $C_{{d,p}}$ — {title}", fontsize=11, fontweight="bold")
        ax_v.set_title(f"Viscous Drag $C_{{d,v}}$ — {title}", fontsize=11, fontweight="bold")
        ax_p.set_ylabel("$C_{d,p}$")
        ax_v.set_ylabel("$C_{d,v}$")
        ax_v.set_xlabel("Time $t$ [s]")
        ax_p.set_xlim(0.0, 8.0)
        ax_p.set_ylim(-0.5, 9.5)
        ax_v.set_ylim(-0.05, 0.95)
        ax_p.grid(True, alpha=0.3)
        ax_v.grid(True, alpha=0.3)
        if col == 0:
            ax_p.legend(loc="upper right", fontsize=9, framealpha=0.9)

    fig.suptitle(
        "SPHERIC Test 06 (Moving Square, Re = 100): Drag Time Histories by Kernel & Resolution",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = BENCH_DIR / "fig1_drag_histories_n20_n25.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def make_fig2_accuracy_vs_speed(s20, s25):
    stable = ["WendlandC2", "WendlandC4", "WendlandCM05", "WendlandCM04"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel A: Grouped bar chart of Total Drag RMSE
    ax = axes[0]
    x = np.arange(len(stable))
    w = 0.36
    rmse20 = [s20[k]["rmse_cdtot"] for k in stable]
    rmse25 = [s25[k]["rmse_cdtot"] for k in stable]
    b1 = ax.bar(x - w / 2, rmse20, w, label="dx = 0.05 (n = 20)", color="#5b9bd5")
    b2 = ax.bar(x + w / 2, rmse25, w, label="dx = 0.04 (n = 25)", color="#2ca02c")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.3f}",
                    ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(stable, rotation=15, ha="right")
    ax.set_ylabel("Total Drag RMSE ($C_{d,p} + C_{d,v}$)")
    ax.set_title("(a) Total Drag RMSE vs. Resolution", fontweight="bold")
    ax.set_ylim(0, max(rmse20 + rmse25) * 1.18)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=9)

    # Panel B: Accuracy vs Speed scatter (Pareto)
    ax = axes[1]
    for k in stable:
        ax.scatter(s20[k]["wall_s"], s20[k]["rmse_cdtot"], color=COLORS[k], marker="o",
                   s=85, edgecolor="black", linewidth=0.7, label=f"{k} (n=20)" if False else None)
        ax.scatter(s25[k]["wall_s"], s25[k]["rmse_cdtot"], color=COLORS[k], marker="s",
                   s=95, edgecolor="black", linewidth=0.7)
        ax.annotate(
            "",
            xy=(s25[k]["wall_s"], s25[k]["rmse_cdtot"]),
            xytext=(s20[k]["wall_s"], s20[k]["rmse_cdtot"]),
            arrowprops=dict(arrowstyle="->", color=COLORS[k], lw=1.3, alpha=0.65),
        )
        ax.text(s25[k]["wall_s"] + 3, s25[k]["rmse_cdtot"] + 0.015, k,
                color=COLORS[k], fontsize=8.5, fontweight="bold")
    ax.scatter([], [], color="gray", marker="o", s=70, edgecolor="black", label="dx = 0.05 (n = 20)")
    ax.scatter([], [], color="gray", marker="s", s=75, edgecolor="black", label="dx = 0.04 (n = 25)")
    ax.set_xlabel("GPU Wall Time [s] (lower is faster)")
    ax.set_ylabel("Total Drag RMSE (lower is better)")
    ax.set_title("(b) Accuracy vs. Speed (RTX A1000)", fontweight="bold")
    ax.set_xlim(95, 285)
    ax.set_ylim(0.2, 1.45)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel C: Peak Cd_p and Steady-State Cd_tot errors at dx = 0.04
    ax = axes[2]
    peak25 = [s25[k]["peak_cdp_err_pct"] for k in stable]
    stdy25 = [s25[k]["steady_cdtot_err_pct"] for k in stable]
    b1 = ax.bar(x - w / 2, peak25, w, label="Peak $C_{d,p}$ Error (%)", color="#ff7f0e")
    b2 = ax.bar(x + w / 2, stdy25, w, label="Steady $C_{d,tot}$ (4–8 s) (%)", color="#9467bd")
    ax.axhline(0, color="black", lw=0.9)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            dy = 0.3 if h >= 0 else -0.3
            ax.text(bar.get_x() + bar.get_width() / 2, h + dy, f"{h:+.1f}%",
                    ha="center", va=va, fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(stable, rotation=15, ha="right")
    ax.set_ylabel("Relative Error vs. Reference [%]")
    ax.set_title("(c) Peak & Steady-State Error (dx = 0.04)", fontweight="bold")
    ax.set_ylim(-10.5, 11.5)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5, loc="lower left")

    fig.suptitle(
        "Moving Square (Re = 100): Kernel Accuracy & Speed Tradeoff Across Resolutions",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = BENCH_DIR / "fig2_accuracy_vs_speed.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def make_fig3_unstable_kernels(ref_t, ref_cdp):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)

    for ax, ntag, title, kernels in [
        (axes[0], "n020", "dx = 0.05 (n = 20)", ["WendlandC4", "WendlandC6", "WendlandC0", "CubicSpline"]),
        (axes[1], "n025", "dx = 0.04 (n = 25)", ["WendlandC4", "WendlandC6"]),
    ]:
        for k in kernels:
            p = BENCH_DIR / f"Re100_{ntag}_{k}" / "drag_history.csv"
            if not p.exists():
                continue
            t, cdp, _ = load_drag_csv(p)
            ref_interp = np.interp(t, ref_t, ref_cdp)
            err = np.abs(cdp - ref_interp)
            ax.semilogy(t, np.maximum(err, 1e-4), color=COLORS[k], lw=1.6, label=k)
        ax.set_title(f"$|C_{{d,p}}(t) - C_{{d,p}}^{{\\mathrm{{ref}}}}(t)|$ — {title}", fontweight="bold")
        ax.set_xlabel("Time $t$ [s]")
        ax.set_xlim(0, 8.0)
        ax.set_ylim(1e-3, 1e3)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="upper left", fontsize=9)

    axes[0].set_ylabel("Absolute Pressure-Drag Error (log scale)")
    fig.suptitle(
        "Unstable / Spiking Kernels (C0, C6, CubicSpline) vs. Stable WendlandC4",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = BENCH_DIR / "fig3_unstable_kernels.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main():
    ref_t, ref_cdp, ref_cdv = load_reference(REF_PATH)
    s20 = load_summary(BENCH_DIR / "summary_dx0.05_coefh2.0.csv")
    s25 = load_summary(BENCH_DIR / "summary_dx0.04_coefh2.0.csv")

    f1 = make_fig1_drag_histories(ref_t, ref_cdp, ref_cdv)
    f2 = make_fig2_accuracy_vs_speed(s20, s25)
    f3 = make_fig3_unstable_kernels(ref_t, ref_cdp)
    print("Generated:")
    for f in (f1, f2, f3):
        print(" ", f)


if __name__ == "__main__":
    main()
