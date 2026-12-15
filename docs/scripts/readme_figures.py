"""Generate reproducible light and dark README hero figures.

Runs a deterministic 1D monolithic sediment column coupled to finite
well-mixed overlying water reservoirs on the NumPy backend and renders
light and dark 3-panel PNGs without mutating global Matplotlib rcParams.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from porousmedialab import Column, NoFlux, Reservoir, TotalFlux, stretched_grid
from porousmedialab.kinetics import inhibition, monod

DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "_static" / "readme"


def build_and_run():
    """Run a 41-node monolithic sediment column under finite reservoirs."""
    x = stretched_grid(15.0, 0.08, 0.9, 1.12, uniform_depth=0.8)
    tend = 90.0
    dt = 2.0
    n_steps = int(round(tend / dt))

    col = Column.from_grid(
        x,
        tend=tend,
        dt=dt,
        w=5.5e-4,
        porosity=lambda z: 0.75 + 0.15 * np.exp(-0.25 * z),
        streaming=True,
        ode_method="batched_stiff",
        coupling="monolithic",
        reaction_backend="numpy",
        rtol=1e-5,
        atol=1e-9,
        units=dict(length="cm", time="d", concentration="mmol/L"),
    )
    col.add_species(
        "O2",
        D=1.01,
        init_conc=0.28 * np.exp(-x / 1.5),
        phase="aqueous",
        top=Reservoir(height=60.0, conc=0.28, source=0.0),
        bottom=NoFlux(),
    )
    col.add_species(
        "NO3",
        D=0.96,
        init_conc=0.12 * np.exp(-x / 3.0),
        phase="aqueous",
        top=Reservoir(height=60.0, conc=0.12, source=0.0),
        bottom=NoFlux(),
    )
    col.add_species(
        "SO4",
        D=0.52,
        init_conc=1.20 + 0.30 * np.exp(-x / 5.0),
        phase="aqueous",
        top=Reservoir(height=60.0, conc=1.50, source=0.0),
        bottom=NoFlux(),
    )
    col.add_species(
        "OM",
        D=0.041,
        init_conc=18.0,
        phase="solid",
        top=TotalFlux(0.40),
        bottom=NoFlux(),
    )

    col.constants.update(k=0.0045, Km_O2=0.02, Km_NO3=0.01, Km_SO4=0.15)
    col.add_reaction(
        "aerobic",
        "OM + O2 ->",
        "k * OM * " + monod("O2", "Km_O2"),
        per="solid",
    )
    col.add_reaction(
        "denit",
        "OM + 4/5 NO3 ->",
        "k * OM * " + monod("NO3", "Km_NO3") + " * " + inhibition("O2", "Km_O2"),
        per="solid",
    )
    col.add_reaction(
        "sulfate",
        "OM + 1/2 SO4 ->",
        "0.5 * k * OM * "
        + monod("SO4", "Km_SO4")
        + " * "
        + inhibition("NO3", "Km_NO3")
        + " * "
        + inhibition("O2", "Km_O2"),
        per="solid",
    )

    times = np.zeros(n_steps + 1)
    o2_hist = np.zeros((col.N, n_steps + 1))
    o2_hist[:, 0] = col.profiles["O2"]

    res_o2 = np.zeros(n_steps + 1)
    res_o2[0] = 0.28
    res_no3 = np.zeros(n_steps + 1)
    res_no3[0] = 0.12
    swi_o2_uptake = np.zeros(n_steps)
    t_mid = np.zeros(n_steps)

    for idx in range(n_steps):
        rep = col.step(dt)
        times[idx + 1] = rep.t1
        o2_hist[:, idx + 1] = col.profiles["O2"]
        res_o2[idx + 1] = rep.reservoir_top["O2"]
        res_no3[idx + 1] = rep.reservoir_top["NO3"]
        # StepReport.top_flux is positive outward; negate for uptake into sediment.
        swi_o2_uptake[idx] = -rep.top_flux["O2"] / rep.dt
        t_mid[idx] = 0.5 * (rep.t0 + rep.t1)

    mb = col.mass_balance()
    if not mb.closes(1e-10):
        raise RuntimeError(f"Hero model mass balance failed to close:\n{mb}")

    return {
        "x": col.x.copy(),
        "times": times,
        "t_mid": t_mid,
        "o2_hist": o2_hist,
        "final_o2": col.profiles["O2"].copy(),
        "final_no3": col.profiles["NO3"].copy(),
        "final_so4": col.profiles["SO4"].copy(),
        "res_o2": res_o2,
        "res_no3": res_no3,
        "swi_o2_uptake": swi_o2_uptake,
        "n_nodes": col.N,
        "n_steps": n_steps,
    }


def render_hero(data: dict, theme: str, out_dir: Path) -> Path:
    """Render one themed 3-panel hero PNG using a scoped Matplotlib style."""
    is_dark = theme == "dark"
    style = "dark_background" if is_dark else "default"

    if is_dark:
        bg = "#0d1117"
        panel_bg = "#161b22"
        fg = "#e6edf3"
        grid_color = "#30363d"
        c_o2 = "#58a6ff"
        c_no3 = "#f0883e"
        c_so4 = "#bc8cff"
        c_uptake = "#3fb950"
        cmap = "cividis"
    else:
        bg = "#ffffff"
        panel_bg = "#ffffff"
        fg = "#1f2328"
        grid_color = "#d0d7de"
        c_o2 = "#0969da"
        c_no3 = "#d15704"
        c_so4 = "#8250df"
        c_uptake = "#1a7f37"
        cmap = "viridis"

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"hero-{theme}.png"

    with plt.style.context(style):
        fig, (ax_a, ax_b, ax_c) = plt.subplots(
            1, 3, figsize=(11.6, 3.6), layout="constrained"
        )
        fig.patch.set_facecolor(bg)
        for ax in (ax_a, ax_b, ax_c):
            ax.set_facecolor(panel_bg)
            ax.tick_params(colors=fg, labelsize=8.5)
            for spine in ax.spines.values():
                spine.set_color(grid_color)

        # Panel A: Pore-water O2 depth-time heatmap (depth downward)
        mesh = ax_a.pcolormesh(
            data["times"],
            data["x"],
            data["o2_hist"],
            shading="nearest",
            cmap=cmap,
            vmin=0.0,
            vmax=0.28,
        )
        ax_a.invert_yaxis()
        ax_a.set_ylim(6.0, 0.0)
        ax_a.set_xlabel("Time (d)", color=fg, fontsize=9)
        ax_a.set_ylabel("Depth (cm)", color=fg, fontsize=9)
        ax_a.set_title("A. Pore-water O2 (monolithic)", color=fg, fontsize=10, pad=6)
        cbar = fig.colorbar(mesh, ax=ax_a, pad=0.02, aspect=24)
        cbar.set_label("O2 (mmol/L)", color=fg, fontsize=8.5)
        cbar.ax.tick_params(colors=fg, labelsize=8)
        cbar.outline.set_edgecolor(grid_color)

        # Panel B: Final redox depth profiles (depth downward)
        ax_b.plot(data["final_o2"], data["x"], lw=2.0, color=c_o2, label="O2")
        ax_b.plot(data["final_no3"], data["x"], lw=2.0, color=c_no3, label="NO3")
        ax_b.plot(
            data["final_so4"] / 5.0,
            data["x"],
            lw=2.0,
            ls="--",
            color=c_so4,
            label="SO4 / 5",
        )
        ax_b.invert_yaxis()
        ax_b.set_ylim(10.0, 0.0)
        ax_b.set_xlabel("Concentration (mmol/L)", color=fg, fontsize=9)
        ax_b.set_ylabel("Depth (cm)", color=fg, fontsize=9)
        ax_b.set_title(
            f"B. Redox profiles at t = {int(data['times'][-1])} d",
            color=fg,
            fontsize=10,
            pad=6,
        )
        ax_b.grid(True, color=grid_color, alpha=0.5, linewidth=0.6)
        leg_b = ax_b.legend(frameon=False, fontsize=8.5, loc="lower center")
        for text in leg_b.get_texts():
            text.set_color(fg)

        # Panel C: Bottom-water reservoir O2 and SWI uptake flux
        line_o2 = ax_c.plot(
            data["times"],
            data["res_o2"],
            lw=2.0,
            color=c_o2,
            label="Reservoir O2",
        )
        line_no3 = ax_c.plot(
            data["times"],
            data["res_no3"],
            lw=1.8,
            ls="--",
            color=c_no3,
            label="Reservoir NO3",
        )
        ax_c.set_xlabel("Time (d)", color=fg, fontsize=9)
        ax_c.set_ylabel("Bottom-water conc. (mmol/L)", color=fg, fontsize=9)
        ax_c.set_ylim(bottom=0.0)
        ax_c.set_title("C. Overlying reservoir and SWI uptake", color=fg, fontsize=10, pad=6)
        ax_c.grid(True, color=grid_color, alpha=0.5, linewidth=0.6)

        ax_c2 = ax_c.twinx()
        ax_c2.tick_params(colors=c_uptake, labelsize=8.5)
        for spine in ax_c2.spines.values():
            spine.set_color(grid_color)
        line_flux = ax_c2.plot(
            data["t_mid"],
            data["swi_o2_uptake"],
            lw=1.9,
            ls=":",
            color=c_uptake,
            label="SWI O2 uptake (+in)",
        )
        ax_c2.set_ylabel(
            "SWI O2 uptake (+into sediment, mmol/L*cm/d)",
            color=c_uptake,
            fontsize=8.2,
        )
        ax_c2.set_ylim(0.0, 0.125)

        handles = line_o2 + line_no3 + line_flux
        labels = [h.get_label() for h in handles]
        leg_c = ax_c.legend(handles, labels, frameon=False, fontsize=8.0, loc="lower left")
        for text in leg_c.get_texts():
            text.set_color(fg)

        fig.savefig(out_path, dpi=200, facecolor=bg)
        plt.close(fig)

    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate light/dark README hero figures.")
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for hero-light.png and hero-dark.png.",
    )
    args = parser.parse_args(argv)

    rc_before = dict(matplotlib.rcParams)
    data = build_and_run()
    light_path = render_hero(data, "light", args.out)
    dark_path = render_hero(data, "dark", args.out)
    if dict(matplotlib.rcParams) != rc_before:
        raise RuntimeError("Global matplotlib.rcParams mutated during rendering.")

    for path in (light_path, dark_path):
        size_kb = path.stat().st_size / 1024.0
        print(f"Wrote {path} ({size_kb:.1f} KB)")
    print(f"Model: N={data['n_nodes']} nodes, {data['n_steps']} steps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
