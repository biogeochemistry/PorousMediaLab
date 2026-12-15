"""G0 and border-LA benchmark harness for monolithic Reservoir BC on D-48 (#160).

Usage:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \\
        PYTHONPATH=. python benchmarks/benchmark_monolithic_reservoir.py \\
        --dump /path/to/pml_d48_scenario_dump --reservoir 377.89 --days 0,63,99,256,279
"""

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

from porousmedialab import Column, Fixed, Flux, Reservoir, TotalFlux, _monolithic, reaction_backend

_P2_DAY_INDEX = {0: 0, 99: 1, 256: 2, 63: 3, 279: 4}


def _top_boundary(kind, value):
    k = str(kind).lower()
    if k in ("dirichlet", "constant"):
        return Fixed(value)
    if k == "total_flux":
        return TotalFlux(value)
    if k in ("flux", "neumann"):
        return Flux(value)
    raise ValueError(f"Unsupported D-48 bc_top_type: {kind!r}")


def load_dump(dump_dir):
    with open(os.path.join(dump_dir, "manifest.json")) as f:
        man = json.load(f)
    p2 = dict(np.load(os.path.join(dump_dir, "p2_diagnostic_days.npz")))
    sc = dict(np.load(os.path.join(dump_dir, "pml_d48_scenario.npz")))
    return man, p2, sc


def _add_d48_species(col, man, p2, p2_i):
    theta_map = {
        "aq": np.asarray(man["grid"]["theta_aq"], dtype=np.float64),
        "s": np.asarray(man["grid"]["theta_s"], dtype=np.float64),
        "gas": np.asarray(man["grid"]["theta_gas"], dtype=np.float64),
        "accumulator": np.asarray(man["grid"]["theta_acc"], dtype=np.float64),
    }
    for sp in man["species"]:
        s = sp["index"]
        if sp["mobile"]:
            top_v = float(p2["C_start"][p2_i, s, 0]) if sp["irrigated"] else float(p2["bc_top"][p2_i, s])
            col.add_species(
                theta_map[sp["phase"]], sp["name"], D=p2["D"][p2_i, s],
                init_conc=p2["C_start"][p2_i, s],
                bc_top_value=top_v, bc_top_type=sp["bc_top_type"],
                bc_bot_value=float(p2["bc_bot"][p2_i, s]), bc_bot_type=sp["bc_bot_type"],
                w=p2["v"][p2_i, s], phase=sp["pml_phase"], density=sp["density"],
                negative_policy="allow" if sp["negative_policy"] == "allow" else None,
                atol=sp["atol"],
            )
        else:
            col.add_species(1, sp["name"], init_conc=p2["C_start"][p2_i, s], mobile=False, atol=sp["atol"])


def _configure_d48_chemistry(col, man, p2, p2_i):
    col.constants.update(dict(zip(man["constant_names"], p2["constants"][p2_i])))
    pka = {a: p2[f"pKa_{a}"][p2_i] for a in ("DIC", "TNH4", "TH2S", "PO4")}
    ab = man["acid_base"]
    for acid in ab["acids"]:
        col.add_acid(tuple(acid["names"]), pka[acid["total"]], charge=acid["charge"], total=acid["total"])
    for ion in ab["ions"]:
        col.add_ion(ion["name"], ion["charge"], read_only=ion["read_only"])
    col.add_background_charge(ab["background_charge"])
    col.add_water_diagnostics()
    col.set_acid_base_constants(pKw=p2["pKw"][p2_i], conc_to_molar=ab["conc_to_molar"])
    col.functions.update(ab["functions"])
    for sp in man["species"]:
        if sp["irrigated"]:
            col.add_nonlocal_exchange(sp["name"], p2["alpha"][p2_i], c0="top")
    for rxn in man["reactions"]:
        col.add_rate(rxn["name"], rxn["rate_expr"], per=rxn["pml_per"])
    col.dcdt.update(man["dcdt"])


def build_d48_column(man, p2, day_idx, *, backend="compiled", reservoir_h=None):
    """Build a persistent monolithic D-48 Column initialized at dump day_idx (0, 63, 99, 256, 279)."""
    p2_i = _P2_DAY_INDEX[day_idx]
    x = np.asarray(man["grid"]["x"], dtype=np.float64)
    dt = float(man["dt_yr"])
    col = Column.from_grid(
        x, dt, dt,
        streaming=True, splitting="strang", time_weight=1.0,
        advection="auto", ode_method="batched_stiff", coupling="monolithic",
        negative_policy="raise", negative_tol=man["negative_tol"],
        rtol=man["rtol"], atol=man["default_atol"],
        ph_coupling="implicit", reaction_backend=backend, reaction_threads=1,
    )
    _add_d48_species(col, man, p2, p2_i)
    col.set_state({sp["name"]: p2["C_start"][p2_i, sp["index"]] for sp in man["species"]})
    _configure_d48_chemistry(col, man, p2, p2_i)
    aq_set = set(man["aqueous_species_names"])
    opening = col.state
    for sp in man["species"]:
        if not sp["mobile"]:
            continue
        name = sp["name"]
        top_v = float(p2["bc_top"][p2_i, sp["index"]])
        if reservoir_h is not None and name in aq_set:
            col.set_boundary(name, top=Reservoir(reservoir_h, conc=top_v, source=0.0))
        else:
            col.set_boundary(name, top=_top_boundary(sp["bc_top_type"], top_v))
    col.set_state(opening)
    return col, dt


def apply_daily_forcing(col, man, sc, day_idx, *, reservoir_h=None):
    """Apply daily MLS-style updates for replay day day_idx on a persistent Column."""
    aq_set = set(man["aqueous_species_names"])
    for sp in man["species"]:
        if sp["mobile"]:
            col.update_diffusion(sp["name"], sc["D"][day_idx, sp["index"]])
    col.set_constants(dict(zip(man["constant_names"], sc["constants"][day_idx])))
    pka = {a: sc[f"pKa_{a}"][day_idx] for a in ("DIC", "TNH4", "TH2S", "PO4")}
    col.set_acid_base_constants(pKa=pka, pKw=sc["pKw"][day_idx])
    c_top_start = {}
    for sp in man["species"]:
        if not sp["mobile"]:
            continue
        name = sp["name"]
        top_v = float(sc["bc_top"][day_idx, sp["index"]])
        if reservoir_h is not None and name in aq_set:
            col.set_boundary(name, top=Reservoir(reservoir_h, conc=top_v, source=0.0))
            c_top_start[name] = top_v
        else:
            col.set_boundary(name, top=_top_boundary(sp["bc_top_type"], top_v))
        if sp["irrigated"]:
            col.add_nonlocal_exchange(name, sc["alpha"][day_idx], c0="top")
    return c_top_start


def _species_closures(report, man, reservoir_h, c_top_start):
    max_sed = max_res = max_comb = max_cons = 0.0
    aq_names = man["aqueous_species_names"]
    for sp in man["species"]:
        nm = sp["name"]
        dI = report.inventory_end[nm] - report.inventory_start[nm]
        rhs = (-report.top_flux[nm] - report.bottom_flux[nm] - report.nonlocal_[nm]
               + report.reaction_amounts[nm] + report.clamp_amounts[nm])
        denom = max(abs(report.inventory_start[nm]), abs(report.inventory_end[nm]),
                    abs(report.top_flux[nm]), abs(report.bottom_flux[nm]),
                    abs(report.nonlocal_[nm]), abs(report.reaction_amounts[nm]), 1e-12)
        max_sed = max(max_sed, abs(dI - rhs) / denom)
    if reservoir_h is None:
        return max_sed, 0.0, 0.0, 0.0
    for nm in aq_names:
        rd = report.reservoir_delta[nm]
        top, nl = report.top_flux[nm], report.nonlocal_[nm]
        r_den = max(abs(rd), abs(top), abs(nl), 1e-30)
        max_res = max(max_res, abs(rd - top - nl) / r_den)
        dI = report.inventory_end[nm] - report.inventory_start[nm]
        c_den = max(abs(report.inventory_start[nm]), abs(top), abs(report.bottom_flux[nm]),
                    abs(nl), abs(report.reaction_amounts[nm]),
                    reservoir_h * max(abs(c_top_start[nm]), abs(report.reservoir_top[nm])), 1e-12)
        max_comb = max(max_comb, abs(dI + rd + report.bottom_flux[nm]
                                     - report.reaction_amounts[nm] - report.clamp_amounts[nm]) / c_den)
        cs_den = reservoir_h * max(abs(c_top_start[nm]), abs(report.reservoir_top[nm])) + 1e-30
        max_cons = max(max_cons, abs(rd - reservoir_h * (report.reservoir_top[nm] - c_top_start[nm])) / cs_den)
    return max_sed, max_res, max_comb, max_cons


def _element_closure(report, man, reservoir_h):
    aq_set = set(man["aqueous_species_names"])
    n_elem = len(man["units_and_conventions"]["element_order"])
    max_el = 0.0
    for e_idx in range(n_elem):
        lhs = rhs = scale = 0.0
        for sp in man["species"]:
            w = float(sp["element_weights_float"][e_idx])
            if w == 0.0:
                continue
            nm = sp["name"]
            dI = report.inventory_end[nm] - report.inventory_start[nm]
            if reservoir_h is not None and nm in aq_set:
                rd = report.reservoir_delta[nm]
                lhs += w * (dI + rd)
                rhs += w * (-report.bottom_flux[nm] + report.clamp_amounts[nm])
                scale += abs(w) * (abs(report.inventory_start[nm]) + abs(rd) + abs(report.reaction_amounts[nm]))
            else:
                lhs += w * dI
                rhs += w * (-report.top_flux[nm] - report.bottom_flux[nm]
                            - report.nonlocal_[nm] + report.clamp_amounts[nm])
                scale += abs(w) * (abs(report.inventory_start[nm]) + abs(report.top_flux[nm])
                                   + abs(report.reaction_amounts[nm]))
        max_el = max(max_el, abs(lhs - rhs) / max(scale, 1e-12))
    return max_el


def run_g0_chains(man, p2, sc, start_days, *, reservoir_h):
    """Run 5 seasonal 5-day chains (20 warm days) on one persistent compiled Column."""
    col, dt = build_d48_column(man, p2, start_days[0], backend="compiled", reservoir_h=reservoir_h)
    # Cold compile / warm-up before measuring seasonal chains
    reaction_backend.prepare(col)
    key = getattr(col, "_monolithic_last_dispatcher_key", None)
    run = reaction_backend._MONO_CACHE[key].monolithic_integrate if key is not None else None
    warm_steps = []
    warm_drivers = []
    warm_attempts = []
    recompiles = 0
    worst = [0.0, 0.0, 0.0, 0.0, 0.0]
    sig_start = len(run.signatures) if run is not None else None
    for d0 in start_days:
        p2_i = _P2_DAY_INDEX[d0]
        opening = {sp["name"]: p2["C_start"][p2_i, sp["index"]] for sp in man["species"]}
        col.set_state(opening)
        for offset in range(5):
            dday = d0 + offset
            c_top_start = apply_daily_forcing(col, man, sc, dday, reservoir_h=reservoir_h)
            t0 = time.perf_counter()
            rep = col.step(dt)
            elapsed = time.perf_counter() - t0
            if run is None:
                run = reaction_backend._MONO_CACHE[col._monolithic_last_dispatcher_key].monolithic_integrate
                sig_start = len(run.signatures)
            st = rep.monolithic_solver_stats
            cl = _species_closures(rep, man, reservoir_h, c_top_start)
            el = _element_closure(rep, man, reservoir_h)
            for idx, val in enumerate((*cl, el)):
                worst[idx] = max(worst[idx], val)
            if offset > 0:
                warm_steps.append(elapsed)
                warm_drivers.append(st.wall_time)
                warm_attempts.append(st.attempts)
                recompiles += st.recompiles
    return {
        "reservoir_h": reservoir_h,
        "warm_days": len(warm_steps),
        "warm_mean_s": float(np.mean(warm_steps)),
        "warm_max_s": float(np.max(warm_steps)),
        "driver_warm_mean_s": float(np.mean(warm_drivers)),
        "attempts_mean": float(np.mean(warm_attempts)),
        "ms_per_attempt": float(1e3 * np.sum(warm_drivers) / np.sum(warm_attempts)),
        "recompiles": recompiles,
        "sig_start": sig_start,
        "sig_end": len(run.signatures),
        "max_sed_closure": worst[0],
        "max_res_closure": worst[1],
        "max_comb_closure": worst[2],
        "max_cons_closure": worst[3],
        "max_elem_closure": worst[4],
    }


def bench_border_la(man, p2, *, reservoir_h=377.89, repeats=9):
    """Measure m=0 vs m=13 (1 factor + 4 solves, min of repeats) on real D-48 day-2 matrix."""
    from porousmedialab import _monolithic_numba as nb

    col, dt = build_d48_column(man, p2, 256, backend="compiled", reservoir_h=reservoir_h)
    snap = col._reaction_setup_snapshot()
    snap._expression_check()
    transported = [(nm, sp) for nm, sp in snap.species.items() if sp["int_transport"]]
    snap._prepare_monolithic_transport(transported)
    snap._refresh_implicit_ph_bindings()
    prog, consts = snap._monolithic_program(snap._negative_policies())
    tr = _monolithic.build_transport(snap, dt)
    res = _monolithic.build_reservoir(snap, tr)
    Y0 = np.asarray([snap.profiles[nm] for nm in tr.names], dtype=np.float64)
    _, J_chem = prog.rhs_jac(Y0, consts, np.arange(tr.N))
    plan = _monolithic.build_scc_plan(tr.active_idx, prog.ir.jac.keys())
    ws = _monolithic.CompiledWorkspace(tr.S_tot, tr.N, 0, plan)
    ws.ensure_reservoir(res.m)
    inv_hg = 1.0 / (1e-4 * _monolithic.GAMMA)
    nb.res_init_static(tr.sub_t, tr.pinned, res.res_idx, res.alpha, res.den,
                       tr.R_face, res.Wirr, ws.B_res, ws.C_diag)
    nb.res_refresh_jac(J_chem, tr.pinned, res.res_idx, res.eps, ws.B_res, ws.C_node0)
    rng = np.random.default_rng(7)
    rhs = rng.normal(size=(tr.N, tr.S_tot))
    rhs[tr.pinned.T] = 0.0
    rhs_z = rng.normal(size=res.m)
    x_out = np.empty_like(rhs)

    def _run_m0():
        t0 = time.perf_counter()
        nb.scc_factor(
            J_chem, tr.diag_t, tr.sub_t, tr.sup_t, tr.pinned, inv_hg,
            plan.perm_y, plan.comp_starts, plan.comp_sizes, plan.blk_offsets, plan.single_idx,
            ws.LU_buf, ws.G_buf, ws.P_buf, ws.td_d, ws.td_l, ws.td_u, ws.Lo_blk, ws.Up_blk)
        for _ in range(4):
            nb.scc_solve(
                J_chem, tr.pinned, plan.perm_y, plan.comp_starts, plan.comp_sizes, plan.blk_offsets,
                plan.single_idx, plan.up_comp_starts, plan.up_row_local, plan.up_col_perm,
                plan.up_row_orig, plan.up_col_orig, ws.LU_buf, ws.G_buf, ws.P_buf, ws.td_d,
                ws.td_l, ws.td_u, ws.Lo_blk, ws.x_perm, rhs, x_out)
        return (time.perf_counter() - t0) * 1e3

    def _run_m13():
        t0 = time.perf_counter()
        nb.scc_factor(
            J_chem, tr.diag_t, tr.sub_t, tr.sup_t, tr.pinned, inv_hg,
            plan.perm_y, plan.comp_starts, plan.comp_sizes, plan.blk_offsets, plan.single_idx,
            ws.LU_buf, ws.G_buf, ws.P_buf, ws.td_d, ws.td_l, ws.td_u, ws.Lo_blk, ws.Up_blk)
        nb.res_fill_Dz(J_chem, res.res_idx, res.eps, res.den, tr.L_face, res.Wsum, inv_hg, ws.Dz_res)
        nb.schur_factor_sparse_c(
            J_chem, tr.pinned, plan.perm_y, plan.comp_starts, plan.comp_sizes, plan.blk_offsets,
            plan.single_idx, plan.up_comp_starts, plan.up_row_local, plan.up_col_perm,
            plan.up_row_orig, plan.up_col_orig, ws.LU_buf, ws.G_buf, ws.P_buf, ws.td_d,
            ws.td_l, ws.td_u, ws.Lo_blk, ws.W_perm, ws.B_res, res.res_idx, ws.C_node0, ws.C_diag,
            ws.Dz_res, ws.Sc_res, ws.scpiv_res)
        for _ in range(4):
            nb.schur_solve_sparse_c(
                J_chem, tr.pinned, plan.perm_y, plan.comp_starts, plan.comp_sizes, plan.blk_offsets,
                plan.single_idx, plan.up_comp_starts, plan.up_row_local, plan.up_col_perm,
                plan.up_row_orig, plan.up_col_orig, ws.LU_buf, ws.G_buf, ws.P_buf, ws.td_d,
                ws.td_l, ws.td_u, ws.Lo_blk, ws.x_perm, res.res_idx, ws.C_node0, ws.C_diag,
                ws.W_perm, ws.Sc_res, ws.scpiv_res, rhs, rhs_z, x_out, ws.z_out)
        return (time.perf_counter() - t0) * 1e3

    _run_m0()
    _run_m13()
    relres = _bordered_relres(tr, J_chem, inv_hg, res, ws, rhs, rhs_z, x_out, ws.z_out)
    t_m0 = min(_run_m0() for _ in range(repeats))
    t_m13 = min(_run_m13() for _ in range(repeats))
    return {
        "m": res.m,
        "unpinned_node0": int(np.count_nonzero(~tr.pinned[:, 0])),
        "m0_ms": t_m0,
        "m13_ms": t_m13,
        "border_ms": t_m13 - t_m0,
        "relres": relres,
    }


def _bordered_relres(tr, J_chem, inv_hg, res, ws, rhs, rhs_z, x_out, z_out):
    """Compute exact relative residual ||[A B; C Dz][x_free; z] - [rhs; rhs_z]|| / ||[rhs; rhs_z]||."""
    x_free = x_out.copy()
    x_free[0, res.res_idx] = 0.0
    ax = inv_hg * x_free
    ax -= np.einsum("nij,nj->ni", J_chem, x_free)
    ax -= tr.diag_t.T * x_free
    ax[1:] -= tr.sub_t.T * x_free[:-1]
    ax[:-1] -= tr.sup_t.T * x_free[1:]
    ax[tr.pinned.T] = inv_hg * x_free[tr.pinned.T]
    r_x = ax + np.einsum("nsk,k->ns", ws.B_res, z_out) - rhs
    cx = ws.C_node0 @ x_free[0]
    for k, s in enumerate(res.res_idx):
        cx[k] += float(ws.C_diag[k, 1:] @ x_free[1:, s])
    r_z = cx + ws.Dz_res @ z_out - rhs_z
    num = float(np.hypot(np.linalg.norm(r_x[:, tr.active_idx]), np.linalg.norm(r_z)))
    den = float(np.hypot(np.linalg.norm(rhs[:, tr.active_idx]), np.linalg.norm(rhs_z)))
    return num / max(den, 1e-30)


def check_two_process_cache(dump_dir, reservoir_h):
    """Verify 0 compiles in process 2 using the current NUMBA_CACHE_DIR."""
    code = (
        "import json, sys; sys.path.insert(0, 'benchmarks'); "
        "import benchmark_monolithic_reservoir as b; "
        f"man, p2, _ = b.load_dump({dump_dir!r}); "
        f"col, dt = b.build_d48_column(man, p2, 256, backend='compiled', reservoir_h={reservoir_h!r}); "
        "rep = col.step(dt); "
        "print(json.dumps({'recompiles': rep.monolithic_solver_stats.recompiles, "
        "'attempts': rep.monolithic_solver_stats.attempts}))"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    return json.loads(out.strip())


def _load_baseline_dirichlet(path):
    with open(path) as f:
        data = json.load(f)
    if "dirichlet_g0" in data:
        return float(data["dirichlet_g0"]["warm_mean_s"])
    return float(data["warm_mean_s"])


def evaluate_g0_gates(result, baseline_dirichlet_s=None):
    """Evaluate Spec Section 10.4 G0 gates and return per-gate PASS/FAIL summary."""
    res = result["reservoir_g0"]
    la = result["la"]
    d_cur = result["dirichlet_g0"]
    cl_ok = (
        max(res["max_sed_closure"], res["max_res_closure"],
            res["max_comb_closure"], res["max_cons_closure"]) <= 1e-12
        and res["max_elem_closure"] <= 1e-10
    )
    gates = {
        "reservoir_warm_mean_le_0.080": res["warm_mean_s"] <= 0.080,
        "border_la_le_0.70_ms": la["border_ms"] <= 0.70,
        "border_la_relres_le_1e-13": la["relres"] <= 1e-13,
        "zero_warm_recompiles": res["recompiles"] == 0 and d_cur["recompiles"] == 0,
        "signatures_constant": (
            res["sig_start"] == res["sig_end"] and d_cur["sig_start"] == d_cur["sig_end"]
        ),
        "closures_pass": cl_ok,
    }
    if baseline_dirichlet_s is not None:
        ratio = d_cur["warm_mean_s"] / baseline_dirichlet_s
        result["dirichlet_vs_baseline_ratio"] = ratio
        gates["dirichlet_ratio_le_1.03x"] = ratio <= 1.03
    if "proc2" in result:
        gates["proc2_zero_recompiles"] = result["proc2"]["recompiles"] == 0
    return {k: ("PASS" if v else "FAIL") for k, v in gates.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default=os.environ.get("PML_D48_DUMP"))
    ap.add_argument("--reservoir", type=float, default=377.89)
    ap.add_argument("--days", default="0,63,99,256,279")
    ap.add_argument("--baseline-json", default=None)
    ap.add_argument("--two-proc", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if not args.dump:
        ap.error("Provide --dump PATH or set PML_D48_DUMP to the D-48 scenario dump directory")
    days = [int(d) for d in args.days.split(",") if d.strip()]
    man, p2, sc = load_dump(args.dump)
    result = {
        "la": bench_border_la(man, p2, reservoir_h=args.reservoir),
        "dirichlet_g0": run_g0_chains(man, p2, sc, days, reservoir_h=None),
        "reservoir_g0": run_g0_chains(man, p2, sc, days, reservoir_h=args.reservoir),
    }
    if args.two_proc:
        result["proc2"] = check_two_process_cache(args.dump, args.reservoir)
    baseline_s = _load_baseline_dirichlet(args.baseline_json) if args.baseline_json else None
    result["gates"] = evaluate_g0_gates(result, baseline_s)
    result["overall"] = "PASS" if all(v == "PASS" for v in result["gates"].values()) else "FAIL"
    text = json.dumps(result, indent=2)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
    print(text)


if __name__ == "__main__":
    main()
