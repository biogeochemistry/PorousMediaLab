"""Paired step-cost comparison on the public Vansjo stress fixture."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import struct
import subprocess
import sys
import time


BASE_SHA = "44d94f73e66f403ff420cd8a1d8832c1273c5186"
HEAD_SHA = "54ae84c74419438e61a1b2b2d7f1ca1fc2758f6e"
# Switch to verdict in a separate, mode-only commit after the pilot passes.
MODE = "pilot"
BLOCKS = 12
CHAINS = 20
STEPS = 10
LIMIT = 1.03
TOPS = ("fixed", "reservoir")
ORDERS = (("base", "target", "target", "base"), ("target", "base", "base", "target"))
THREAD_ENV = dict.fromkeys((
    "BLIS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "NUMEXPR_MAX_THREADS",
    "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
), "1")


def build_case(top):
    from benchmarks.fixtures import vansjo_stress as fixture
    from porousmedialab import Column, Reservoir

    class ImplicitVansjo(Column):
        """Use DIC as the total for generated carbonate species."""

        def add_species(self, *args, **kwargs):
            if kwargs.get("name") in ("HCO3", "CO3"):
                return None
            return super().add_species(*args, **kwargs)

        def add_acid(self, species, pKa, charge=0, *, total=None):
            return super().add_acid(("CO2aq", "HCO3", "CO3"), pKa, total="DIC")

        def add_ion(self, name, charge, *, read_only=False):
            if name == "Bg" and not read_only:
                return self.add_background_charge("Bg")
            return super().add_ion(name, charge, read_only=True)

    model = fixture.MODEL
    original = {key: model[key] for key in ("rates", "dcdt")}
    model.update({
        key: {name: expr.replace("(DIC + HCO3 + CO3)", "(DIC)") for name, expr in table.items()}
        for key, table in original.items()
    })
    try:
        column = fixture.build(
            200, ode_method="batched_stiff", column_class=ImplicitVansjo, streaming=True,
            coupling="monolithic", ph_coupling="implicit", reaction_threads=1,
            negative_policy="clip", reaction_backend="compiled",
        )
    finally:
        model.update(original)
    if top == "reservoir":
        for name in model["aqueous"]:
            if name != "Bg":
                initial = float(column.species[name]["concentration"][0, 0])
                column.set_boundary(name, top=Reservoir(377.89, conc=initial, source=0.0))
    return column, fixture.DT


def end_state(column):
    digest = hashlib.sha256()
    for name, values in sorted(column.profiles.items()):
        digest.update(name.encode() + b"\0")
        digest.update(values.tobytes())
        species = column.species.get(name, {})
        if species.get("bc_top_type") == "reservoir":
            digest.update(struct.pack("!d", species["bc_top_value"]))
    return digest.hexdigest()


def worker(checkout, top, warm):
    sys.path.insert(0, str(checkout))
    from numba.core import event

    total_ns = 0
    recompiles = 0
    attempts = []
    end_states = []
    with event.install_recorder("numba:compile") as compilation:
        for _ in range(1 if warm else CHAINS):
            column, dt = build_case(top)
            chain_attempts = []
            for step in range(STEPS):
                if warm or step == 0:
                    report = column.step(dt)
                else:
                    start = time.perf_counter_ns()
                    report = column.step(dt)
                    total_ns += time.perf_counter_ns() - start
                stats = report.monolithic_solver_stats
                if stats.backend != "compiled":
                    raise RuntimeError("The benchmark requires the compiled backend")
                recompiles += stats.recompiles
                chain_attempts.append(stats.attempts)
            attempts.append(chain_attempts)
            end_states.append(end_state(column))
    return dict(step_ns=total_ns, attempts=attempts, end_states=end_states,
                recompiles=recompiles, jit_events=len(compilation.buffer))


def run_worker(checkout, cache, top, *, warm=False):
    env = {
        **os.environ, **THREAD_ENV, "NUMBA_CACHE_DIR": str(cache),
        "PYTHONHASHSEED": "0", "MPLBACKEND": "Agg",
    }
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--worker",
         str(checkout), top, "warm" if warm else "measure"],
        cwd=checkout, env=env, capture_output=True, text=True, check=False,
    )
    if result.returncode:
        return {"error": f"worker exit {result.returncode}"}
    try:
        return json.loads(result.stdout.splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return {"error": "missing worker data"}


def upper_bound(log_ratios):
    from scipy.stats import t

    count = len(log_ratios)
    margin = t.ppf(0.95, count - 1) * statistics.stdev(log_ratios) / math.sqrt(count)
    return math.exp(statistics.mean(log_ratios) + margin)


def assess(blocks, mode):
    if len(blocks) != BLOCKS or any(len(block) != 4 for block in blocks):
        return "INVALID", "incomplete blocks"
    reference = blocks[0][0]
    for block in blocks:
        for sample in block:
            if "error" in sample:
                return "INVALID", sample["error"]
            if sample["recompiles"] or sample["jit_events"]:
                return "INVALID", "compilation after cache warmup"
            if sample["attempts"] != reference["attempts"]:
                return "INVALID", "attempts differ"
            if sample["end_states"] != reference["end_states"]:
                return "INVALID", "end states differ"
            if sample["step_ns"] <= 0:
                return "INVALID", "missing step times"

    log_ratios = []
    for block in blocks:
        base_ns = sum(sample["step_ns"] for sample in block if sample["side"] == "base")
        target_ns = sum(sample["step_ns"] for sample in block if sample["side"] == "target")
        log_ratios.append(math.log(target_ns / base_ns))
    forward = upper_bound(log_ratios)
    detail = f"target/base upper 95% bound={forward:.9f}"
    if mode == "pilot":
        reverse = upper_bound([-ratio for ratio in log_ratios])
        detail += f", base/target upper 95% bound={reverse:.9f}"
        return ("PASS" if max(forward, reverse) <= LIMIT else "INVALID"), detail
    return ("PASS" if forward <= LIMIT else "NOT PASSED"), detail


def self_test():
    def blocks(target_ns, *, mismatch=False, recompile=False):
        return [
            [
                dict(side=side, step_ns=100 if side == "base" else target_ns,
                     attempts=[[2 if mismatch and side == "target" else 1]],
                     end_states=["same"], recompiles=0,
                     jit_events=int(recompile and side == "target"))
                for side in ORDERS[index % 2]
            ]
            for index in range(BLOCKS)
        ]

    cases = (
        ("no slowdown", 100, False, False, "verdict", "PASS"),
        ("5% slowdown", 105, False, False, "verdict", "NOT PASSED"),
        ("mismatched attempts", 100, True, False, "verdict", "INVALID"),
        ("compilation", 100, False, True, "verdict", "INVALID"),
        ("balanced pilot", 100, False, False, "pilot", "PASS"),
        ("pilot reverse bound", 95, False, False, "pilot", "INVALID"),
    )
    for name, target_ns, mismatch, recompile, mode, expected in cases:
        actual, _ = assess(blocks(target_ns, mismatch=mismatch, recompile=recompile), mode)
        if actual != expected:
            raise AssertionError(f"{name}: expected {expected}, got {actual}")
        print(f"{name}: {actual}")
    # Nonzero variance exercises the one-sided t margin and the sample SD.
    ratios = [math.log(1.02), math.log(0.98)] * (BLOCKS // 2)
    if not math.isclose(upper_bound(ratios), 1.0106877070, rel_tol=1e-8):
        raise AssertionError("incorrect t upper bound for a variable sample")
    print("nonzero sample variance: PASS")


def resolved_sha(checkout):
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=checkout, text=True,
    ).strip()


def compare(base, target, artifact):
    checkouts = {"base": base.resolve(), "target": target.resolve()}
    shas = {side: resolved_sha(checkout) for side, checkout in checkouts.items()}
    for side, sha in shas.items():
        print(f"{side}: {sha}", flush=True)
    if shas != {"base": BASE_SHA, "target": selected_sha("target")}:
        raise SystemExit("INVALID: unexpected checkout SHA")
    print(f"{MODE}: Vansjo, compiled, one thread, clip only", flush=True)

    artifact.mkdir()
    caches = {side: artifact.resolve() / f"numba-{side}" for side in shas}
    for cache in caches.values():
        cache.mkdir()
    raw = {"mode": MODE, "shas": shas, "tops": {}}
    raw_path = artifact / "blocks.json"

    def save():
        raw_path.write_text(json.dumps(raw, indent=2) + "\n")

    save()
    warmup_errors = {top: [] for top in TOPS}
    for top in TOPS:
        for side, checkout in checkouts.items():
            warmed = run_worker(checkout, caches[side], top, warm=True)
            if "error" in warmed:
                warmup_errors[top].append(warmed["error"])

    passed = True
    for top in TOPS:
        blocks = []
        top_result = {"blocks": blocks}
        raw["tops"][top] = top_result
        save()
        if warmup_errors[top]:
            status, detail = "INVALID", "cache warmup: " + ", ".join(warmup_errors[top])
        else:
            for index in range(BLOCKS):
                block = []
                blocks.append(block)
                for side in ORDERS[index % 2]:
                    sample = run_worker(checkouts[side], caches[side], top)
                    block.append({"side": side, **sample})
                    save()
                print(f"{top}: block {index + 1}/{BLOCKS} complete", flush=True)
            status, detail = assess(blocks, MODE)
        top_result.update(status=status, detail=detail)
        save()
        print(f"{top}: {status} ({detail})", flush=True)
        passed = passed and status == "PASS"
    return 0 if passed else 1


def selected_sha(role):
    if MODE not in ("pilot", "verdict"):
        raise SystemExit("Unknown benchmark mode")
    return HEAD_SHA if MODE == "verdict" and role == "target" else BASE_SHA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--self-test", action="store_true")
    operation.add_argument("--mode", action="store_true")
    operation.add_argument("--ref", choices=("base", "target"))
    operation.add_argument("--compare", nargs=3, type=Path, metavar=("BASE", "TARGET", "ARTIFACT"))
    operation.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.mode:
        selected_sha("base")  # Validate the committed mode.
        print(MODE)
    elif args.ref:
        print(selected_sha(args.ref))
    elif args.compare:
        return compare(*args.compare)
    else:
        checkout, top, phase = args.worker
        try:
            print(json.dumps(worker(Path(checkout), top, phase == "warm")))
        except Exception as exc:
            # Do not publish exception messages or tracebacks from a worker.
            print(json.dumps({"error": type(exc).__name__}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
