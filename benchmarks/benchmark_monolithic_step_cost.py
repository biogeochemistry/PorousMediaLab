"""Paired monolithic step-cost comparison on the public Vansjo stress fixture."""

import argparse
from contextlib import redirect_stderr
import hashlib
import io
import json
import math
import os
from pathlib import Path
import statistics
import struct
import subprocess
import sys
import time


BASE_SHA = "ff200868cc9a0c3eef0eae3497acc88050803e74"
HEAD_SHA = "bac5b8d95535aedc9b1e0ecb506b49b52f496028"
BLOCKS = 12
CHAINS = 20
STEPS = 10
ATTEMPT_TIME_LIMIT = 1.10
TOTAL_TIME_LIMIT = 1.15
TOPS = ("fixed", "reservoir")
WORK_COUNTERS = (
    "attempts", "accepted_steps", "rejected_steps", "positivity_rejected",
    "newton_iterations", "rhs_evals", "jac_evals", "lu_factorizations",
    "linear_solves", "ph_root_failures",
)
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
    work = []
    end_states = []
    with event.install_recorder("numba:compile") as compilation:
        for _ in range(1 if warm else CHAINS):
            column, dt = build_case(top)
            chain_work = []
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
                chain_work.append({name: getattr(stats, name) for name in WORK_COUNTERS})
            work.append(chain_work)
            end_states.append(end_state(column))
    return dict(step_ns=total_ns, work=work, end_states=end_states,
                recompiles=recompiles, jit_events=len(compilation.buffer))


def exception_fields(exc):
    frame = exc.__traceback__
    while frame.tb_next is not None:
        frame = frame.tb_next
    return {
        "class": type(exc).__name__,
        "file": Path(frame.tb_frame.f_code.co_filename).name,
        "line": frame.tb_lineno,
    }


def worker_result(result):
    try:
        sample = json.loads(result.stdout.splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        sample = None
    if result.returncode:
        error = f"worker exit {result.returncode}"
    elif isinstance(sample, dict) and {
        "step_ns", "work", "end_states", "recompiles", "jit_events",
    } <= sample.keys():
        return sample
    else:
        error = "missing worker data"

    fields = sample.get("failure") if isinstance(sample, dict) else None
    fields = fields if isinstance(fields, dict) else {}
    exception = fields.get("class", "")
    filename = fields.get("file", "")
    line = fields.get("line", 0)
    if not (isinstance(exception, str) and exception.isascii() and exception.isidentifier()):
        exception = "unknown"
    if not (isinstance(filename, str) and filename.endswith(".py")
            and filename[:-3].isascii() and filename[:-3].isidentifier()):
        filename = "unknown"
    if type(line) is not int or line < 1:
        line = 0
    print(f"worker failure | class={exception} exit={result.returncode} file={filename} line={line}",
          file=sys.stderr, flush=True)
    return {"error": error}


def run_worker(checkout, cache, top, *, warm=False):
    env = {
        **os.environ, **THREAD_ENV, "NUMBA_CACHE_DIR": str(cache),
        "PYTHONHASHSEED": "0", "MPLBACKEND": "Agg",
    }
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--worker",
         str(checkout), top, "warm" if warm else "measure"],
        cwd=checkout, env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, check=False,
    )
    return worker_result(result)


def upper_bound(log_ratios):
    from scipy.stats import t

    count = len(log_ratios)
    margin = t.ppf(0.95, count - 1) * statistics.stdev(log_ratios) / math.sqrt(count)
    return math.exp(statistics.mean(log_ratios) + margin)


def timed_attempts(sample):
    return sum(step["attempts"] for chain in sample["work"] for step in chain[1:])


def total_attempts(sample):
    return sum(step["attempts"] for chain in sample["work"] for step in chain)


def assess(blocks):
    if len(blocks) != BLOCKS or any(len(block) != 4 for block in blocks):
        return "INVALID", "incomplete blocks", {}
    reference = blocks[0][0]
    for block in blocks:
        for sample in block:
            if "error" in sample:
                return "INVALID", sample["error"], {}
            if sample["recompiles"] or sample["jit_events"]:
                return "INVALID", "compilation after cache warmup", {}
            if sample["work"] != reference["work"]:
                return "INVALID", "per-step solver work differs", {}
            if sample["end_states"] != reference["end_states"]:
                return "INVALID", "end states differ", {}
            if sample["step_ns"] <= 0:
                return "INVALID", "missing step times", {}

    log_ratios = []
    block_ratios = []
    total_base_ns = 0
    total_target_ns = 0
    base_timed_att = 0
    target_timed_att = 0
    for block in blocks:
        base_ns = sum(sample["step_ns"] for sample in block if sample["side"] == "base")
        target_ns = sum(sample["step_ns"] for sample in block if sample["side"] == "target")
        b_att = sum(timed_attempts(sample) for sample in block if sample["side"] == "base")
        t_att = sum(timed_attempts(sample) for sample in block if sample["side"] == "target")
        if b_att <= 0 or t_att != b_att:
            return "INVALID", "timed attempts differ", {}
        total_base_ns += base_ns
        total_target_ns += target_ns
        base_timed_att += b_att
        target_timed_att += t_att
        ratio = (target_ns / t_att) / (base_ns / b_att)
        block_ratios.append(ratio)
        log_ratios.append(math.log(ratio))

    forward = upper_bound(log_ratios)
    geomean = math.exp(statistics.mean(log_ratios))
    median_ratio = statistics.median(block_ratios)
    total_ratio = total_target_ns / total_base_ns
    chain_all_attempts = sum(step["attempts"] for step in reference["work"][0])
    chain_timed_attempts = sum(step["attempts"] for step in reference["work"][0][1:])
    summary = {
        "equal_work": True,
        "equal_end_states": True,
        "equal_attempts": base_timed_att == target_timed_att,
        "attempts_per_chain_all_steps": chain_all_attempts,
        "attempts_per_chain_timed_steps": chain_timed_attempts,
        "total_timed_attempts_per_side": base_timed_att,
        "total_base_s": total_base_ns / 1e9,
        "total_target_s": total_target_ns / 1e9,
        "total_time_ratio": total_ratio,
        "time_per_attempt_median": median_ratio,
        "time_per_attempt_geomean": geomean,
        "time_per_attempt_upper_95": forward,
        "block_ratios": block_ratios,
    }
    detail = (
        f"time/attempt upper 95%={forward:.9f} (limit {ATTEMPT_TIME_LIMIT}), "
        f"median={median_ratio:.9f}, total={total_ratio:.9f} (limit {TOTAL_TIME_LIMIT})"
    )
    passed = forward <= ATTEMPT_TIME_LIMIT and total_ratio <= TOTAL_TIME_LIMIT
    return ("PASS" if passed else "NOT PASSED"), detail, summary


def self_test():
    work = dict.fromkeys(WORK_COUNTERS, 0)
    work.update(attempts=3, accepted_steps=2, rejected_steps=1, rhs_evals=9,
                jac_evals=3, lu_factorizations=3, linear_solves=9)

    def blocks(target_ns, *, work_changes=None, recompile=False):
        target_work = {**work, **(work_changes or {})}
        return [
            [
                dict(side=side, step_ns=1000 if side == "base" else target,
                     work=[[work, work if side == "base" else target_work]],
                     end_states=["same"], recompiles=0,
                     jit_events=int(recompile and side == "target"))
                for side in ORDERS[index % 2]
            ]
            for index, target in enumerate(target_ns)
        ]

    cases = (
        ("no slowdown", blocks([1000] * BLOCKS), "PASS"),
        ("5% slowdown", blocks([1050] * BLOCKS), "PASS"),
        ("12% slowdown", blocks([1120] * BLOCKS), "NOT PASSED"),
        ("mismatched attempts", blocks([1000] * BLOCKS, work_changes={"attempts": 4}), "INVALID"),
        ("same attempts, different accepted and rejected steps",
         blocks([1000] * BLOCKS, work_changes={"accepted_steps": 1, "rejected_steps": 2}),
         "INVALID"),
        ("compilation", blocks([1000] * BLOCKS, recompile=True), "INVALID"),
    )
    for name, samples, expected in cases:
        actual, _, _ = assess(samples)
        if actual != expected:
            raise AssertionError(f"{name}: expected {expected}, got {actual}")
        print(f"{name}: {actual}")
    for counter in ("rejected_steps", "rhs_evals", "jac_evals", "lu_factorizations", "linear_solves"):
        samples = blocks([1000] * BLOCKS, work_changes={counter: work[counter] + 1})
        actual, detail, _ = assess(samples)
        if (actual, detail) != ("INVALID", "per-step solver work differs"):
            raise AssertionError(f"{counter}: unequal work was not rejected")
        print(f"same attempts, different {counter}: {actual}")

    actual, detail, summary = assess(blocks([940, 1057] * (BLOCKS // 2)))
    if actual != "PASS" or abs(summary["time_per_attempt_upper_95"] - 1.028951343) > 1e-8:
        raise AssertionError(f"variable block ratios: got {actual} ({detail})")
    print(f"variable block ratios: {actual} ({detail})")
    check_worker_failures()


def check_worker_failures():
    filename = "/example/quoted folder/solver.py"
    host = "worker-host.example"
    private_text = f'File "{filename}" on {host}'
    try:
        exec(compile("raise RuntimeError(secret)", filename, "exec"), {"secret": private_text})
    except RuntimeError as exc:
        encoded = json.dumps({"failure": exception_fields(exc)})

    cases = (
        (1, private_text + "\n" + encoded, "worker exit 1",
         "worker failure | class=RuntimeError exit=1 file=solver.py line=1\n"),
        (0, private_text, "missing worker data",
         "worker failure | class=unknown exit=0 file=unknown line=0\n"),
    )
    for code, stdout, error, expected in cases:
        result = subprocess.CompletedProcess([], code, stdout, private_text)
        log = io.StringIO()
        with redirect_stderr(log):
            sample = worker_result(result)
        if sample != {"error": error} or log.getvalue() != expected:
            raise AssertionError(f"{error}: expected fixed diagnostic fields only")
        if any(secret in log.getvalue() + encoded for secret in (filename, host)):
            raise AssertionError(f"{error}: leaked a path or hostname")
        print(f"{error}: fixed-field diagnostic PASS")


def resolved_sha(checkout):
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=checkout, text=True,
    ).strip()


def compare(base, target, artifact, tops):
    checkouts = {"base": base.resolve(), "target": target.resolve()}
    shas = {side: resolved_sha(checkout) for side, checkout in checkouts.items()}
    for side, sha in shas.items():
        print(f"{side}: {sha}", flush=True)
    if shas != {"base": BASE_SHA, "target": HEAD_SHA}:
        raise SystemExit("INVALID: unexpected checkout SHA")
    print(f"Vansjo monolithic step cost, compiled, one thread, clip only, tops={tops}", flush=True)

    artifact.mkdir(parents=True, exist_ok=True)
    caches = {side: artifact.resolve() / f"numba-{side}" for side in shas}
    for cache in caches.values():
        cache.mkdir(exist_ok=True)
    raw = {"shas": shas, "limits": {"attempt_time": ATTEMPT_TIME_LIMIT, "total_time": TOTAL_TIME_LIMIT}, "tops": {}}
    raw_path = artifact / "blocks.json"

    def save():
        raw_path.write_text(json.dumps(raw, indent=2) + "\n")

    save()
    warmup_errors = {top: [] for top in tops}
    for top in tops:
        for side, checkout in checkouts.items():
            warmed = run_worker(checkout, caches[side], top, warm=True)
            if "error" in warmed:
                warmup_errors[top].append(warmed["error"])

    passed = True
    for top in tops:
        blocks = []
        top_result = {"blocks": blocks}
        raw["tops"][top] = top_result
        save()
        if warmup_errors[top]:
            status, detail, summary = "INVALID", "cache warmup: " + ", ".join(warmup_errors[top]), {}
        else:
            for index in range(BLOCKS):
                block = []
                blocks.append(block)
                for side in ORDERS[index % 2]:
                    sample = run_worker(checkouts[side], caches[side], top)
                    block.append({"side": side, **sample})
                    save()
                print(f"{top}: block {index + 1}/{BLOCKS} complete", flush=True)
            status, detail, summary = assess(blocks)
        top_result.update(status=status, detail=detail, summary=summary)
        save()
        print(f"{top}: {status} ({detail})", flush=True)
        print(f"{top} summary: {json.dumps(summary)}", flush=True)
        passed = passed and status == "PASS"
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top", choices=TOPS, action="append", help="Restrict comparison to selected top(s)")
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--self-test", action="store_true")
    operation.add_argument("--ref", choices=("base", "target"))
    operation.add_argument("--compare", nargs=3, type=Path, metavar=("BASE", "TARGET", "ARTIFACT"))
    operation.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.ref:
        print(BASE_SHA if args.ref == "base" else HEAD_SHA)
    elif args.compare:
        tops = tuple(args.top) if args.top else TOPS
        return compare(*args.compare, tops)
    else:
        checkout, top, phase = args.worker
        try:
            print(json.dumps(worker(Path(checkout), top, phase == "warm")))
        except Exception as exc:
            print(json.dumps({"failure": exception_fields(exc)}))
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
