"""Provable lower bounds on total flow time for the offline-oracle device model."""

from dataclasses import dataclass
from fractions import Fraction
from heapq import heappop, heappush
from math import floor, isfinite

from .config import DEFAULT_SOLVE_S, Profile, TICKS_PER_SECOND
from .engine import Arrival
from .timing import Timing

# Projecting real replay intervals to this grid rounds endpoints down. A
# positive-length grid cell in a projected interval overlaps the original
# interval immediately before the right edge of that cell.
BOUND_TICK_NS = TICKS_PER_SECOND // 10


@dataclass(frozen=True)
class RoundWork:
    inference_ns: int
    prefill_work_ns: Fraction
    decode_work_ns: Fraction
    kv_bytes: int
    tool_ns: int
    tool_bytes: int


@dataclass(frozen=True)
class Bound:
    lower_ns: int
    analytic_ns: int
    memory_ns: int | None
    status: str


def workload(profile: Profile, arrivals: tuple[Arrival, ...]) -> tuple[tuple[RoundWork, ...], ...]:
    timing = Timing(profile)
    # Prefill and decode may overlap. Bound their work on separate relaxed
    # servers, each of which has unit capacity in every real replay interval.
    prefill_token = Fraction(timing.dense_ns_per_token) * (1 - Fraction(1, 2**50))
    decode_steps = tuple(timing.decode_band(size)[0] for size in range(1, profile.max_batch + 1))
    decode_step = min(decode_steps)
    decode_token = min(Fraction(step, size) for size, step in enumerate(decode_steps, 1))
    if profile.max_batch > 1:
        mixed_step = timing.prefill_ns(((0, 1),))
        decode_step = min(decode_step, mixed_step)
        decode_token = min(decode_token, Fraction(mixed_step, profile.max_batch - 1))
    jobs = []
    for arrival in arrivals:
        rounds = []
        for i, round_ in enumerate(arrival.trace.rounds):
            reused = timing.reusable_prefix(round_) if i else 0
            prefill = (round_.prompt - reused) * prefill_token
            decode = timing.decode_steps(round_)
            rounds.append(RoundWork(
                floor(prefill) + decode * decode_step,
                prefill, decode * decode_token,
                timing.peak_kv_bytes(round_),
                round_.tool_ns, arrival.trace.tool_peak,
            ))
        jobs.append(tuple(rounds))
    return tuple(jobs)


def srpt_flow_ns(work: list[tuple[int, int]]) -> int:
    """Total flow on a free-preemption unit-speed server."""
    pending: list[tuple[int, int]] = []
    now = flow = 0
    for release, service in sorted(work):
        while pending and now < release:
            left, arrived = heappop(pending)
            elapsed = min(left, release - now)
            now += elapsed
            if elapsed == left:
                flow += now - arrived
            else:
                heappush(pending, (left - elapsed, arrived))
        now = release
        if service:
            heappush(pending, (service, release))
    while pending:
        left, arrived = heappop(pending)
        now += left
        flow += now - arrived
    return flow


def gpu_work(rounds: tuple[RoundWork, ...], kind: str) -> Fraction:
    return sum((getattr(round_, f"{kind}_work_ns") for round_ in rounds), start=Fraction(0))


def analytic_bound(arrivals: tuple[Arrival, ...], work: tuple[tuple[RoundWork, ...], ...]) -> int:
    chain = sum(item.inference_ns + item.tool_ns for rounds in work for item in rounds)
    # All mandatory tokens complete by the start of the last round's tool, if
    # present, so its window remains an additive tail even in the GPU relaxation.
    gpu = max(srpt_flow_ns([(arrival.at_ns, floor(gpu_work(rounds, kind)))
                            for arrival, rounds in zip(arrivals, work)])
              for kind in ("prefill", "decode"))
    return max(chain, gpu + sum(rounds[-1].tool_ns for rounds in work))


def require_cp_sat():
    try:
        from ortools.sat.python import cp_model
    except ImportError as error:
        raise ValueError('CP-SAT requires requirements-oracle.txt; alternatively set oracle.bound="analytic"') from error
    return cp_model


def lower_bound(
    profile: Profile, arrivals: tuple[Arrival, ...], feasible_ns: int | None, *,
    method: str = "analytic", solve_s: float = DEFAULT_SOLVE_S,
) -> Bound:
    if method not in ("analytic", "cp-sat") or not isfinite(solve_s) or solve_s <= 0:
        raise ValueError("oracle bound requires a supported method and a finite positive solve time")
    work = workload(profile, arrivals)
    analytic = analytic_bound(arrivals, work)
    if feasible_ns is not None and analytic > feasible_ns:
        raise RuntimeError(f"analytic lower bound {analytic} exceeds replay {feasible_ns}")
    if method == "analytic" or feasible_ns is None:
        status = "analytic" if method == "analytic" else "no_complete_replay"
        return Bound(analytic, analytic, None, status)

    cp_model = require_cp_sat()
    unit = BOUND_TICK_NS
    horizon = (feasible_ns + max(arrival.at_ns for arrival in arrivals)) // unit
    if len(arrivals) * horizon >= 2**53:
        return Bound(analytic, analytic, None, "rounding_range_limit")

    model = cp_model.CpModel()
    intervals, demands, completions = [], [], []
    first_starts, last_ends = [], []
    for arrival, rounds in zip(arrivals, work):
        previous_end = arrival.at_ns // unit
        for i, round_ in enumerate(rounds):
            tag = f"{arrival.job_id}_{i}"
            start = model.new_int_var(0, horizon, f"kv_start_{tag}")
            end = model.new_int_var(0, horizon, f"kv_end_{tag}")
            length = model.new_int_var(round_.inference_ns // unit, horizon, f"kv_length_{tag}")
            model.add(start >= previous_end)
            intervals.append(model.new_interval_var(start, length, end, f"kv_{tag}"))
            demands.append(round_.kv_bytes)
            if i == 0:
                first_starts.append(start)
            previous_end = end
            tool_length = round_.tool_ns // unit
            if tool_length:
                tool_start = model.new_int_var(0, horizon, f"tool_start_{tag}")
                model.add(tool_start >= end)
                intervals.append(model.new_fixed_size_interval_var(tool_start, tool_length, f"tool_{tag}"))
                demands.append(round_.tool_bytes)
                previous_end = tool_start + tool_length
        last_ends.append(end)
        complete = model.new_int_var(0, horizon, f"complete_{arrival.job_id}")
        model.add(complete >= previous_end)
        for kind in ("prefill", "decode"):
            model.add(end - first_starts[-1] >= floor(gpu_work(rounds, kind) / unit))
        completions.append(complete)

    if len(arrivals) > 1:
        first = model.new_int_var(0, horizon, "first_inference")
        last = model.new_int_var(0, horizon, "last_inference")
        model.add_min_equality(first, first_starts)
        model.add_max_equality(last, last_ends)
        for kind in ("prefill", "decode"):
            model.add(last - first >= floor(sum(gpu_work(rounds, kind) for rounds in work) / unit))

    model.add_cumulative(intervals, demands, profile.capacity)
    arrival_sum = sum(arrival.at_ns for arrival in arrivals)
    objective = sum(completions)
    # Every mapped completion loses at most one grid unit in the projection.
    projected = analytic + arrival_sum - len(arrivals) * (unit - 1)
    model.add(objective >= -(-projected // unit))
    model.minimize(objective)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.max_time_in_seconds = solve_s
    status = solver.solve(model)
    if status in (cp_model.MODEL_INVALID, cp_model.INFEASIBLE):
        raise RuntimeError(f"oracle bound model rejected a replayable workload: {solver.status_name(status)}")
    memory = max(0, floor(solver.best_objective_bound) * unit - arrival_sum)
    if memory > feasible_ns:
        raise RuntimeError(f"CP-SAT lower bound {memory} exceeds replay {feasible_ns}")
    return Bound(max(analytic, memory), analytic, memory, solver.status_name(status).lower())
