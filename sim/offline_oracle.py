"""Search executable offline schedules using the device replay as the evaluator."""

from collections import deque
from dataclasses import dataclass
from math import ceil

from .config import Profile, TICKS_PER_SECOND, ticks
from .engine import (
    BUSY_SLOTS, OFFLINE_POLICIES, PROGRAM_FIFO_LIMIT, SIDES,
    Arrival, Job, Policy, Request, RunResult, Side, Simulator,
)

DEFAULT_ROLLOUTS = 512
BEAM_WIDTH = 6
EDITS_PER_LAYER = 4


@dataclass(frozen=True, order=True)
class Action:
    kind: str
    job_id: int
    turn: int
    side: str = ""
    victims: tuple[tuple[int, Side], ...] = ()
    tokens: int = 0


@dataclass(frozen=True)
class Edit:
    at_ns: int
    epoch: int
    layer: str
    action: Action


@dataclass(frozen=True)
class Recipe:
    slots: int
    shortest_first: bool = False


@dataclass(frozen=True)
class Schedule:
    recipe: Recipe
    edits: tuple[Edit, ...] = ()


BASELINE = Schedule(Recipe(PROGRAM_FIFO_LIMIT))


def completion_signature(result: RunResult) -> tuple[tuple[int, int, str], ...]:
    assert all(job.terminal_at is not None for job in result.jobs)
    return tuple((job.id, job.terminal_at, job.outcome) for job in result.jobs)


def total_flow_ns(result: RunResult) -> int | None:
    if all(job.outcome == "completed" for job in result.jobs):
        return sum(job.terminal_at - job.arrival.at_ns for job in result.jobs)
    return None


@dataclass(frozen=True)
class Forecast:
    inference: tuple[int, ...]
    remaining: tuple[int, ...]
    next_tool: tuple[int | None, ...]


def forecasts(profile: Profile, arrivals: tuple[Arrival, ...]) -> dict[int, Forecast]:
    by_trace = {}
    by_job = {}
    for arrival in arrivals:
        trace = arrival.trace
        if trace not in by_trace:
            inference = []
            for i, round_ in enumerate(trace.rounds):
                reused = int(round_.prefix * profile.prefix_fraction) if i else 0
                inference.append(
                    ceil(TICKS_PER_SECOND * (round_.prompt - reused) / profile.prefill_tps[0])
                    + ceil(TICKS_PER_SECOND * round_.output / profile.decode_tps[0])
                )
            remaining = [0] * (len(inference) + 1)
            next_tool = [None] * (len(inference) + 1)
            for i in reversed(range(len(inference))):
                round_ = trace.rounds[i]
                remaining[i] = remaining[i + 1] + inference[i] + round_.tool_ns
                next_tool[i] = i if round_.tools or round_.tool_ns else next_tool[i + 1]
            by_trace[trace] = Forecast(tuple(inference), tuple(remaining), tuple(next_tool))
        by_job[arrival.job_id] = by_trace[trace]
    return by_job


class Controller:
    def __init__(self, sim: Simulator, schedule: Schedule, future: dict[int, Forecast], *, collect: bool):
        self.sim = sim
        self.schedule = schedule
        self.future = future
        self.collect = collect
        self.prefetch = sim.policy.name == "oracle_offline"
        self.jobs = {job.id: job for job in sim.jobs}
        self.applied = 0
        self.program_delay_at = self.request_delay_at = -1
        self.visited: dict[str, int] = {}
        self.alternatives: dict[str, dict[tuple, tuple]] = {"program": {}, "request": {}, "memory": {}}
        self.prefetch_attempts: set[tuple[int, str, int]] = set()

    def progress_possible(self) -> bool:
        sim = self.sim
        return bool(sim.events or sim.prefill or sim.decode or sim.reprefill)

    def inspect(self, layer: str) -> bool:
        sim = self.sim
        if self.applied < len(self.schedule.edits):
            edit = self.schedule.edits[self.applied]
            if (edit.at_ns, edit.epoch, edit.layer) == (sim.now, sim.admission_epoch, layer):
                return True
        return self.collect and self.visited.get(layer) != sim.admission_epoch

    def choose(self, layer: str, options: list[tuple[Action, tuple]]) -> Action | None:
        sim = self.sim
        self.visited[layer] = sim.admission_epoch
        edits = self.schedule.edits
        expected = edits[self.applied] if self.applied < len(edits) else None
        selected = None
        if expected and (expected.at_ns, expected.epoch, expected.layer) == (sim.now, sim.admission_epoch, layer):
            assert any(expected.action == action for action, _ in options), expected
            selected = expected.action

        if self.collect:
            choices = self.alternatives[layer]
            for action, priority in options:
                if action == selected:
                    continue
                key = (action, self.applied)
                rank = (*priority, sim.now, sim.admission_epoch, action)
                current = choices.get(key)
                if current is None or rank < current[0]:
                    choices[key] = rank, self.applied, Edit(sim.now, sim.admission_epoch, layer, action)

        if selected is not None:
            self.applied += 1
            if sim.log is not None:
                sim.record("offline_oracle_edit", self.jobs[selected.job_id], epoch=sim.admission_epoch,
                           layer=layer, action=selected.kind, side=selected.side,
                           victims=selected.victims, for_turn=selected.turn + 1, tokens=selected.tokens)
        return selected

    def neighbors(self) -> tuple[Schedule, ...]:
        result = []
        for choices in self.alternatives.values():
            ranked = sorted(choices.values(), key=lambda candidate: candidate[0])
            best_of_kind = {}
            for candidate in ranked:
                best_of_kind.setdefault(candidate[2].action.kind, candidate)
            diverse = list(best_of_kind.values())
            for _, depth, edit in (diverse + [item for item in ranked if item not in diverse])[:EDITS_PER_LAYER]:
                result.append(Schedule(self.schedule.recipe, self.schedule.edits[:depth] + (edit,)))
        return tuple(result)

    def program(self) -> Job | None:
        sim = self.sim
        if self.program_delay_at == sim.now and self.progress_possible():
            return None
        queue = sim.program_queue
        recipe = self.schedule.recipe
        default = None
        if len(sim.active_programs) < recipe.slots:
            default = (min(queue, key=lambda job: (self.future[job.id].remaining[0], job.arrival.at_ns, job.id))
                       if recipe.shortest_first else queue[0])
        if not self.inspect("program"):
            return default
        free = sim.free_bytes()
        options = []
        for job in queue:
            if job is default:
                continue
            needed = (job.round.prompt + job.round.output) * sim.profile.kv_bytes_per_token
            if needed <= free:
                options.append((Action("start", job.id, job.turn),
                                (0, not sim.tool_active_bytes, sim.capacity - free,
                                 self.future[job.id].remaining[0])))
        if default is not None and sim.active_programs and self.progress_possible():
            options.append((Action("delay", default.id, default.turn), (1, 0, 0, default.id)))
        action = self.choose("program", options)
        if action is None:
            return default
        if action.kind == "delay":
            self.program_delay_at = sim.now
            return None
        return self.jobs[action.job_id]

    def admit(self) -> None:
        sim = self.sim
        while True:
            while sim.program_queue:
                job = self.program()
                if job is None:
                    break
                sim.start_program(job)
            active = len(sim.active_programs)
            sim.admit_requests(self.request)
            if not sim.program_queue or len(sim.active_programs) == active or self.program_delay_at == sim.now:
                break
        while self.speculate():
            if sim.events and sim.events[0][0] == sim.now:
                break

    def start_request(self, request: Request, head: Request, hit: Request | None) -> None:
        sim = self.sim
        resident = request is not head and request is hit
        sim.start_request(request, sim.target(request), bypass=resident,
                          oracle_bypass=request is not head and not resident)

    def request(self, queue: deque[Request], hit: Request | None) -> bool | None:
        sim = self.sim
        if self.request_delay_at == sim.now and self.progress_possible():
            return False
        if not self.inspect("request"):
            return None
        head = queue[0]
        if sim.target(head) > sim.capacity:
            return None
        free = sim.free_bytes()
        default = hit or head
        needed = sim.target(head) - head.job.slots[head.side].resident
        busy = head.job.slots[head.side].state in BUSY_SLOTS
        blocked = busy or needed > free
        options = []
        for request in queue:
            job, side = request.job, request.side
            slot = job.slots[side]
            target = sim.target(request)
            if slot.state in BUSY_SLOTS or target > sim.capacity:
                continue
            shortfall = target - slot.resident - free
            priority = (-job.turn, self.future[job.id].remaining[job.turn], request.order)
            if shortfall <= 0 and request is not default:
                options.append((Action("admit", job.id, job.turn, side), (0, *priority)))
            elif shortfall > 0 and blocked:
                for victims in self.victim_sets(request, shortfall, skip_lru=request is default):
                    options.append((Action("reclaim", job.id, job.turn, side, victims), (1, *priority)))
        if self.progress_possible() and (blocked or len(queue) > 1 or sim.program_queue):
            options.append((Action("wait", head.job.id, head.job.turn, head.side),
                            (2, -head.job.turn, self.future[head.job.id].remaining[head.job.turn], head.order)))
        action = self.choose("request", options)
        if action is None:
            return None
        if action.kind == "wait":
            self.request_delay_at = sim.now
            if blocked:
                sim.record_block(head, max(0, needed), free, free)
            return False
        request = next(request for request in queue if request.job.id == action.job_id and request.side == action.side)
        if action.kind == "reclaim":
            victims = [(self.jobs[job_id], side) for job_id, side in action.victims]
            sim.start_reclaim(request, sim.target(request) - request.job.slots[request.side].resident,
                              free, victims, oracle_bypass=request is not head)
        else:
            self.start_request(request, head, hit)
        return True

    def future_use(self, job: Job, side: Side) -> tuple[int | None, int]:
        forecast = self.future[job.id]
        tool_phase = job.phase in ("tool_memory_wait", "tool_execute", "tool_restore")
        if side == "kv":
            i = job.turn + tool_phase
            if i == len(forecast.inference):
                return None, 0
            return i, self.tool_remaining(job) if tool_phase else 0

        if job.phase in ("tool_memory_wait", "tool_restore"):
            return job.turn, 0
        i = forecast.next_tool[job.turn + (job.phase == "tool_execute")]
        if i is None:
            return None, 0
        if job.phase == "tool_execute":
            earlier = forecast.remaining[job.turn + 1] - forecast.remaining[i]
            return i, self.tool_remaining(job) + earlier + forecast.inference[i]
        earlier = forecast.remaining[job.turn] - forecast.remaining[i]
        eta = earlier + forecast.inference[i]
        if job.phase in ("prefill", "decode", "gpu_wait", "reprefill"):
            rates = self.sim.profile
            eta -= forecast.inference[job.turn]
            eta += (ceil(TICKS_PER_SECOND * job.prefill_left / rates.prefill_tps[0])
                    + ceil(TICKS_PER_SECOND * job.decode_left / rates.decode_tps[0]))
        return i, eta

    def tool_remaining(self, job: Job) -> int:
        if job.phase == "tool_execute":
            return max(0, job.phase_since + job.round.tool_ns - self.sim.now)
        return job.round.tool_ns

    def victim_key(self, item: tuple[Job, Side]) -> tuple:
        sim = self.sim
        job, side = item
        turn, eta = self.future_use(job, side)
        resident = job.slots[side].resident
        if turn is None:
            cost = 0
        elif side == "kv":
            tokens = int(job.arrival.trace.rounds[turn].prefix * sim.profile.prefix_fraction)
            cost = ceil(TICKS_PER_SECOND * tokens / sim.profile.prefill_tps[0])
        else:
            cost = ticks(sim.profile.tool_read_s + sim.profile.tool_restore_s)
        return (cost / resident, -eta, job.id, side)

    def victim_sets(self, request: Request, shortfall: int, *, skip_lru: bool) -> tuple:
        sim = self.sim
        lru = sim.eviction_candidates(request)
        plans = []
        for order in (lru, sorted(lru, key=self.victim_key),
                      sorted(lru, key=lambda item: -item[0].slots[item[1]].resident)):
            released = 0
            plan = []
            for job, side in order:
                plan.append((job.id, side))
                released += job.slots[side].resident
                if released >= shortfall:
                    identity = tuple(plan)
                    if identity not in plans:
                        plans.append(identity)
                    break
        return tuple(plans[1:] if skip_lru else plans)

    def speculate(self) -> bool:
        sim = self.sim
        if not sim.active_programs or not self.inspect("memory"):
            return False
        free = sim.free_bytes()
        idle_gpu = not (sim.gpu_batch or sim.reprefill or sim.prefill or sim.decode)
        queue = sim.waiting["global"]
        waiting = {(request.job.id, request.side) for request in queue}
        options = []
        for job in sim.active_programs.values():
            for side in SIDES:
                if (job.id, side) in waiting:
                    continue
                slot = job.slots[side]
                turn, eta = self.future_use(job, side)
                if slot.state == "idle" and slot.resident and slot.prefetched_for is None:
                    if turn is None or eta > 0:
                        options.append((Action("evict", job.id, job.turn, side),
                                        (1, turn is not None, free, *self.victim_key((job, side)))))
                    continue
                if (not self.prefetch or slot.state != "evicted" or turn is None or eta <= 0
                        or (job.id, side, turn) in self.prefetch_attempts):
                    continue
                if side == "tool":
                    peak = max(job.arrival.trace.tool_resident, sim.profile.restore_peak)
                    if peak <= free and job.arrival.trace.tool_peak <= sim.capacity:
                        restore = ticks(sim.profile.tool_read_s) + ticks(sim.profile.tool_restore_s)
                        delay = max(0, sim.disk_free_at - sim.now) + restore
                        options.append((Action("prefetch", job.id, turn, side),
                                        (0, -min(eta, delay), abs(eta - delay), job.id)))
                elif idle_gpu and job.phase == "tool_execute":
                    round_ = job.arrival.trace.rounds[turn]
                    tokens = int(round_.prefix * sim.profile.prefix_fraction)
                    if (0 < tokens * sim.profile.kv_bytes_per_token <= free
                            and (round_.prompt + round_.output) * sim.profile.kv_bytes_per_token <= sim.capacity):
                        delay = ceil(TICKS_PER_SECOND * tokens / sim.profile.prefill_tps[0])
                        options.append((Action("prefetch", job.id, turn, side, tokens=tokens),
                                        (0, -min(eta, delay), abs(eta - delay), job.id)))
        action = self.choose("memory", options)
        if action is None:
            return False
        job = self.jobs[action.job_id]
        if action.kind == "evict":
            sim.start_eviction(job, action.side)
        else:
            self.prefetch_attempts.add((job.id, action.side, action.turn))
            if action.side == "tool":
                sim.prefetch_tool(job, action.turn)
            else:
                sim.prefetch_kv(job, action.turn, action.tokens)
        return True


@dataclass(frozen=True)
class Candidate:
    schedule: Schedule
    signature: tuple[tuple[int, int, str], ...]
    completed: int
    flow: int | None
    neighbors: tuple[Schedule, ...]

    @property
    def score(self) -> tuple:
        return -self.completed, self.flow if self.flow is not None else 0, len(self.schedule.edits)


@dataclass(frozen=True)
class SearchResult:
    result: RunResult
    schedule: Schedule
    rollouts: int


def rollout(profile, arrivals, policy, future, schedule, *, collect, log=None):
    sim = Simulator(profile, policy, arrivals, log, measure_memory=not collect)
    controller = Controller(sim, schedule, future, collect=collect)
    result = sim.run(admission=controller.admit)
    assert controller.applied == len(schedule.edits), schedule
    return result, controller


def search_variant(
    profile: Profile, arrivals: tuple[Arrival, ...], policy: Policy, *,
    budget: int = DEFAULT_ROLLOUTS, warm_start: Schedule | None = None, log=None, replay: bool = True,
) -> SearchResult | tuple[Candidate, int]:
    if policy.name not in OFFLINE_POLICIES[1:] or budget < 1:
        raise ValueError("offline oracle search requires an oracle policy and a positive rollout budget")
    future = forecasts(profile, arrivals)
    seen: dict[Schedule, Candidate] = {}

    def evaluate(schedule):
        if schedule in seen or len(seen) >= budget:
            return
        result, controller = rollout(profile, arrivals, policy, future, schedule, collect=True)
        seen[schedule] = Candidate(
            schedule, completion_signature(result), sum(job.outcome == "completed" for job in result.jobs),
            total_flow_ns(result), controller.neighbors(),
        )

    evaluate(BASELINE)
    if warm_start is not None:
        evaluate(warm_start)
    count = len(arrivals)
    slots = sorted(range(1, count + 1), key=lambda limit: (abs(limit - PROGRAM_FIFO_LIMIT), limit))
    for limit in dict.fromkeys((1, *slots)):
        for shortest_first in (False, True):
            evaluate(Schedule(Recipe(limit, shortest_first)))
        if len(seen) >= budget:
            break

    while len(seen) < budget:
        frontier = sorted((item for item in seen.values() if any(s not in seen for s in item.neighbors)),
                          key=lambda item: item.score)
        if not frontier:
            break
        for candidate in frontier[:BEAM_WIDTH]:
            for neighbor in candidate.neighbors:
                evaluate(neighbor)
                if len(seen) >= budget:
                    break
            if len(seen) >= budget:
                break

    winner = min(seen.values(), key=lambda item: item.score)
    if not replay:
        return winner, len(seen)
    result = replay_candidate(profile, arrivals, policy, winner, future=future, log=log)
    return SearchResult(result, winner.schedule, len(seen))


def replay_candidate(profile, arrivals, policy, candidate, *, future=None, log=None) -> RunResult:
    return replay_selected(Simulator(profile, policy, arrivals, log), candidate, future=future)


def replay_selected(sim: Simulator, candidate: Candidate, *, future: dict[int, Forecast] | None = None) -> RunResult:
    if future is None:
        future = forecasts(sim.profile, tuple(job.arrival for job in sim.jobs))
    controller = Controller(sim, candidate.schedule, future, collect=False)
    result = sim.run(admission=controller.admit)
    assert controller.applied == len(candidate.schedule.edits), candidate.schedule
    assert completion_signature(result) == candidate.signature
    return result
