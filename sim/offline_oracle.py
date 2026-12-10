"""Search executable offline schedules using the device replay as the evaluator."""

from collections import deque
from dataclasses import dataclass, replace

from .config import DEFAULT_ROLLOUTS, Profile, ticks
from .engine import SIDES, Arrival, EvictionSlice, Job, Request, RunResult, Simulator
from .policies import OFFLINE_POLICIES, Policy, Side
from .report import total_flow_ns
from .timing import Timing

BEAM_WIDTH = 6
EDITS_PER_LAYER = 4


@dataclass(frozen=True, order=True)
class Action:
    kind: str
    job_id: int
    turn: int
    side: str = ""
    victims: tuple[tuple[int, Side], ...] = ()
    victim_release_bytes: tuple[int, ...] = ()
    release_bytes: int = 0  # Zero preserves the original whole-object proactive eviction.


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


def completion_signature(result: RunResult) -> tuple[tuple[int, int, str], ...]:
    assert all(job.terminal_at is not None for job in result.jobs)
    return tuple((job.id, job.terminal_at, job.outcome) for job in result.jobs)


@dataclass(frozen=True)
class Forecast:
    inference: tuple[int, ...]
    remaining: tuple[int, ...]
    next_tool: tuple[int | None, ...]


def forecasts(profile: Profile, arrivals: tuple[Arrival, ...]) -> dict[int, Forecast]:
    timing = Timing(profile)
    by_trace = {}
    by_job = {}
    for arrival in arrivals:
        trace = arrival.trace
        if trace not in by_trace:
            inference = []
            for i, round_ in enumerate(trace.rounds):
                reused = timing.reusable_prefix(round_) if i else 0
                inference.append(timing.single_request_ns(reused, round_.prompt - reused, timing.decode_steps(round_),
                                                          emits_first=timing.first_from_prefill(round_)))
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
        self.jobs = {job.id: job for job in sim.jobs}
        self.applied = 0
        self.program_delay_at = self.request_delay_at = -1
        self.visited: dict[str, int] = {}
        self.alternatives: dict[str, dict[tuple, tuple]] = {"program": {}, "request": {}, "memory": {}}

    def progress_possible(self) -> bool:
        return self.sim.has_pending_work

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
            comparable = expected.action
            if comparable.kind == "reclaim" and not comparable.victim_release_bytes:
                # Old actions specify only victim identities. Match the original
                # gap-based releases rather than an arbitrary partial plan.
                request = next(r for r in sim.waiting["global"]
                               if r.job.id == comparable.job_id and r.side == comparable.side)
                shortfall = sim.target(request) - request.job.slots[request.side].resident - sim.free_bytes()
                slices = [EvictionSlice(self.jobs[job_id], side, self.jobs[job_id].slots[side].resident)
                          for job_id, side in comparable.victims]
                plan = sim.plan_evictions(slices, shortfall)
                comparable = replace(comparable, victim_release_bytes=tuple(release for _, _, release in plan))
            assert any(comparable == action for action, _ in options), expected
            selected = comparable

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
                           victims=selected.victims, victim_release_bytes=selected.victim_release_bytes,
                           release_bytes=selected.release_bytes, for_turn=selected.turn + 1)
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
            needed = sim.timing.peak_kv_bytes(job.round)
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
        while self.evict_idle():
            if sim.has_events_now:
                break

    def start_request(self, request: Request, head: Request, hit: Request | None) -> None:
        sim = self.sim
        resident = request is not head and request is hit
        sim.start_request(request, sim.target(request), bypass=resident,
                          oracle_bypass=request is not head and not resident)

    def request(self, queue: deque[Request], hit: Request | None) -> bool | None:
        # The engine supplies the pending FIFO frontier, excluding all requests
        # already served by a reclaim. Completed reclaims admit independently.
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
        busy = head.job.slots[head.side].state == "evicting"
        blocked = busy or needed > free
        options = []
        for request in queue:
            job, side = request.job, request.side
            slot = job.slots[side]
            target = sim.target(request)
            if slot.state == "evicting" or target > sim.capacity:
                continue
            shortfall = target - slot.resident - free
            priority = (-job.turn, self.future[job.id].remaining[job.turn], request.order)
            if shortfall <= 0 and request is not default:
                options.append((Action("admit", job.id, job.turn, side), (0, *priority)))
            elif shortfall > 0 and blocked:
                for victims, releases in self.victim_sets(request, shortfall, skip_lru=request is default):
                    cost = sum(self.victim_cost(self.jobs[identity], victim_side, release)
                               for (identity, victim_side), release in zip(victims, releases))
                    options.append((Action("reclaim", job.id, job.turn, side, victims, releases),
                                    (1, *priority, cost, len(victims))))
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
                              free, victims, oracle_bypass=request is not head,
                              victim_release_bytes=action.victim_release_bytes or None)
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
            timing = self.sim.timing
            eta -= forecast.inference[job.turn]
            prefix = self.sim.resident_tokens(job)
            emits_first = job.prefill_left > 0 and timing.first_from_prefill(job.round)
            if timing.resource is not None:
                eta += timing.single_request_ns(prefix, job.reprefill_tokens, 0, emits_first=False)
                prefix += job.reprefill_tokens
            eta += timing.single_request_ns(prefix, job.prefill_left, job.decode_left - emits_first,
                                            emits_first=emits_first)
        return i, eta

    def tool_remaining(self, job: Job) -> int:
        if job.phase == "tool_execute":
            return max(0, job.phase_since + job.round.tool_ns - self.sim.now)
        return job.round.tool_ns

    def victim_cost(self, job: Job, side: Side, release_bytes: int, *, already_released: int = 0) -> int:
        """Restore only the useful prefix lost by this tail-first release."""
        sim = self.sim
        turn, _ = self.future_use(job, side)
        if turn is None:
            return 0
        if side == "tool":
            return ticks(sim.profile.tool_read_s + sim.profile.tool_restore_s)
        slot = job.slots["kv"]
        limit = slot.reuse_limit_bytes
        if limit is None:
            limit = sim.timing.reusable_prefix(job.arrival.trace.rounds[turn]) * sim.profile.kv_bytes_per_token
        never = max(0, slot.resident - limit)
        lost = max(0, already_released + release_bytes - never) - max(0, already_released - never)
        tokens = lost // sim.profile.kv_bytes_per_token
        retained = max(0, min(limit, slot.resident - already_released - release_bytes)) // sim.profile.kv_bytes_per_token
        return sim.timing.single_request_ns(retained, tokens, 0, emits_first=False)

    def victim_key(
        self, item: tuple[Job, Side], release_bytes: int | None = None, *, already_released: int = 0,
    ) -> tuple:
        job, side = item
        _, eta = self.future_use(job, side)
        release = job.slots[side].resident if release_bytes is None else release_bytes
        cost = self.victim_cost(job, side, release, already_released=already_released)
        return (cost / release, -eta, job.id, side)

    def victim_sets(self, request: Request, shortfall: int, *, skip_lru: bool) -> tuple:
        sim = self.sim
        lru = sim.eviction_candidates(request)
        plans = []

        def add(order: list[EvictionSlice]) -> None:
            plan = sim.plan_evictions(order, shortfall)
            if not plan:
                return
            identity = (tuple((job.id, side) for job, side, _ in plan),
                        tuple(release for _, _, release in plan))
            if identity not in plans:
                plans.append(identity)

        for order in (lru, sorted(lru, key=self.victim_key),
                      sorted(lru, key=lambda item: -item[0].slots[item[1]].resident)):
            add([EvictionSlice(job, side, job.slots[side].resident) for job, side in order])

        slices = sim.eviction_slices(lru)

        def slice_key(slice_: EvictionSlice) -> tuple:
            job, side = slice_.job, slice_.side
            release = slice_.limit_bytes
            if side == "kv":
                token_bytes = sim.profile.kv_bytes_per_token
                release = min(release, ((shortfall + token_bytes - 1) // token_bytes) * token_bytes)
            already = job.slots[side].never_used_bytes if side == "kv" and not slice_.never_used else 0
            return self.victim_key((job, side), release, already_released=already)

        add(sorted(slices, key=lambda slice_: not slice_.never_used))
        add(sorted(slices, key=slice_key))
        return tuple(plans[1:] if skip_lru else plans)

    def evict_idle(self) -> bool:
        sim = self.sim
        if not sim.active_programs or not self.inspect("memory"):
            return False
        free = sim.free_bytes()
        queue = sim.waiting["global"]
        waiting = {(request.job.id, request.side) for request in queue}
        options = []
        for job in sim.active_programs.values():
            for side in SIDES:
                if (job.id, side) in waiting:
                    continue
                slot = job.slots[side]
                if slot.state != "idle" or not slot.resident:
                    continue
                if side == "kv" and slot.never_used_bytes:
                    release = slot.never_used_bytes
                    options.append((Action("evict", job.id, job.turn, side, release_bytes=release),
                                    (False, free, *self.victim_key((job, side), release))))
                turn, eta = self.future_use(job, side)
                if turn is None or eta > 0:
                    options.append((Action("evict", job.id, job.turn, side),
                                    (turn is not None, free, *self.victim_key((job, side)))))
        action = self.choose("memory", options)
        if action is None:
            return False
        sim.start_eviction(self.jobs[action.job_id], action.side, release_bytes=action.release_bytes or None)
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
    budget: int = DEFAULT_ROLLOUTS, log=None, replay: bool = True,
) -> SearchResult | tuple[Candidate, int]:
    if policy.name not in OFFLINE_POLICIES or budget < 1:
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

    # With a slot for every arrival, the unedited FIFO recipe matches shared admission.
    count = len(arrivals)
    evaluate(Schedule(Recipe(count)))
    for limit in range(1, count + 1):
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
