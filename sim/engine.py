"""Single-device discrete-event replay with explicit memory and I/O accounting."""

import heapq
from collections import Counter, deque
from copy import deepcopy
from dataclasses import dataclass, field
from itertools import chain, count, islice
from typing import Callable, Iterator, Literal

from .config import Profile, ticks
from .policies import BELADY_ORACLE, Policy, Side
from .timing import Timing
from .trace import Round, Trace

Queue = Literal["kv", "tool", "global"]
MemoryObject = tuple[int, Side]
SIDES: tuple[Side, Side] = ("kv", "tool")


@dataclass(frozen=True)
class _NextReturn:
    state: Literal["known", "never", "blocked"]
    submitted_at: int | None = None
    order: int | None = None


@dataclass(frozen=True)
class Arrival:
    job_id: int
    trace: Trace
    at_ns: int = 0


@dataclass
class Slot:
    state: str = "cold"
    resident: int = 0
    reserved: int = 0
    last_used: int = 0
    reuse_limit_bytes: int | None = None

    @property
    def never_used_bytes(self) -> int:
        if self.reuse_limit_bytes is None:
            return 0
        return max(0, self.resident - self.reuse_limit_bytes)


@dataclass
class Job:
    arrival: Arrival
    slots: dict[Side, Slot] = field(default_factory=lambda: {side: Slot() for side in SIDES})
    turn: int = 0
    prefill_left: int = 0
    decode_left: int = 0
    reprefill_tokens: int = 0
    phase: str = ""
    phase_since: int = 0
    program_admitted_at: int | None = None
    terminal_at: int | None = None
    outcome: str = ""
    times: Counter = field(default_factory=Counter)
    counts: Counter = field(default_factory=Counter)

    @property
    def id(self) -> int:
        return self.arrival.job_id

    @property
    def round(self) -> Round:
        return self.arrival.trace.rounds[self.turn]


@dataclass(eq=False)
class Request:
    job: Job
    side: Side
    order: int
    submitted_at: int
    head_at: int | None = None
    last_block: tuple | None = None
    partition_blocked: bool = False


@dataclass
class Reclaim:
    request: Request
    needed: int
    remaining: int
    held: int
    oracle_bypass: bool = False


@dataclass(frozen=True)
class EvictionSlice:
    job: Job
    side: Side
    limit_bytes: int
    never_used: bool = False


@dataclass(frozen=True)
class RunResult:
    jobs: tuple[Job, ...]
    counters: dict
    peaks: dict
    drained_at_ns: int


class Simulator:
    def __init__(
        self,
        profile: Profile,
        policy: Policy,
        arrivals: tuple[Arrival, ...],
        log: Callable[[dict], None] | None = None,
        *, measure_memory: bool | None = None,
    ):
        profile.validate()
        if not arrivals or len({arrival.job_id for arrival in arrivals}) != len(arrivals):
            raise ValueError("arrivals require distinct job IDs")
        if any(arrival.at_ns < 0 or not arrival.trace.rounds for arrival in arrivals):
            raise ValueError("each arrival needs nonnegative time and at least one round")
        self.profile, self.policy, self.log = profile, policy, log
        self.timing = Timing(profile)
        self.measure_memory = policy.queues_programs if measure_memory is None else measure_memory
        self.capacity = profile.capacity
        self.caps = policy.caps(self.capacity)
        self.jobs = tuple(Job(arrival) for arrival in arrivals)
        self.now = 0
        self.order = count()
        self.events: list[tuple[int, int, int, Callable, tuple]] = []
        queues = ("global",) if policy.global_queue else SIDES
        self.waiting: dict[Queue, deque[Request]] = {key: deque() for key in queues}
        self.reclaims: dict[int, Reclaim] = {}
        self.resident: Counter = Counter()
        self.reserved: Counter = Counter()
        self.held: Counter = Counter()
        self.tool_inflight_bytes = 0
        self.tool_active_bytes = 0
        self.kv_never_used_bytes = 0
        self.program_queue: deque[Job] = deque()
        self.active_programs: dict[int, Job] = {}
        self.admission_epoch = 0
        self.peaks: Counter = Counter()
        self.counters: Counter = Counter()
        self.prefill: deque[Job] = deque()
        self.decode: deque[Job] = deque()
        self.reprefill: deque[Job] = deque()
        self.gpu_batch: tuple[Job, ...] = ()
        self.reprefill_until = 0
        self.last_batch = "decode"
        self.disk_free_at = 0
        for job in sorted(self.jobs, key=lambda job: job.id):
            if policy.queues_programs:
                self.schedule(job.arrival.at_ns, self.queue_program, job, priority=1)
            else:
                self.schedule(job.arrival.at_ns, self.submit, job, "kv", priority=1)

    def schedule(self, at: int, callback: Callable, *args, priority: int = 0) -> None:
        assert at >= self.now
        heapq.heappush(self.events, (at, priority, next(self.order), callback, args))

    def after(self, duration: int, callback: Callable, *args) -> None:
        self.schedule(self.now + duration, callback, *args)

    @property
    def has_pending_work(self) -> bool:
        """Whether delayed admission can allow another event or GPU phase to advance."""
        return bool(self.events or self.prefill or self.decode or self.reprefill)

    @property
    def has_events_now(self) -> bool:
        return bool(self.events and self.events[0][0] == self.now)

    def charged(self, side: Side) -> int:
        return self.resident[side] + self.reserved[side] + self.held[side]

    def free_bytes(self) -> int:
        return self.capacity - self.charged("kv") - self.charged("tool")

    def check_memory(self) -> None:
        assert 0 <= self.kv_never_used_bytes <= self.resident["kv"]
        for side in SIDES:
            values = self.resident[side], self.reserved[side], self.held[side]
            assert min(values) >= 0
            assert self.held[side] == sum(
                reclaim.held for reclaim in self.reclaims.values() if reclaim.request.side == side
            )
        kv, tool = self.charged("kv"), self.charged("tool")
        actual = self.resident["kv"] + self.resident["tool"]
        if self.policy.spec.enforce_capacity:
            assert kv + tool <= self.capacity
        if self.caps is not None:
            assert kv <= self.caps["kv"] and tool <= self.caps["tool"]
        self.peaks["charged_bytes"] = max(self.peaks["charged_bytes"], kv + tool)
        self.peaks["resident_bytes"] = max(self.peaks["resident_bytes"], actual)
        self.peaks["kv_charged_bytes"] = max(self.peaks["kv_charged_bytes"], kv)
        self.peaks["tool_charged_bytes"] = max(self.peaks["tool_charged_bytes"], tool)
        self.peaks["peak_kv_never_used_bytes"] = max(
            self.peaks["peak_kv_never_used_bytes"], self.kv_never_used_bytes,
        )

    def record(self, event: str, job: Job | None = None, **fields) -> None:
        self.check_memory()
        if self.log is None:
            return
        row = {"at_ns": self.now, "event": event, **fields}
        if job is not None:
            row.update(job_id=job.id, turn=job.turn + 1)
        for side in SIDES:
            row[f"{side}_resident_bytes"] = self.resident[side]
            row[f"{side}_reserved_bytes"] = self.reserved[side]
            row[f"{side}_held_bytes"] = self.held[side]
        row["kv_executing_bytes"] = sum(job.slots["kv"].resident for job in self.gpu_batch)
        row["tool_inflight_bytes"] = self.tool_inflight_bytes
        row["kv_never_used_bytes"] = self.kv_never_used_bytes
        self.log(row)

    def set_slot(self, job: Job, side: Side, state: str, resident: int, reserved: int = 0) -> None:
        slot = job.slots[side]
        assert resident >= 0 and reserved >= 0
        prior_never_used = slot.never_used_bytes if side == "kv" else 0
        if state != slot.state or resident + reserved != slot.resident + slot.reserved:
            self.admission_epoch += 1
        if side == "tool":
            if slot.state == "active":
                self.tool_active_bytes -= slot.resident
            if state == "active":
                self.tool_active_bytes += resident
            if slot.state in ("active", "restoring"):
                self.tool_inflight_bytes -= slot.resident
            if state in ("active", "restoring"):
                self.tool_inflight_bytes += resident
        self.resident[side] += resident - slot.resident
        self.reserved[side] += reserved - slot.reserved
        slot.resident, slot.reserved, slot.state = resident, reserved, state
        if side == "kv":
            self.kv_never_used_bytes += slot.never_used_bytes - prior_never_used
        self.check_memory()

    def set_kv_reuse_limit(self, job: Job, limit_bytes: int | None) -> None:
        """Keep the completed generation's boundary independent of job.turn."""
        assert limit_bytes is None or (limit_bytes >= 0 and limit_bytes % self.profile.kv_bytes_per_token == 0)
        slot = job.slots["kv"]
        prior = slot.never_used_bytes
        slot.reuse_limit_bytes = limit_bytes
        self.kv_never_used_bytes += slot.never_used_bytes - prior
        self.check_memory()

    def phase(self, job: Job, phase: str) -> None:
        if job.phase:
            job.times[job.phase] += self.now - job.phase_since
        if phase == "gpu_wait" and self.now < self.reprefill_until:
            job.counts["gpu_wait_during_reprefill_ns"] += self.reprefill_until - self.now
        job.phase = phase
        job.phase_since = self.now

    def queue_for(self, side: Side) -> Queue:
        return "global" if self.policy.global_queue else side

    def submit(self, job: Job, side: Side) -> None:
        self.admission_epoch += 1
        self.phase(job, f"{side}_memory_wait")
        request = Request(job, side, next(self.order), self.now)
        self.waiting[self.queue_for(side)].append(request)
        self.record("submit", job, side=side, request_order=request.order)

    def queue_program(self, job: Job) -> None:
        self.admission_epoch += 1
        self.phase(job, "program_wait")
        self.program_queue.append(job)
        self.record("program_arrival", job, pending_programs=len(self.program_queue))

    def start_program(self, job: Job) -> None:
        self.program_queue.remove(job)
        self.active_programs[job.id] = job
        job.program_admitted_at = self.now
        active = len(self.active_programs)
        self.counters["max_active_programs"] = max(self.counters["max_active_programs"], active)
        self.record("program_admit", job, wait_ns=self.now - job.arrival.at_ns, active_programs=active)
        self.submit(job, "kv")

    def terminal(self, job: Job, outcome: str) -> None:
        self.active_programs.pop(job.id, None)
        self.admission_epoch += 1
        self.phase(job, "")
        job.terminal_at = self.now
        job.outcome = outcome
        assert sum(job.times.values()) == self.now - job.arrival.at_ns
        for side in SIDES:
            if job.slots[side].state != "evicting":
                self.set_slot(job, side, "closed", 0)
        if job.slots["kv"].state == "evicting":
            self.set_kv_reuse_limit(job, 0)
        self.record("terminal", job, outcome=outcome)

    def target(self, request: Request) -> int:
        job, side = request.job, request.side
        if side == "kv":
            return self.timing.peak_kv_bytes(job.round)
        trace = job.arrival.trace
        if job.slots["tool"].state in ("evicted", "evicting"):
            return max(trace.tool_peak, trace.tool_resident, self.profile.restore_peak)
        return trace.tool_peak

    def admit(self) -> None:
        while self.program_queue:
            self.start_program(self.program_queue[0])
        self.admit_requests()

    def pending_requests(self, key: Queue) -> deque[Request]:
        """FIFO frontier excluding requests already served by an in-flight reclaim."""
        return deque(request for request in self.waiting[key] if request.order not in self.reclaims)

    def admit_requests(self, choose: Callable[[deque[Request], Request | None], bool | None] | None = None) -> None:
        if self.policy.global_queue:
            while self.waiting["global"]:
                ready = sorted(
                    (reclaim for reclaim in self.reclaims.values() if not reclaim.remaining),
                    key=lambda reclaim: reclaim.request.order,
                )
                for reclaim in ready:
                    self.try_admit(reclaim.request)
                queue = self.pending_requests("global")
                if not queue:
                    return
                head = queue[0]
                self.mark_head(head)
                hit = self.resident_hit(queue)
                if choose is not None:
                    decision = choose(queue, hit)
                    if decision is not None:
                        if decision:
                            continue
                        return
                if hit is not None:
                    self.start_request(hit, self.target(hit), bypass=True)
                    continue
                if not self.try_admit(head):
                    return
            return

        # Fixed partitions have independent queues and can make progress separately.
        while True:
            heads = sorted(
                (queue[0] for queue in self.waiting.values() if queue),
                key=lambda request: request.order,
            )
            progressed = False
            for request in heads:
                if self.try_admit(request):
                    progressed = True
            if not progressed:
                return

    def mark_head(self, request: Request) -> None:
        if request.head_at is None:
            request.head_at = self.now
            self.record("queue_head", request.job, side=request.side, request_order=request.order)

    def request_wait(self, request: Request) -> dict:
        head_time = self.now if request.head_at is None else request.head_at
        tail_wait, head_wait = head_time - request.submitted_at, self.now - head_time
        if self.policy.global_queue:
            request.job.counts["fifo_tail_wait_ns"] += tail_wait
            request.job.counts["fifo_head_wait_ns"] += head_wait
        return {"request_order": request.order, "head_at_ns": request.head_at,
                "tail_wait_ns": tail_wait, "head_wait_ns": head_wait}

    def prefix_tokens(self, job: Job) -> int:
        return self.timing.reusable_prefix(job.round)

    def resident_hit(self, queue: deque[Request]) -> Request | None:
        free = self.free_bytes()
        for request in islice(queue, 1, None):
            if request.order in self.reclaims:
                continue
            job, side = request.job, request.side
            slot = job.slots[side]
            if slot.state != "idle" or not slot.resident:
                continue
            if side == "kv":
                prefix_bytes = self.prefix_tokens(job) * self.profile.kv_bytes_per_token
                if not 0 < prefix_bytes <= slot.resident:
                    continue
            target = self.target(request)
            if not self.policy.spec.enforce_capacity or target - slot.resident <= free:
                # Existing reclaim holds are charged against free space.
                return request
        return None

    def try_admit(self, request: Request) -> bool:
        job, side = request.job, request.side
        key = self.queue_for(side)
        slot = job.slots[side]
        reclaim = self.reclaims.get(request.order)
        if reclaim is not None:
            if reclaim.remaining:
                return False
            self.start_request(request, self.target(request), oracle_bypass=reclaim.oracle_bypass)
            return True
        if self.pending_requests(key)[0] is request:
            self.mark_head(request)
        target = self.target(request)
        if not self.policy.spec.enforce_capacity:
            self.start_request(request, target)
            return True

        cap = self.caps[side] if self.caps is not None else self.capacity
        total_free = self.free_bytes()
        side_free = cap - self.charged(side) if self.caps is not None else total_free
        needed = max(0, target - slot.resident)
        if target > cap:
            self.waiting[key].remove(request)
            stranded = self.caps is not None and needed <= total_free
            if stranded:
                job.counts[f"{side}_partition_blocked_requests"] += 1
                self.counters["max_partition_shortfall_bytes"] = max(
                    self.counters["max_partition_shortfall_bytes"], needed - side_free,
                )
            self.record(
                "over_cap", job, side=side, target_bytes=target, cap_bytes=cap,
                needed_bytes=needed, side_free_bytes=side_free, total_free_bytes=total_free,
                partition_stranded=stranded, **self.request_wait(request),
            )
            self.terminal(job, f"{side}_allocation_exceeds_cap")
            return True
        if slot.state != "evicting" and needed <= side_free:
            self.start_request(request, target)
            return True

        self.record_block(request, needed, side_free, total_free)
        if slot.state == "evicting":
            return False

        candidates = self.eviction_candidates(request)
        if self.policy.name == BELADY_ORACLE:
            if side_free + sum(victim.slots[victim_side].resident for victim, victim_side in candidates) < needed:
                return False
            slices = self._belady_order(candidates) if len(candidates) > 1 else self.eviction_slices(candidates)
            plan = self.plan_evictions(slices, needed - side_free)
            if plan:
                self.start_reclaim(
                    request, needed, side_free, [(victim, side) for victim, side, _ in plan],
                    victim_release_bytes=tuple(release for _, _, release in plan),
                )
                return True
            return False

        selected = []
        recoverable = side_free
        for victim, victim_side in candidates:
            selected.append((victim, victim_side))
            recoverable += victim.slots[victim_side].resident
            if recoverable >= needed:
                self.start_reclaim(request, needed, side_free, selected)
                return True
        return False

    def record_block(self, request: Request, needed: int, side_free: int, total_free: int) -> None:
        job, side = request.job, request.side
        block_kind = "own_eviction" if job.slots[side].state == "evicting" else "capacity"
        block = (block_kind, needed, side_free, total_free)
        if block != request.last_block:
            request.last_block = block
            stranded = self.caps is not None and block_kind == "capacity" and side_free < needed <= total_free
            if stranded and not request.partition_blocked:
                request.partition_blocked = True
                job.counts[f"{side}_partition_blocked_requests"] += 1
            if stranded:
                self.counters["max_partition_shortfall_bytes"] = max(
                    self.counters["max_partition_shortfall_bytes"], needed - side_free,
                )
            self.record(
                "memory_blocked", job, side=side, reason=block_kind,
                needed_bytes=needed, side_free_bytes=side_free, total_free_bytes=total_free,
                partition_stranded=stranded, request_order=request.order,
            )

    def eviction_candidates(self, request: Request) -> list[tuple[Job, Side]]:
        job, side = request.job, request.side
        eligible_sides = SIDES if self.policy.global_queue else (side,)
        protected = {(reclaim.request.job.id, reclaim.request.side) for reclaim in self.reclaims.values()}
        # Sorting is stable, so equal per-agent timestamps use SIDES order.
        return sorted(
            ((other, victim_side) for other in self.jobs for victim_side in eligible_sides
             if (other is not job or victim_side != side)
             and (other.id, victim_side) not in protected
             and other.slots[victim_side].state == "idle" and other.slots[victim_side].resident),
            key=lambda candidate: (candidate[0].slots[candidate[1]].last_used, candidate[0].id),
        )

    @staticmethod
    def eviction_slices(candidates: list[tuple[Job, Side]]) -> list[EvictionSlice]:
        slices = []
        for job, side in candidates:
            slot = job.slots[side]
            never = slot.never_used_bytes if side == "kv" else 0
            if never:
                slices.append(EvictionSlice(job, side, never, never_used=True))
            if slot.resident > never:
                slices.append(EvictionSlice(job, side, slot.resident - never))
        return slices

    def plan_evictions(self, slices: list[EvictionSlice], shortfall: int) -> list[tuple[Job, Side, int]]:
        """Consume bounded slices, merging each physical victim into one eviction."""
        assert shortfall > 0
        plan: dict[MemoryObject, tuple[Job, Side, int]] = {}
        token_bytes = self.profile.kv_bytes_per_token
        for slice_ in slices:
            job, side = slice_.job, slice_.side
            release = slice_.limit_bytes
            if side == "kv":
                release = min(release, ((shortfall + token_bytes - 1) // token_bytes) * token_bytes)
            identity = (job.id, side)
            prior = plan[identity][2] if identity in plan else 0
            plan[identity] = (job, side, prior + release)
            shortfall -= release
            if shortfall <= 0:
                return list(plan.values())
        return []

    def _belady_order(self, candidates: list[tuple[Job, Side]]) -> list[EvictionSlice]:
        pending = {
            (request.job.id, request.side)
            for request in self.waiting["global"]
        }
        slices = self.eviction_slices(candidates)
        objects = {(slice_.job.id, slice_.side) for slice_ in slices if not slice_.never_used}
        forecast = self._forecast_submissions(objects)

        def next_use(candidate: EvictionSlice) -> tuple[int, int, int]:
            job, side = candidate.job, candidate.side
            identity = (job.id, side)
            result = _NextReturn("never") if candidate.never_used else forecast[identity]
            if result.state == "never":
                return (3, 0, 0)
            if result.state == "blocked":
                return (2, 0, 0)
            assert result.submitted_at is not None and result.order is not None
            return (0 if identity in pending else 1, result.submitted_at, result.order)

        # Stable sorting preserves LRU within both the never and blocked groups.
        return sorted(slices, key=next_use, reverse=True)

    @staticmethod
    def _has_future_submission(job: Job, side: Side) -> bool:
        if job.terminal_at is not None:
            return False
        if side == "kv":
            return job.phase in ("", "program_wait", "kv_memory_wait") or job.turn + 1 < len(job.arrival.trace.rounds)
        # Once the current tool request has been submitted, only later rounds
        # can submit another one. Pending requests are handled before this check.
        start = job.turn + (job.phase in ("tool_memory_wait", "tool_restore", "tool_execute"))
        return any(round_.tools or round_.tool_ns for round_ in job.arrival.trace.rounds[start:])

    def _forecast_submissions(self, objects: set[MemoryObject]) -> dict[MemoryObject, _NextReturn]:
        """Predict until each object's next submission or first admission barrier."""
        if not objects:
            return {}
        unresolved = objects.copy()
        submissions: dict[MemoryObject, _NextReturn] = {}
        for request in self.waiting["global"]:
            identity = (request.job.id, request.side)
            if identity in unresolved:
                submissions[identity] = _NextReturn("known", request.submitted_at, request.order)
                unresolved.remove(identity)
        for job in self.jobs:
            for side in SIDES:
                identity = (job.id, side)
                if identity in unresolved and not self._has_future_submission(job, side):
                    submissions[identity] = _NextReturn("never")
                    unresolved.remove(identity)
        if not unresolved:
            return submissions

        def observe(row: dict) -> None:
            if row["event"] == "submit":
                identity = (row["job_id"], row["side"])
                if identity in unresolved:
                    submissions[identity] = _NextReturn("known", row["at_ns"], row["request_order"])
                    unresolved.remove(identity)
            elif row["event"] == "terminal":
                for side in SIDES:
                    identity = (row["job_id"], side)
                    if identity in unresolved:
                        submissions[identity] = _NextReturn("never" if row["outcome"] == "completed" else "blocked")
                        unresolved.remove(identity)

        # Copy the event callbacks and their mutable arguments together with the simulator.
        # The profile and arrivals are immutable, and the live log can own an open stream.
        memo: dict[int, object] = {id(job.arrival): job.arrival for job in self.jobs}
        memo[id(self.profile)] = self.profile
        if self.log is not None:
            memo[id(self.log)] = None
        snapshot = deepcopy(self, memo)
        snapshot.log = observe
        snapshot.measure_memory = False
        parked: set[int] = set()

        def admit() -> None:
            while snapshot.waiting["global"]:
                ready = sorted(
                    (reclaim for reclaim in snapshot.reclaims.values()
                     if not reclaim.remaining and reclaim.request.job.id not in parked),
                    key=lambda reclaim: reclaim.request.order,
                )
                for reclaim in ready:
                    snapshot.try_admit(reclaim.request)
                queue = snapshot.pending_requests("global")
                if not queue:
                    break
                head = queue[0]
                # Keep the pending frontier as the FIFO barrier, but never let a
                # previously blocked request bypass after natural memory release.
                eligible = deque([head])
                eligible.extend(request for request in islice(queue, 1, None) if request.job.id not in parked)
                hit = snapshot.resident_hit(eligible)
                if hit is not None:
                    snapshot.start_request(hit, snapshot.target(hit), bypass=True)
                    continue
                if head.job.id in parked:
                    break
                slot = head.job.slots[head.side]
                target = snapshot.target(head)
                if slot.state == "evicting" or target > snapshot.capacity or target - slot.resident > snapshot.free_bytes():
                    break
                # This guarded path cannot initiate a new reclaim or fail an
                # over-cap request. Existing events and reclaims may still finish.
                snapshot.try_admit(head)
            if snapshot.has_events_now:
                return
            # Exhaust same-time events and immediately admissible work before
            # freezing all remaining FIFO/capacity/eviction admission barriers.
            for request in snapshot.waiting["global"]:
                parked.add(request.job.id)
                other_side: Side = "tool" if request.side == "kv" else "kv"
                identity = (request.job.id, other_side)
                if identity in unresolved:
                    submissions[identity] = _NextReturn("blocked")
                    unresolved.remove(identity)

        snapshot.replay(admission=admit, stop_when=lambda: not unresolved)
        for identity in unresolved:
            submissions[identity] = _NextReturn("blocked")
        return submissions

    def start_reclaim(
        self, request: Request, needed: int, side_free: int,
        selected: list[tuple[Job, Side]], *, oracle_bypass: bool = False,
        victim_release_bytes: tuple[int, ...] | None = None,
    ) -> None:
        job, side = request.job, request.side
        key = self.queue_for(side)
        assert request.order not in self.reclaims and 0 <= side_free < needed
        assert request in self.waiting[key]
        if not self.policy.global_queue:
            assert not any(reclaim.request.side == side for reclaim in self.reclaims.values())
        candidates = {(victim.id, victim_side) for victim, victim_side in self.eviction_candidates(request)}
        assert len({(victim.id, victim_side) for victim, victim_side in selected}) == len(selected)
        assert all((victim.id, victim_side) in candidates for victim, victim_side in selected)
        shortfall = needed - side_free
        token_bytes = self.profile.kv_bytes_per_token
        evictions = []
        assert victim_release_bytes is None or len(victim_release_bytes) == len(selected)
        for index, (victim, victim_side) in enumerate(selected):
            resident = victim.slots[victim_side].resident
            if victim_release_bytes is None:
                assert shortfall > 0
                release = resident
                if victim_side == "kv":
                    release = min(release, ((shortfall + token_bytes - 1) // token_bytes) * token_bytes)
            else:
                release = victim_release_bytes[index]
            assert 0 < release <= resident
            if victim_side == "kv":
                assert release % token_bytes == 0
            else:
                assert release == resident
            evictions.append((victim, victim_side, release))
            shortfall -= release
        assert shortfall <= 0
        reclaim = Reclaim(request, needed, len(selected), side_free, oracle_bypass)
        self.reclaims[request.order] = reclaim
        self.held[side] += reclaim.held
        self.record(
            "reclaim_start", job, side=side, request_order=request.order, needed_bytes=needed,
            victim_ids=[victim.id for victim, _ in selected],
            victims=[{"job_id": victim.id, "side": victim_side} for victim, victim_side in selected],
            victim_release_bytes=[release for _, _, release in evictions],
            **({"oracle_bypass": True} if oracle_bypass else {}),
        )
        for victim, victim_side, release in evictions:
            self.start_eviction(victim, victim_side, reclaim, release_bytes=release)

    def start_request(
        self, request: Request, target: int, *, bypass: bool = False, oracle_bypass: bool = False,
    ) -> None:
        job, side = request.job, request.side
        queue = self.waiting[self.queue_for(side)]
        assert not (bypass and oracle_bypass)
        reclaim = self.reclaims.get(request.order)
        if reclaim is not None:
            assert not bypass and oracle_bypass == reclaim.oracle_bypass
            assert not reclaim.remaining and reclaim.held == reclaim.needed
            self.held[side] -= reclaim.held
            del self.reclaims[request.order]
        elif not (bypass or oracle_bypass):
            assert self.pending_requests(self.queue_for(side))[0] is request
        if bypass or oracle_bypass:
            if reclaim is None:
                assert self.pending_requests(self.queue_for(side))[0] is not request
            counter = "oracle_bypass_admits" if oracle_bypass else "resident_bypass_admits"
            job.counts[counter] += 1
        queue.remove(request)
        slot = job.slots[side]
        assert slot.state != "evicting"
        assert not self.policy.spec.enforce_capacity or target - slot.resident <= self.free_bytes()
        old_state, old_resident = slot.state, slot.resident
        self.record(
            "admit", job, side=side, prior_state=old_state, target_bytes=target,
            reservation_delta_bytes=target - old_resident, resident_bypass=bypass,
            **({"oracle_bypass": True} if oracle_bypass else {}),
            **self.request_wait(request),
        )
        if side == "kv":
            self.start_inference(job, target, old_state, old_resident)
        elif old_state == "evicted":
            self.start_restore(job, target)
        else:
            self.start_tool(job)

    def start_eviction(
        self, job: Job, side: Side, reclaim: Reclaim | None = None, *, release_bytes: int | None = None,
    ) -> None:
        slot = job.slots[side]
        assert slot.state == "idle" and slot.resident and not slot.reserved
        assert not any(reclaim.request.job is job and reclaim.request.side == side
                       for reclaim in self.reclaims.values())
        release = slot.resident if release_bytes is None else release_bytes
        assert 0 < release <= slot.resident
        if side == "kv":
            assert release % self.profile.kv_bytes_per_token == 0
        else:
            assert release == slot.resident
        slot.state = "evicting"
        self.admission_epoch += 1
        job.counts[f"{side}_evictions"] += 1
        requester = ({"requester_side": reclaim.request.side, "request_order": reclaim.request.order}
                     if reclaim is not None else {"proactive": True})
        self.record("evict_start", job, side=side, bytes_to_free=release,
                    never_used_bytes_to_free=min(release, slot.never_used_bytes) if side == "kv" else 0,
                    **requester)
        if side == "kv":
            self.after(ticks(self.profile.kv_evict_s), self.finish_eviction, job, side, reclaim, self.now, release)
        else:
            self.after(ticks(self.profile.tool_save_s), self.saved, job, reclaim, self.now)

    def saved(self, job: Job, reclaim: Reclaim | None, started: int) -> None:
        self.record("checkpoint_saved", job)
        self.disk(job, "write", self.profile.tool_write_s, self.written, job, reclaim, started)

    def written(self, job: Job, reclaim: Reclaim | None, started: int) -> None:
        self.after(ticks(self.profile.tool_release_s), self.finish_eviction, job, "tool", reclaim, started)

    def finish_eviction(
        self, job: Job, side: Side, reclaim: Reclaim | None, started: int, release_bytes: int | None = None,
    ) -> None:
        slot = job.slots[side]
        assert slot.state == "evicting"
        release = slot.resident if release_bytes is None else release_bytes
        never_used_release = min(release, slot.never_used_bytes) if side == "kv" else 0
        remaining = slot.resident - release
        cleanup = 0
        if job.terminal_at is not None:
            cleanup = remaining
            self.set_slot(job, side, "closed", 0)
        else:
            self.set_slot(job, side, "idle" if remaining else "evicted", remaining)
        self.counters[f"{side}_eviction_ns"] += self.now - started
        job.counts["kv_never_used_evicted_bytes"] += never_used_release
        requester = {"proactive": True}
        if reclaim is not None:
            hold = min(release, reclaim.needed - reclaim.held)
            reclaim.held += hold
            reclaim.remaining -= 1
            requester_side = reclaim.request.side
            self.held[requester_side] += hold
            if requester_side != side:
                self.counters[f"{requester_side}_request_{side}_evictions"] += 1
            requester = {"requester_id": reclaim.request.job.id, "requester_side": requester_side,
                         "request_order": reclaim.request.order}
        self.record(
            "evict_finish", job, side=side, released_bytes=release + cleanup,
            never_used_released_bytes=never_used_release,
            **({"terminal_cleanup_bytes": cleanup} if cleanup else {}),
            duration_ns=self.now - started, **requester,
        )

    def disk(self, job: Job, direction: str, duration_s: float, after: Callable, *args) -> None:
        start = max(self.now, self.disk_free_at)
        duration = ticks(duration_s)
        self.disk_free_at = start + duration
        self.counters[f"checkpoint_{direction}_ns"] += duration
        self.counters["checkpoint_disk_queue_ns"] += start - self.now
        if direction == "read" and self.measure_memory:
            self.counters["queued_tool_read_byte_ns"] += job.slots["tool"].resident * (start - self.now)
        read_memory = {"restore_resident_bytes": job.slots["tool"].resident} if direction == "read" else {}
        self.record(
            "checkpoint_io_enqueue", job, direction=direction, start_ns=start,
            end_ns=self.disk_free_at, **read_memory,
        )
        self.schedule(self.disk_free_at, self.finish_disk, job, direction, after, args)

    def finish_disk(self, job: Job, direction: str, after: Callable, args: tuple) -> None:
        self.record("checkpoint_io_finish", job, direction=direction)
        after(*args)

    def start_restore(self, job: Job, target: int) -> None:
        resident = max(job.arrival.trace.tool_resident, self.profile.restore_peak)
        self.set_slot(job, "tool", "restoring", resident, target - resident)
        self.phase(job, "tool_restore")
        job.counts["tool_restores"] += 1
        self.record("tool_restore_start", job)
        self.disk(job, "read", self.profile.tool_read_s, self.read, job)

    def read(self, job: Job) -> None:
        self.after(ticks(self.profile.tool_restore_s), self.finish_restore, job)

    def finish_restore(self, job: Job) -> None:
        self.record("tool_restore_finish", job, duration_ns=self.now - job.phase_since)
        self.start_tool(job)

    def start_tool(self, job: Job) -> None:
        self.set_slot(job, "tool", "active", job.arrival.trace.tool_peak)
        self.phase(job, "tool_execute")
        self.record("tool_start", job, duration_ns=job.round.tool_ns, call_count=len(job.round.tools))
        self.after(job.round.tool_ns, self.finish_tool, job)

    def finish_tool(self, job: Job) -> None:
        self.set_slot(job, "tool", "idle", job.arrival.trace.tool_resident)
        job.slots["tool"].last_used = self.now
        job.counts["tool_calls_executed"] += len(job.round.tools)
        self.record("tool_finish", job)
        self.advance(job)

    def start_inference(self, job: Job, target: int, old_state: str, old_resident: int) -> None:
        prefix = self.prefix_tokens(job)
        token_bytes = self.profile.kv_bytes_per_token
        reused = min(prefix, old_resident // token_bytes) if old_state == "idle" else 0
        job.reprefill_tokens = prefix - reused if old_state in ("idle", "evicted") else 0
        job.counts["reused_prompt_tokens"] += reused
        resident = reused * token_bytes
        self.set_kv_reuse_limit(job, None)
        self.set_slot(job, "kv", "active", resident, target - resident)
        job.prefill_left = job.round.prompt - reused - job.reprefill_tokens
        job.decode_left = job.round.output
        self.record("kv_prepare", job, reuse_tokens=reused, restore_tokens=job.reprefill_tokens,
                    new_prefill_tokens=job.prefill_left)
        if job.reprefill_tokens:
            self.phase(job, "gpu_wait")
            self.reprefill.append(job)
        else:
            self.next_gpu_phase(job)

    def next_gpu_phase(self, job: Job) -> None:
        if job.prefill_left:
            self.phase(job, "gpu_wait")
            self.prefill.append(job)
        elif job.decode_left:
            self.phase(job, "gpu_wait")
            self.decode.append(job)
        else:
            self.finish_inference(job)

    def grow_kv(self, job: Job, tokens: int) -> None:
        slot = job.slots["kv"]
        delta = tokens * self.profile.kv_bytes_per_token
        self.set_slot(job, "kv", "active", slot.resident + delta, slot.reserved - delta)

    def resident_tokens(self, job: Job) -> int:
        return job.slots["kv"].resident // self.profile.kv_bytes_per_token

    def finish_inference(self, job: Job) -> None:
        slot = job.slots["kv"]
        assert slot.reserved == 0
        self.set_slot(job, "kv", "idle", slot.resident)
        slot.last_used = self.now
        rounds = job.arrival.trace.rounds
        prefix = self.timing.reusable_prefix(rounds[job.turn + 1]) if job.turn + 1 < len(rounds) else 0
        self.set_kv_reuse_limit(job, prefix * self.profile.kv_bytes_per_token)
        self.record(
            "kv_reuse_classified", job, source_turn=job.turn + 1,
            reusable_prefix_bytes=min(slot.resident, slot.reuse_limit_bytes),
            never_used_tail_bytes=slot.never_used_bytes,
        )
        job.counts["rounds_executed"] += 1
        self.record("inference_finish", job)
        if job.round.tools or job.round.tool_ns:
            self.submit(job, "tool")
        else:
            self.advance(job)

    def advance(self, job: Job) -> None:
        if job.turn + 1 == len(job.arrival.trace.rounds):
            self.terminal(job, "completed")
        else:
            job.turn += 1
            self.submit(job, "kv")

    def dispatch(self) -> None:
        if self.gpu_batch:
            return
        if self.reprefill:
            job = self.reprefill.popleft()
            tokens = job.reprefill_tokens
            self.gpu_batch = (job,)
            duration = 0
            for members in self.timing.prefill_chunks(self.resident_tokens(job), tokens):
                part_duration = self.timing.prefill_ns(members)
                if self.timing.prefill_extrapolated(members):
                    self.count_extrapolated("reprefill", 1, part_duration)
                duration += part_duration
                self.after(duration, self.finish_reprefill_chunk, job, members[0][1], tokens)
            self.reprefill_until = self.now + duration
            for pending in chain(self.prefill, self.decode, self.reprefill):
                pending.counts["gpu_wait_during_reprefill_ns"] += duration
            self.phase(job, "reprefill")
            self.counters["reprefill_gpu_ns"] += duration
            self.record("reprefill_start", job, tokens=tokens, duration_ns=duration)
        elif self.prefill and (not self.decode or self.last_batch == "decode"):
            self.start_batch("prefill")
        elif self.decode:
            self.start_batch("decode")

    def finish_reprefill_chunk(self, job: Job, tokens: int, total: int) -> None:
        self.grow_kv(job, tokens)
        job.counts["reprefill_tokens"] += tokens
        job.reprefill_tokens -= tokens
        if job.reprefill_tokens:
            return
        self.gpu_batch = ()
        self.record("reprefill_finish", job, tokens=total)
        self.next_gpu_phase(job)

    def count_extrapolated(self, kind: str, steps: int, duration: int) -> None:
        self.counters[f"{kind}_extrapolated_batches"] += steps
        self.counters[f"{kind}_extrapolated_gpu_ns"] += duration

    def prefill_batch(self) -> Iterator[tuple[Job, int]]:
        budget = self.profile.prefill_chunk_tokens
        for job in islice(self.prefill, self.profile.max_batch):
            added = min(job.prefill_left, budget)
            yield job, added
            if self.timing.resource is not None:
                budget -= added
                if not budget:
                    break

    def start_batch(self, kind: str) -> None:
        queue = self.prefill if kind == "prefill" else self.decode
        if kind == "prefill":
            batch, tokens = zip(*self.prefill_batch())
        else:
            batch = tuple(islice(queue, self.profile.max_batch))
        for job in batch:
            head = queue.popleft()
            assert head is job
            self.phase(job, kind)
        size = len(batch)
        extrapolated = (0, 0)
        if kind == "prefill":
            members = tuple((self.resident_tokens(job), added) for job, added in zip(batch, tokens))
            finishing = sum(added == job.prefill_left and self.timing.first_from_prefill(job.round)
                            for job, added in zip(batch, tokens))
            duration = self.timing.prefill_ns(members, finishing)
            if self.timing.prefill_extrapolated(members):
                extrapolated = (1, duration)
            steps = 1
        else:
            contexts = tuple(self.resident_tokens(job) + 1 for job in batch)
            total_context = sum(contexts)
            steps = min(job.decode_left for job in batch)
            if self.prefill or self.decode:
                steps = 1
            elif self.events:
                steps = self.timing.decode_steps_before(size, total_context, steps, self.events[0][0] - self.now)
            duration = self.timing.decode_span_ns(size, total_context, steps)
            extrapolated = self.timing.decode_extrapolated(contexts, steps, duration)
            tokens = (steps,) * size
        self.gpu_batch = batch
        self.last_batch = kind
        self.counters[f"{kind}_batches"] += steps
        self.counters[f"{kind}_gpu_ns"] += duration
        self.counters[f"max_{kind}_batch"] = max(self.counters[f"max_{kind}_batch"], size)
        if extrapolated[0]:
            self.count_extrapolated(kind, *extrapolated)
        details = {}
        if self.timing.resource is not None:
            details = dict(context_tokens=[p for p, _ in members] if kind == "prefill" else list(contexts),
                           extrapolated_steps=extrapolated[0], extrapolated_ns=extrapolated[1])
            if kind == "prefill":
                details["first_output_tokens"] = finishing
        self.record("batch_start", batch=kind, job_ids=[job.id for job in batch],
                    tokens=list(tokens), steps=steps, duration_ns=duration, **details)
        self.after(duration, self.finish_batch, kind, batch, tokens)

    def finish_batch(self, kind: str, batch: tuple[Job, ...], tokens: tuple[int, ...]) -> None:
        self.gpu_batch = ()
        for job, amount in zip(batch, tokens):
            self.grow_kv(job, amount)
            if kind == "prefill":
                job.prefill_left -= amount
                job.counts["prefill_tokens"] += amount
                if not job.prefill_left and self.timing.first_from_prefill(job.round):
                    job.decode_left -= 1
                    job.counts["decode_tokens"] += 1
                    job.counts["first_tokens_from_prefill"] += 1
            else:
                job.decode_left -= amount
                job.counts["decode_tokens"] += amount
        self.record("batch_finish", batch=kind, job_ids=[job.id for job in batch], tokens=list(tokens))
        for job in batch:
            self.next_gpu_phase(job)

    def replay(
        self, until: int | None = None, *, admission: Callable[[], None] | None = None,
        stop_when: Callable[[], bool] | None = None,
    ) -> bool:
        """Advance through events, returning false if a cutoff interrupts the replay."""
        admit = self.admit if admission is None else admission
        while True:
            while self.events and self.events[0][0] == self.now:
                _, _, _, callback, args = heapq.heappop(self.events)
                callback(*args)
            admit()
            if stop_when is not None and stop_when():
                return False
            if self.events and self.events[0][0] == self.now:
                continue
            self.dispatch()
            if not self.events:
                return True
            end = self.events[0][0]
            cutoff = until is not None and end > until
            if cutoff:
                end = until
            if self.measure_memory:
                elapsed = end - self.now
                kv = sum(job.slots["kv"].resident for job in self.gpu_batch)
                productive_kv = kv if self.gpu_batch and self.gpu_batch[0].phase != "reprefill" else 0
                self.counters["resident_byte_ns"] += (self.resident["kv"] + self.resident["tool"]) * elapsed
                self.counters["active_byte_ns"] += (kv + self.tool_inflight_bytes) * elapsed
                self.counters["productive_byte_ns"] += (productive_kv + self.tool_active_bytes) * elapsed
                self.counters["kv_never_used_byte_ns"] += self.kv_never_used_bytes * elapsed
            self.now = end
            if cutoff:
                return False

    def run(self, *, admission: Callable[[], None] | None = None) -> RunResult:
        if admission is None and self.policy.queues_programs:
            raise ValueError(
                "oracle policies require an explicit admission controller; use search_variant or replay_candidate"
            )
        self.replay(admission=admission)
        while self.program_queue:
            assert self.active_programs
            self.fail_blocked_requests()
            self.replay(admission=admission)
        self.finish_replay()
        if self.measure_memory:
            self.counters["active_byte_ns"] -= self.counters["queued_tool_read_byte_ns"]
        return RunResult(self.jobs, dict(self.counters), dict(self.peaks), self.now)

    def fail_blocked_requests(self) -> None:
        blocked = [request for queue in self.waiting.values() for request in queue]
        assert not self.reclaims and not (self.prefill or self.decode or self.reprefill or self.gpu_batch)
        assert {request.job.id for request in blocked} == {
            job.id for job in self.jobs
            if job.terminal_at is None and (not self.policy.queues_programs or job.id in self.active_programs)
        }
        # Diagnose every blocked head before terminal cleanup frees any memory.
        for request in blocked:
            self.record(
                "no_progress", request.job, side=request.side, target_bytes=self.target(request),
                last_block=request.last_block,
                queue_head_job_id=self.waiting[self.queue_for(request.side)][0].job.id,
                **self.request_wait(request),
            )
        for request in blocked:
            self.terminal(request.job, f"{request.side}_no_progress")
        for queue in self.waiting.values():
            queue.clear()

    def finish_replay(self) -> None:
        self.fail_blocked_requests()
        assert not self.program_queue and not self.active_programs
        assert all(self.charged(side) == 0 for side in SIDES)
        self.record("drained")
