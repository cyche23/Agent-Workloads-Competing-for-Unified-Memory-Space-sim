"""Resolve disjoint trace pools and sample reproducible mixed workloads."""

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from fractions import Fraction

from .config import WorkloadConfig
from .engine import Arrival
from .trace import Trace

SAMPLER_VERSION = 1


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode("ascii")).hexdigest()


@dataclass(frozen=True)
class Sampling:
    workload: WorkloadConfig
    pools: tuple[tuple[Trace, ...], ...]
    weights: tuple[Fraction, ...]
    class_ids: dict[str, str]
    fingerprint: str

    def quotas(self, concurrency: int) -> tuple[int, ...]:
        shares = [weight * concurrency for weight in self.weights]
        counts = [share.numerator // share.denominator for share in shares]
        order = sorted(range(len(shares)), key=lambda index: (-(shares[index] - counts[index]), index))
        for index in order[:concurrency - sum(counts)]:
            counts[index] += 1
        return tuple(counts)

    def summary(self) -> dict:
        return {
            "workload_name": self.workload.name,
            "workload_fingerprint": self.fingerprint,
            "sampler_version": SAMPLER_VERSION,
            "replacement": self.workload.replacement,
            "groups": [
                {"name": group.name, "normalized_weight": str(weight),
                 "trace_ids": [trace.instance for trace in pool]}
                for group, weight, pool in zip(self.workload.groups, self.weights, self.pools)
            ],
        }

    def sample(self, concurrency: int, seed: int) -> tuple[tuple[Arrival, ...], tuple[str, ...]]:
        selected = []
        for group, pool, count in zip(self.workload.groups, self.pools, self.quotas(concurrency)):
            if not self.workload.replacement and count > len(pool):
                raise ValueError(f"group {group.name}: quota {count} exceeds pool size {len(pool)} "
                                 f"at concurrency {concurrency} without replacement")
            rng = random.Random(digest([SAMPLER_VERSION, seed, concurrency, "group", group.name]))
            traces = ([pool[rng.randrange(len(pool))] for _ in range(count)] if self.workload.replacement
                      else rng.sample(pool, count))
            selected.extend((trace, group.name) for trace in traces)
        random.Random(digest([SAMPLER_VERSION, seed, concurrency, "shuffle"])).shuffle(selected)
        return (tuple(Arrival(index + 1, trace) for index, (trace, _) in enumerate(selected)),
                tuple(name for _, name in selected))


def resolve_sampling(workload: WorkloadConfig, traces: tuple[Trace, ...], provenance: dict) -> Sampling:
    workload.validate()
    if len({trace.instance for trace in traces}) != len(traces):
        raise ValueError("trace IDs must be unique")
    manifests = provenance.get("trace_manifests", {})
    class_ids = provenance.get("trace_class_ids", {})
    known_ids = {trace.instance for trace in traces}
    known_classes = set(class_ids.values())
    pools, seen = [], set()
    for group in workload.groups:
        for ids, known, label in ((group.trace_ids, known_ids, "trace"),
                                  (group.class_ids, known_classes, "class")):
            unknown = set(ids or ()).difference(known)
            if unknown:
                raise ValueError(f"group {group.name}: unknown {label} IDs {sorted(unknown)}")
        pool = tuple(trace for trace in traces
                     if (group.trace_ids is None or trace.instance in group.trace_ids)
                     and (group.class_ids is None or class_ids.get(trace.instance) in group.class_ids)
                     and all(manifests.get(trace.instance, {}).get(key) == value
                             for key, value in group.match.items()))
        if not pool:
            raise ValueError(f"group {group.name}: empty candidate pool")
        members = {trace.instance for trace in pool}
        overlap = seen.intersection(members)
        if overlap:
            raise ValueError(f"group {group.name}: overlapping trace IDs {sorted(overlap)}")
        seen.update(members)
        pools.append(pool)
    weights = tuple(Fraction(str(group.weight)) for group in workload.groups)
    total = sum(weights)
    weights = tuple(weight / total for weight in weights)
    identity = {
        "sampler_version": SAMPLER_VERSION, "replacement": workload.replacement,
        "groups": [{"name": group.name, "weight": str(weight),
                    "traces": [asdict(trace) for trace in pool],
                    "class_ids": [class_ids.get(trace.instance) for trace in pool]}
                   for group, weight, pool in zip(workload.groups, weights, pools)],
        "source_sha256": sorted(provenance.get("source_sha256", {}).values()),
    }
    return Sampling(workload, tuple(pools), weights, class_ids, digest(identity))
