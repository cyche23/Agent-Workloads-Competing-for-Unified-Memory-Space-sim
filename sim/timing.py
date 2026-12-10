"""GPU service time for a batch and its single-request estimates."""

from dataclasses import dataclass
import json
from math import ceil, isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

if TYPE_CHECKING:
    from .config import Profile
    from .trace import Round

TICKS_PER_SECOND = 10**9
PrefillMembers = tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class ModelGeometry:
    weight_bytes: int
    dense_parameters: int
    attention_flops_per_pair: int
    query_tile_tokens: int

    def validate(self) -> None:
        if any(type(value) is not int or value <= 0 for value in (
            self.weight_bytes, self.dense_parameters, self.attention_flops_per_pair, self.query_tile_tokens,
        )):
            raise ValueError("model geometry values must be positive integers")


@dataclass(frozen=True)
class DecodeBand:
    weight_bytes_per_s: float
    kv_bytes_per_s: float
    kv_knee_bytes: int

    def validate(self) -> None:
        if not all(isfinite(x) and x > 0 for x in (self.weight_bytes_per_s, self.kv_bytes_per_s)):
            raise ValueError("decode bandwidths must be finite and positive")
        if type(self.kv_knee_bytes) is not int or self.kv_knee_bytes < 0:
            raise ValueError("decode KV knee must be a nonnegative byte count")


@dataclass(frozen=True)
class ResourceTiming:
    calibration_id: str
    calibration_accepted: bool
    reference_model: ModelGeometry
    reference_kv_bytes_per_token: int
    prefill_overhead_s: float
    dense_flops_per_s: float
    causal_s_per_flop: float
    prefix_first_s_per_token: float
    prefix_extra_s_per_token: float
    final_s_per_request: float
    decode_bands: tuple[DecodeBand, DecodeBand, DecodeBand]
    model: ModelGeometry | None = None
    compute_scale: float = 1.0
    bandwidth_scale: float = 1.0
    reference_chunks: tuple[int, ...] = (512, 1024, 2048)
    reference_max_batch: int = 8
    reference_max_context: int = 40960
    reference_kv_pool_tokens: int = 105472
    reference_min_prefill_tokens: int = 16
    reference_min_decode_context: int = 512

    @property
    def geometry(self) -> ModelGeometry:
        return self.model or self.reference_model

    def validate(self) -> None:
        if not isinstance(self.calibration_id, str) or not self.calibration_id.strip():
            raise ValueError("resource timing requires a calibration ID")
        if type(self.calibration_accepted) is not bool:
            raise ValueError("resource timing calibration_accepted must be a bool")
        self.reference_model.validate()
        if self.model is not None:
            self.model.validate()
        if not self.reference_chunks or any(type(x) is not int or x <= 0 for x in (
            *self.reference_chunks, self.reference_kv_bytes_per_token, self.reference_max_batch,
            self.reference_max_context, self.reference_kv_pool_tokens, self.reference_min_prefill_tokens,
            self.reference_min_decode_context,
        )):
            raise ValueError("calibration bounds must be positive integers")
        if not all(isfinite(x) and x > 0 for x in (self.compute_scale, self.bandwidth_scale, self.dense_flops_per_s)):
            raise ValueError("device scales and dense FLOP rate must be finite and positive")
        if not all(isfinite(x) and x >= 0 for x in (
            self.prefill_overhead_s, self.causal_s_per_flop, self.prefix_first_s_per_token,
            self.prefix_extra_s_per_token, self.final_s_per_request,
        )):
            raise ValueError("prefill timing coefficients must be finite and nonnegative")
        if len(self.decode_bands) != 3 or any(not isinstance(band, DecodeBand) for band in self.decode_bands):
            raise ValueError("resource timing requires decode bands for batch 1–2, 3–5 and 6+")
        for band in self.decode_bands:
            band.validate()


@dataclass(frozen=True)
class PrefillEstimate:
    duration_ns: int
    extrapolated: bool
    approximate_shape: bool


def load_resource_timing(path: Path) -> ResourceTiming:
    data = json.loads(path.read_text(encoding="utf-8"))
    data["reference_model"] = ModelGeometry(**data["reference_model"])
    if data.get("model") is not None:
        data["model"] = ModelGeometry(**data["model"])
    data["decode_bands"] = tuple(DecodeBand(**band) for band in data["decode_bands"])
    data["reference_chunks"] = tuple(data["reference_chunks"])
    resource = ResourceTiming(**data)
    resource.validate()
    return resource


class Timing:
    def __init__(self, profile: "Profile"):
        self.profile = profile
        self.resource = resource = profile.resource_timing
        if resource is None:
            return

        model = resource.geometry
        self.dense_ns_per_token = TICKS_PER_SECOND * (2 * model.dense_parameters) / (
            resource.dense_flops_per_s * resource.compute_scale
        )
        self.tile = model.query_tile_tokens
        self.causal_ns_per_pair = (
            TICKS_PER_SECOND * resource.causal_s_per_flop * model.attention_flops_per_pair / resource.compute_scale
        )
        # The archive identifies a combined prefix cost at the reference device.
        reference_model = resource.reference_model
        prefix_compute_ratio = (model.attention_flops_per_pair * model.query_tile_tokens
                                / (reference_model.attention_flops_per_pair * reference_model.query_tile_tokens))
        prefix_io_ratio = profile.kv_bytes_per_token / resource.reference_kv_bytes_per_token
        prefix_scale = TICKS_PER_SECOND * max(prefix_compute_ratio / resource.compute_scale,
                                              prefix_io_ratio / resource.bandwidth_scale)
        self.first_tile_ns_per_token = resource.prefix_first_s_per_token * prefix_scale
        self.extra_tile_ns_per_token = resource.prefix_extra_s_per_token * prefix_scale
        self.prefill_overhead_ns = resource.prefill_overhead_s * TICKS_PER_SECOND
        self.final_ns = resource.final_s_per_request * TICKS_PER_SECOND / resource.compute_scale
        self.decode_coefficients = tuple(
            (
                max(1, ceil(TICKS_PER_SECOND * model.weight_bytes / (band.weight_bytes_per_s * resource.bandwidth_scale))),
                ceil(TICKS_PER_SECOND * profile.kv_bytes_per_token / (band.kv_bytes_per_s * resource.bandwidth_scale)),
                (band.kv_knee_bytes + profile.kv_bytes_per_token - 1) // profile.kv_bytes_per_token,
            )
            for band in resource.decode_bands
        )
        self.off_reference = (
            model != resource.reference_model or profile.kv_bytes_per_token != resource.reference_kv_bytes_per_token
            or resource.compute_scale != 1 or resource.bandwidth_scale != 1
            or profile.prefill_chunk_tokens not in resource.reference_chunks
        )

    def reusable_prefix(self, round_: "Round") -> int:
        prefix = int(round_.prefix * self.profile.prefix_fraction)
        if self.first_from_prefill(round_):
            return min(prefix, round_.prompt - 1)
        return prefix

    def first_from_prefill(self, round_: "Round") -> bool:
        return self.resource is not None and round_.prompt > 0 and round_.output > 0

    def decode_steps(self, round_: "Round") -> int:
        return round_.output - self.first_from_prefill(round_)

    def peak_kv_bytes(self, round_: "Round") -> int:
        return (round_.prompt + self.decode_steps(round_)) * self.profile.kv_bytes_per_token

    def prefill_ns(self, members: PrefillMembers, finishing: int = 0) -> int:
        added = sum(new for _, new in members)
        if self.resource is None:
            return max(1, ceil(TICKS_PER_SECOND * added / self.profile.prefill_tps[len(members) - 1]))
        causal_pairs = sum(new * (new + 1) // 2 for _, new in members)
        prefix = sum(cached for cached, _ in members)
        extra_tiles = sum(cached * ((new - 1) // self.tile) for cached, new in members)
        dense_ns = max(self.decode_coefficients[0][0], added * self.dense_ns_per_token)
        return ceil(self.prefill_overhead_ns + dense_ns + self.causal_ns_per_pair * causal_pairs
                    + self.first_tile_ns_per_token * prefix + self.extra_tile_ns_per_token * extra_tiles
                    + self.final_ns * finishing)

    def prefill_from_totals(self, batch: int, new_tokens: int, total_context: int,
                            *, finishing: int = 0) -> PrefillEstimate:
        if any(type(x) is not int for x in (batch, new_tokens, total_context, finishing)) or not (
            1 <= batch <= self.profile.max_batch and batch <= new_tokens <= total_context and 0 <= finishing <= batch
        ):
            raise ValueError("invalid prefill batch totals")
        prefix, prefix_remainder = divmod(total_context - new_tokens, batch)
        new, new_remainder = divmod(new_tokens, batch)
        members = tuple((prefix + (i < prefix_remainder), new + (i < new_remainder)) for i in range(batch))
        return PrefillEstimate(self.prefill_ns(members, finishing), self.prefill_extrapolated(members), batch > 1)

    def prefill_extrapolated(self, members: PrefillMembers) -> bool:
        resource = self.resource
        if resource is None:
            return False
        return (self.off_reference or len(members) > resource.reference_max_batch
                or sum(p + n for p, n in members) > resource.reference_kv_pool_tokens
                or sum(n for _, n in members) > self.profile.prefill_chunk_tokens
                or any(p + n > resource.reference_max_context or n < resource.reference_min_prefill_tokens
                       for p, n in members))

    def prefill_chunks(self, prefix: int, tokens: int) -> Iterator[PrefillMembers]:
        chunk = self.profile.prefill_chunk_tokens if self.resource else max(1, tokens)
        for offset in range(0, tokens, chunk):
            yield ((prefix + offset, min(chunk, tokens - offset)),)

    def decode_band(self, batch: int) -> tuple[int, int, int]:
        return self.decode_coefficients[(batch >= 3) + (batch >= 6)]

    def decode_span_ns(self, batch: int, context: int, steps: int = 1) -> int:
        """Sum integer step times. Context includes the positions written in step one."""
        if self.resource is None:
            step = max(1, ceil(TICKS_PER_SECOND * batch / self.profile.decode_tps[batch - 1]))
            return step * steps
        base, slope, knee = self.decode_band(batch)
        first = min(steps, max(0, (knee - context + batch - 1) // batch))
        count = steps - first
        kv_tokens = count * (context + batch * first - knee) + batch * count * (count - 1) // 2
        return base * steps + slope * kv_tokens

    def decode_steps_before(self, batch: int, context: int, limit: int, budget_ns: int) -> int:
        if self.resource is None:
            return min(limit, max(1, budget_ns // self.decode_span_ns(batch, context)))
        # An already-dispatched step can finish after the next external event.
        low, high = 1, limit
        while low < high:
            middle = (low + high + 1) // 2
            if self.decode_span_ns(batch, context, middle) <= budget_ns:
                low = middle
            else:
                high = middle - 1
        return low

    def decode_extrapolated(self, contexts: tuple[int, ...], steps: int, duration_ns: int) -> tuple[int, int]:
        resource = self.resource
        if resource is None:
            return 0, 0
        batch, total = len(contexts), sum(contexts)
        if self.off_reference or batch > resource.reference_max_batch:
            return steps, duration_ns
        first = max(0, resource.reference_min_decode_context - min(contexts))
        end = min(steps, resource.reference_max_context - max(contexts) + 1,
                  (resource.reference_kv_pool_tokens - total) // batch + 1)
        covered = max(0, end - first)
        return steps - covered, duration_ns - self.decode_span_ns(batch, total + first * batch, covered)

    def single_request_ns(self, prefix: int, prefill: int, decode: int, *, emits_first: bool) -> int:
        if self.resource is None:
            return (ceil(TICKS_PER_SECOND * prefill / self.profile.prefill_tps[0])
                    + ceil(TICKS_PER_SECOND * decode / self.profile.decode_tps[0]))
        prefill_ns = 0
        for members in self.prefill_chunks(prefix, prefill):
            cached, added = members[0]
            prefill_ns += self.prefill_ns(members, int(emits_first and cached + added == prefix + prefill))
        return prefill_ns + self.decode_span_ns(1, prefix + prefill + 1, decode)
