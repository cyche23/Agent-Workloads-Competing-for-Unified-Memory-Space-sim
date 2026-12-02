import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from sim._trace_contract import class_id_for, json_sha256
from sim.config import Sources
from sim.trace import load_traces


class TraceTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.index = self.root / "dataset.json"
        self.index.write_text(json.dumps({"schema_version": 1, "trace_ids": ["sampled", "calibrated", "chat"]}))
        self.rounds = [
            {"turn": 1, "request_id": "r1", "prompt_tokens": 8, "output_tokens": 2, "prefix_tokens": 0},
            {"turn": 2, "request_id": "r2", "prompt_tokens": 14, "output_tokens": 1, "prefix_tokens": 10},
            {"turn": 3, "request_id": "r3", "prompt_tokens": 15, "output_tokens": 2, "prefix_tokens": None},
        ]
        self.tools = [
            self.call("b", "r1", 200, 400), self.call("a", "r1", 100, 300),
            self.call("c", "r1", 500, 600), self.call("d", "r2", 800, 810),
        ]
        self.samples = [
            {"at_ns": at, "memory_bytes": memory}
            for at, memory in [(0, 9), (150, 17), (250, 20), (400, 9), (450, 11), (500, 14), (820, 11)]
        ]
        self.sample_memory = {
            "mode": "samples", "metric": "bytes", "method": "test sampling", "source": "test fixture",
        }
        self.add_trace("sampled", self.sample_memory, self.tools, self.samples)
        self.add_trace("calibrated", {
            **self.sample_memory, "mode": "calibrated", "resident_bytes": 4, "peak_bytes": 6,
        }, [self.tools[0]])
        self.add_trace("chat", {"mode": "none"})

    @staticmethod
    def call(call_id, request, start, end):
        return {
            "name": "test-tool", "call_id": call_id, "request_id": request, "start_ns": start, "end_ns": end,
        }

    def write_lines(self, trace, filename, rows):
        path = self.root / "traces" / trace / filename
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def add_trace(self, trace, memory, tools=(), samples=None):
        directory = self.root / "traces" / trace
        directory.mkdir(parents=True)
        manifest = {
            "trace_id": trace, "historical_status": "finished", "framework": "test",
            "environment": trace, "model": "test-model", "token_count_source": "api_usage",
            "prefix_source": "token_match", "exporter_version": "test", "source": "test fixture",
            "memory": memory,
        }
        (directory / "manifest.json").write_text(json.dumps(manifest))
        self.write_lines(trace, "inference.jsonl", self.rounds)
        self.write_lines(trace, "tools.jsonl", tools)
        if samples is not None:
            self.write_lines(trace, "memory.jsonl", samples)

    def test_join_union_resident_peak_and_prefix(self):
        (trace,), provenance = load_traces(Sources(self.root, ("sampled",)))
        self.assertEqual((trace.tool_resident, trace.tool_peak), (10, 20))
        self.assertEqual((trace.idle_samples, trace.active_samples, trace.uncovered_tools), (4, 3, 1))
        self.assertEqual([round_.prefix for round_ in trace.rounds], [0, 10, 0])
        self.assertEqual(trace.unknown_prefix_rounds, 1)
        self.assertEqual([round_.tool_ns for round_ in trace.rounds], [400, 10, 0])
        self.assertEqual([call.action_id for call in trace.rounds[0].tools], ["a", "b", "c"])
        self.assertEqual(provenance["schema_version"], 1)
        self.assertEqual(list(provenance["trace_manifests"]), ["sampled"])
        self.assertEqual(len(provenance["source_sha256"]), 5)
        for path, digest in provenance["source_sha256"].items():
            self.assertEqual(digest, hashlib.sha256(Path(path).read_bytes()).hexdigest())

    def test_order_and_memory_modes(self):
        traces, _ = load_traces(Sources(self.root))
        self.assertEqual([trace.instance for trace in traces], ["sampled", "calibrated", "chat"])
        (chat, calibrated), _ = load_traces(Sources(self.root, ("chat", "calibrated")))
        self.assertEqual((chat.tool_memory_mode, chat.tool_resident, chat.tool_peak), ("none", 0, 0))
        self.assertEqual(
            (calibrated.tool_memory_mode, calibrated.tool_resident, calibrated.tool_peak),
            ("calibrated", 4, 6),
        )
        self.assertIsNone(calibrated.uncovered_tools)
        self.assertIsNone(calibrated.active_samples)
        self.assertIsNone(calibrated.idle_samples)

    def test_unsupported_version_or_invalid_selection_fails(self):
        with self.assertRaisesRegex(ValueError, "unknown trace IDs"):
            load_traces(Sources(self.root, ("missing",)))
        with self.assertRaisesRegex(ValueError, "duplicate trace IDs"):
            load_traces(Sources(self.root, ("chat", "chat")))
        with self.assertRaisesRegex(ValueError, "class selection requires Agent Trace v2"):
            load_traces(Sources(self.root, class_ids=("chat",)))
        self.index.write_text(json.dumps({"schema_version": 3, "trace_ids": ["chat"]}))
        with self.assertRaisesRegex(ValueError, "dataset.json: unsupported schema_version 3"):
            load_traces(Sources(self.root))

    def classify_fixture(self):
        source_dir = self.root / "traces"
        names = ("sampled", "calibrated", "chat")
        groups = {}
        trace_to_class = {}
        for name in names:
            identity = {
                "tool_environment_id": "text" if name == "chat" else "worker",
                "agent_harness_id": "harness-v1", "model": "test-model",
                "tokenizer": "tokenizer-v1/template-v1",
            }
            class_id = class_id_for(identity)
            trace_to_class[name] = class_id
            group = groups.setdefault(class_id, {"class_id": class_id, **identity, "trace_ids": []})
            group["trace_ids"].append(name)
            directory = self.root / class_id / "traces"
            directory.mkdir(parents=True, exist_ok=True)
            trace_dir = (source_dir / name).rename(directory / name)
            manifest = trace_dir / "manifest.json"
            manifest.write_text(json.dumps({**json.loads(manifest.read_text()), **identity}))
        for class_id, group in groups.items():
            group["shared_prefix"] = (
                {"status": "exact", "tokens": 2, "sha256": json_sha256([1, 2])}
                if len(group["trace_ids"]) > 1 else {"status": "insufficient_traces", "tokens": None}
            )
            (self.root / class_id / "class.json").write_text(json.dumps(group))
        self.index.write_text(json.dumps({
            "schema_version": 2, "traces": [{"trace_id": name, "class_id": trace_to_class[name]} for name in names],
        }))
        return trace_to_class

    def test_class_and_trace_selection_order_and_provenance(self):
        mapping = self.classify_fixture()
        worker, chat = mapping["sampled"], mapping["chat"]
        traces, _ = load_traces(Sources(self.root, class_ids=(chat, worker)))
        self.assertEqual([trace.instance for trace in traces], ["sampled", "calibrated", "chat"])
        traces, _ = load_traces(Sources(self.root, class_ids=(worker,)))
        self.assertEqual([trace.instance for trace in traces], ["sampled", "calibrated"])
        traces, _ = load_traces(Sources(self.root, ("calibrated", "sampled"), (worker,)))
        self.assertEqual([trace.instance for trace in traces], ["calibrated", "sampled"])
        (trace,), provenance = load_traces(Sources(self.root, ("calibrated",), (worker,)))
        self.assertEqual(trace.rounds[0].prefix, 0)
        self.assertEqual(provenance["trace_class_ids"], {"calibrated": worker})
        self.assertEqual(provenance["trace_classes"][worker]["trace_ids"], ["sampled", "calibrated"])
        self.assertEqual(provenance["trace_classes"][worker]["shared_prefix"]["tokens"], 2)
        self.assertIn(str(self.root / worker / "class.json"), provenance["source_sha256"])
        self.assertNotIn(str(self.root / chat / "class.json"), provenance["source_sha256"])

    def test_invalid_class_selection_and_membership_fail(self):
        worker = self.classify_fixture()["sampled"]
        with self.assertRaisesRegex(ValueError, "unknown class IDs"):
            load_traces(Sources(self.root, class_ids=("unknown",)))
        with self.assertRaisesRegex(ValueError, "duplicate class IDs"):
            load_traces(Sources(self.root, class_ids=(worker, worker)))
        with self.assertRaisesRegex(ValueError, "outside selected classes"):
            load_traces(Sources(self.root, ("chat",), (worker,)))
        path = self.root / worker / "class.json"
        metadata = json.loads(path.read_text())
        metadata["trace_ids"] = ["sampled"]
        path.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "class members differ from dataset index"):
            load_traces(Sources(self.root))

    def test_invalid_shared_prefix_length_and_trace_identity_fail(self):
        worker = self.classify_fixture()["sampled"]
        path = self.root / worker / "class.json"
        metadata = json.loads(path.read_text())
        metadata["shared_prefix"]["tokens"] = 9
        path.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "shared prefix is longer than the first prompt"):
            load_traces(Sources(self.root, ("sampled",)))
        metadata["shared_prefix"]["tokens"] = 2
        path.write_text(json.dumps(metadata))
        manifest_path = self.root / worker / "traces" / "sampled" / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["agent_harness_id"] = "wrong-harness"
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "trace identity differs from its class"):
            load_traces(Sources(self.root, ("sampled",)))

    def test_orphan_tool_action_fails_import(self):
        self.write_lines("sampled", "tools.jsonl", [self.call("a", "unknown", 1, 2)])
        with self.assertRaisesRegex(ValueError, "sampled/tools.jsonl:1:.*unknown request"):
            load_traces(Sources(self.root))

    def test_duplicate_tool_id_and_cross_round_overlap_fail(self):
        for tools, message in [
            ([self.tools[0], self.tools[0]], "duplicate tool call ID"),
            ([self.call("a", "r1", 100, 300), self.call("b", "r2", 200, 400)], "before its round"),
        ]:
            with self.subTest(message=message):
                self.write_lines("sampled", "tools.jsonl", tools)
                with self.assertRaisesRegex(ValueError, message):
                    load_traces(Sources(self.root))

    def test_inference_interval_and_token_validation(self):
        for rows, message in [
            ([dict(self.rounds[0], start_ns=0, end_ns=100), dict(self.rounds[1], start_ns=99, end_ns=110)],
             "overlaps an earlier round"),
            ([dict(self.rounds[0], prompt_tokens=True)], "prompt_tokens: expected a nonnegative integer"),
            (self.rounds[:1] + [dict(self.rounds[1], prefix_tokens=11)], "exceeds the reusable context"),
            ([dict(self.rounds[0], start_ns=0)], "end_ns: expected a nonnegative integer"),
        ]:
            with self.subTest(message=message):
                self.write_lines("chat", "inference.jsonl", rows)
                with self.assertRaisesRegex(ValueError, message):
                    load_traces(Sources(self.root, ("chat",)))

    def test_sampled_memory_requires_both_classes(self):
        self.write_lines("sampled", "memory.jsonl", self.samples[1:3])
        with self.assertRaisesRegex(ValueError, "sampled/memory.jsonl:.*both active and idle samples"):
            load_traces(Sources(self.root))


if __name__ == "__main__":
    unittest.main()
