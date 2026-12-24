import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from leaderboard import build, publish


MINI_TASKS = list(build.PRESETS["mini"]["tasks"])


def usage(input_tokens=100, cached=20, output=10, **extra):
    return {
        "input_tokens": input_tokens,
        "cached_input_tokens": cached,
        "output_tokens": output,
        **extra,
    }


class PublishTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.batches = self.base / "batches"
        self.batches.mkdir()
        self.results = self.base / "results.json"

    def make_batch(self, *, backend="yosys", hash_id="abcd", results=None, config=None):
        batch_dir = self.batches / f"bench-20261224-000000-{hash_id}-batch"
        batch_dir.mkdir()
        agent = {
            "name": "codex",
            "model": "gpt-6.3-astra",
            "codex": {"extra_args": ["--effort", "high"]},
        }
        base_config = {
            "agent": "codex",
            "cost_backend": backend,
            "hw_lang": "spinal",
            "model": "gpt-6.3-astra",
            "plan_first": False,
        }
        base_config.update(config or {})
        if results is None:
            run_id = f"bench-20261224-000000-{hash_id}-nettle-sha256"
            results = [
                {"task": "nettle-sha256", "run_id": run_id, "status": "passed",
                 "reference_cycles": 200, "cfu_cycles": 100, "num_cells": 10_000,
                 "usage": usage()},
                {"task": "tarfind", "run_id": f"run-tarfind", "status": "failed",
                 "reason": "speedup_floor", "usage": usage()},
                {"task": "wikisort", "run_id": "run-wikisort", "status": "invalid",
                 "reason": "src/libwikisort.c: immutable initialise_benchmark() body was modified",
                 "budget_exhausted": True, "forced_grade": True,
                 "grade_trigger": "budget_exhausted", "usage": usage()},
                {"task": "xgboost", "run_id": "run-xgboost", "status": "agent_error",
                 "reason": "budget_exhausted",
                 "usage": usage(budget_exhausted=True)},
                {"task": "picojpeg", "run_id": "run-picojpeg", "status": "timeout",
                 "reason": "timeout", "soft_landing_reason": "co_design_unchanged",
                 "usage": usage()},
            ]
        recipe_run_id = results[0].get("run_id")
        if isinstance(recipe_run_id, str) and recipe_run_id:
            run_dir = self.batches / recipe_run_id
            run_dir.mkdir(exist_ok=True)
            (run_dir / "recipe.json").write_text(json.dumps({"agent": agent}))
        summary = {
            "schema": "cfubench-benchmark/1",
            "batch_id": batch_dir.name.removesuffix("-batch"),
            "status": "failed",
            "cancelled": False,
            "counts": {"queued": 0, "running": 0, "total": 5},
            "preset": "mini",
            "tasks": MINI_TASKS,
            "repeats": 1,
            "config": base_config,
            "results": results,
        }
        (batch_dir / "summary.json").write_text(json.dumps(summary))
        return batch_dir

    def test_resolve_batch_by_hash_and_id(self):
        batch_dir = self.make_batch(hash_id="94d2")
        for ref in ("94d2", "bench-20261224-000000-94d2", batch_dir):
            with self.subTest(ref=ref):
                self.assertEqual(publish.resolve_batch(ref, self.batches), batch_dir.resolve())
        with self.assertRaisesRegex(ValueError, "no benchmark batch"):
            publish.resolve_batch("zzzz", self.batches)

    def test_publish_derives_scores_usage_and_failure_annotations(self):
        batch_dir = self.make_batch()
        outcome = publish.publish_batch(
            batch_dir, batch_root=self.batches, results_path=self.results,
            build_site=False,
        )
        self.assertTrue(outcome["written"])
        self.assertFalse(outcome["replaced"])
        self.assertEqual(outcome["identity"], {
            "model": "GPT-6.3 Astra", "provider": "OpenAI", "agent": "codex",
            "language": "spinal", "reasoning_effort": "high", "plan_first": False,
        })
        self.assertAlmostEqual(outcome["score"], 50 / 1.1 * 4 / 19)
        self.assertEqual(outcome["passed"], 1)
        saved = json.loads(self.results.read_text())
        entry = saved["naive_yosys"]["mini"][0]
        self.assertEqual(entry["model"], "GPT-6.3 Astra")
        rows = entry["results"]
        self.assertEqual(rows["nettle-sha256"]["reference_cycles"], 200)
        self.assertEqual(rows["nettle-sha256"]["usage"], {"input_tokens": 100,
                                                          "cached_input_tokens": 20,
                                                          "output_tokens": 10})
        self.assertEqual(rows["tarfind"]["status"], "failed")
        self.assertEqual(rows["tarfind"]["reason"], "speedup_floor")
        self.assertEqual(rows["wikisort"]["status"], "invalid")
        self.assertEqual(rows["wikisort"]["reason"], "protected_workload_modified")
        self.assertTrue(rows["wikisort"]["budget_exhausted"])
        self.assertTrue(rows["wikisort"]["forced_grade"])
        self.assertEqual(rows["wikisort"]["grade_trigger"], "budget_exhausted")
        self.assertEqual(rows["xgboost"]["status"], "budget_exhausted")
        self.assertTrue(rows["xgboost"]["budget_exhausted"])
        self.assertEqual(rows["xgboost"]["grade_trigger"], "budget_exhausted")
        self.assertNotIn("reason", rows["xgboost"])
        self.assertEqual(rows["picojpeg"]["status"], "timeout")
        self.assertEqual(rows["picojpeg"]["grade_trigger"], "timeout")
        self.assertEqual(rows["picojpeg"]["reason"], "co_design_unchanged")
        build.summarize(entry, build.PRESETS["mini"], "naive_yosys", build.load_baselines())

        with self.assertRaisesRegex(ValueError, "already exists"):
            publish.publish_batch(
                batch_dir, batch_root=self.batches, results_path=self.results,
                build_site=False,
            )
        replaced = publish.publish_batch(
            batch_dir, batch_root=self.batches, results_path=self.results,
            build_site=False, replace=True,
        )
        self.assertTrue(replaced["replaced"])
        self.assertAlmostEqual(replaced["old_score"], outcome["score"])

    def test_forced_passed_result_keeps_score_and_annotations(self):
        results = [
            {"task": "nettle-sha256", "run_id": "run-nettle", "status": "passed",
             "reference_cycles": 200, "cfu_cycles": 100, "num_cells": 10_000,
             "budget_exhausted": True, "forced_grade": True,
             "grade_trigger": "budget_exhausted", "usage": usage()},
        ] + [
            {"task": task, "run_id": f"run-{task}", "status": "passed",
             "reference_cycles": 200, "cfu_cycles": 100, "num_cells": 10_000,
             "usage": usage()}
            for task in MINI_TASKS[1:]
        ]
        batch_dir = self.make_batch(hash_id="beef", results=results)
        outcome = publish.publish_batch(
            batch_dir, batch_root=self.batches, results_path=self.results,
            build_site=False,
        )
        saved = json.loads(self.results.read_text())
        row = saved["naive_yosys"]["mini"][0]["results"]["nettle-sha256"]
        self.assertEqual(row["status"], "passed")
        self.assertAlmostEqual(row["reference_cycles"], 200)
        self.assertTrue(row["budget_exhausted"])
        self.assertTrue(row["forced_grade"])
        self.assertEqual(row["grade_trigger"], "budget_exhausted")
        self.assertGreater(outcome["score"], 0)

    def test_opencode_metadata_comes_from_recipe_and_named_config(self):
        config_dir = self.base / "agents" / "llm_configs"
        config_dir.mkdir(parents=True)
        (config_dir / "demo.json").write_text(json.dumps({
            "name": "Demo Model (HKUST-GZ)", "model": "demo",
            "reasoning_effort": "high", "thinking": True,
        }))
        batch_dir = self.make_batch(hash_id="cafe", config={
            "agent": "opencode", "model": "demo", "llm_config": "demo",
        })
        # Replace the Codex recipe with an OpenCode one.
        recipe_path = next(self.batches.glob("bench-20261224-000000-cafe-nettle-sha256/recipe.json"))
        recipe_path.write_text(json.dumps({"agent": {
            "name": "opencode", "model": "demo",
            "llm_config": {"config": "demo", "reasoning_effort": "high", "thinking": True},
        }}))
        with mock.patch.object(publish, "REPO_ROOT", self.base):
            identity = publish.resolve_identity(
                {"config": {"agent": "opencode", "hw_lang": "spinal",
                            "plan_first": False, "model": "demo", "llm_config": "demo"}},
                {"agent": {"llm_config": {"config": "demo", "reasoning_effort": "high",
                                           "thinking": True}}},
            )
        self.assertEqual(identity["model"], "Demo Model")
        self.assertEqual(identity["provider"], "HKUST(GZ)")
        self.assertEqual(identity["reasoning_effort"], "high")

    def test_vivado_passed_entry_uses_report_ppa_fields(self):
        report = {
            "status": "passed",
            "gates": {
                "sim": {"reference_cycles": 200, "cfu_cycles": 100},
                "cost": {"ppa": {
                    "part": "xcau25p-ffvb676-2-e",
                    "provenance": {"requested_frequency_mhz": 100.0,
                                   "requested_part": "xcau25p-ffvb676-2-e"},
                    "soc": {"timing": {
                        "setup": {"slack_ns": 2.0},
                        "hold": {"slack_ns": 0.1},
                    }},
                    "cfu": {"area": {"lut": 100.0, "ff": 200.0,
                                     "bram_36k": 0.0, "dsp": 0.0}},
                }},
            },
        }
        results = []
        for task in MINI_TASKS:
            path = self.batches / f"report-{task}.json"
            path.write_text(json.dumps(report))
            results.append({
                "task": task, "run_id": f"run-{task}", "status": "passed",
                "reference_cycles": 200, "cfu_cycles": 100,
                "report": path.name, "usage": usage(),
            })
        batch_dir = self.make_batch(hash_id="f00d", backend="vivado", results=results)
        outcome = publish.publish_batch(
            batch_dir, batch_root=self.batches, results_path=self.results,
            build_site=False,
        )
        saved = json.loads(self.results.read_text())
        row = saved["vivado"]["mini"][0]["results"]["nettle-sha256"]
        self.assertEqual(row["status"], "passed")
        self.assertEqual(row["part"], "xcau25p-ffvb676-2-e")
        self.assertEqual(row["target_frequency_mhz"], 100.0)
        self.assertEqual(row["setup_slack_ns"], 2.0)
        self.assertEqual(row["hold_slack_ns"], 0.1)
        self.assertEqual(row["cfu_area"], {"lut": 100.0, "ff": 200.0,
                                           "bram_36k": 0.0, "dsp": 0.0})
        self.assertGreater(outcome["score"], 0)

    def test_dry_run_and_unsupported_status_do_not_write(self):
        batch_dir = self.make_batch(hash_id="1234")
        outcome = publish.publish_batch(
            batch_dir, batch_root=self.batches, results_path=self.results,
            build_site=False, dry_run=True,
        )
        self.assertTrue(outcome["dry_run"])
        self.assertFalse(self.results.exists())
        bad_results = [{"task": "nettle-sha256", "run_id": "r", "status": "agent_error",
                        "reason": "agent_error", "usage": usage()}]
        bad_results += [
            {"task": task, "run_id": f"run-{task}", "status": "passed",
             "reference_cycles": 200, "cfu_cycles": 100, "num_cells": 10_000,
             "usage": usage()}
            for task in MINI_TASKS[1:]
        ]
        bad_batch = self.make_batch(hash_id="bad", results=bad_results)
        with self.assertRaisesRegex(ValueError, "unsupported batch status"):
            publish.publish_batch(
                bad_batch, batch_root=self.batches, results_path=self.results,
                build_site=False,
            )
        self.assertFalse(self.results.exists())


if __name__ == "__main__":
    unittest.main()
