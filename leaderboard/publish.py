"""Publish one completed cfubench benchmark batch into the leaderboard.

Usage:
    python3 -m leaderboard.publish <batch-hash-or-id> [--replace] [--push]

The batch summary and its per-run grade reports are the only sources of truth:
task results, usage, scores and soft-landing annotations are derived from
those artifacts, sanitized to the public leaderboard schema, and validated by
``leaderboard.build`` before ``leaderboard/results.json`` is updated.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfubench import embench
from leaderboard import build


ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
DEFAULT_BATCH_ROOT = REPO_ROOT / "agents" / "generated" / "cfubench"
SCHEMA = "cfubench-benchmark/1"
USAGE_FIELDS = ("input_tokens", "cached_input_tokens", "output_tokens")
CODEX_MODELS = {
    "gpt-6.3-astra": ("GPT-6.3 Astra", "OpenAI"),
    "gpt-6.2-sol": ("GPT-6.2 Sol", "OpenAI"),
}
PROVIDER_ALIASES = {
    "HKUST-GZ": "HKUST(GZ)",
}


def _json_object(path: Path, *, required: bool = False) -> dict | None:
    path = Path(path)
    if not path.is_file():
        if required:
            raise ValueError(f"missing JSON file: {path}")
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"),
                          object_pairs_hook=build.unique_keys)
    except (OSError, ValueError) as exc:
        raise ValueError(f"invalid JSON file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return data


def resolve_batch(ref: str | os.PathLike, batch_root: str | os.PathLike | None = None) -> Path:
    """Resolve a batch hash, full batch id, or directory to its batch directory."""
    root = Path(batch_root or DEFAULT_BATCH_ROOT)
    if not root.is_absolute():
        root = (REPO_ROOT / root).resolve()
    direct = Path(ref)
    if direct.exists():
        directory = direct.parent if direct.is_file() and direct.name == "summary.json" else direct
        if not directory.is_dir() or not (directory / "summary.json").is_file():
            raise ValueError("batch path must contain summary.json")
        return directory.resolve()
    if not isinstance(ref, str) or not ref.strip():
        raise ValueError("batch hash, id, or directory is required")
    needle = ref.strip().rstrip("/")
    candidates = []
    for directory in sorted(root.glob("*-batch")):
        if not (directory / "summary.json").is_file():
            continue
        name = directory.name[:-len("-batch")] if directory.name.endswith("-batch") else directory.name
        short_id = name[:-len("-batch")] if name.endswith("-batch") else name
        aliases = {directory.name, name, short_id, name.removeprefix("bench-")}
        tokens = short_id.split("-")
        if tokens:
            aliases.add(tokens[-1])
        if needle in aliases:
            candidates.append(directory.resolve())
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise ValueError(f"no benchmark batch matches {ref!r} under {root}")
    raise ValueError(
        f"ambiguous batch reference {ref!r}; matches: "
        + ", ".join(sorted(path.name for path in candidates))
    )


def _load_summary(batch_dir: Path) -> dict:
    summary = _json_object(batch_dir / "summary.json", required=True)
    if summary.get("schema") not in (None, SCHEMA):
        raise ValueError(f"unsupported benchmark summary schema: {summary.get('schema')!r}")
    if summary.get("cancelled") is True or summary.get("status") not in ("passed", "failed"):
        raise ValueError(
            f"batch is not complete (status={summary.get('status')!r}, cancelled={summary.get('cancelled')!r})"
        )
    counts = summary.get("counts")
    if not isinstance(counts, dict) or counts.get("queued", 0) or counts.get("running", 0):
        raise ValueError("batch still has queued or running jobs")
    if summary.get("repeats", 1) != 1:
        raise ValueError("leaderboard publication supports repeats=1 batches only")
    tasks = summary.get("tasks")
    results = summary.get("results")
    if not isinstance(tasks, list) or not all(isinstance(t, str) for t in tasks):
        raise ValueError("batch summary has no valid tasks list")
    if not isinstance(results, list) or not all(isinstance(r, dict) for r in results):
        raise ValueError("batch summary has no valid results list")
    result_tasks = [r.get("task") for r in results]
    if len(result_tasks) != len(tasks) or set(result_tasks) != set(tasks):
        raise ValueError("batch results do not contain exactly one result per task")
    return summary


def _suite_for(summary: dict) -> str:
    preset = summary.get("preset")
    tasks = summary.get("tasks")
    if preset in build.PRESETS:
        return preset
    matches = [
        name for name, spec in build.PRESETS.items()
        if list(spec["tasks"]) == list(tasks or [])
    ]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(
        f"unsupported benchmark preset {preset!r}; pass a batch using a known leaderboard preset"
    )


def _batch_recipe(batch_dir: Path, summary: dict) -> dict:
    for result in summary.get("results") or []:
        run_id = result.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            continue
        recipe = _json_object(batch_dir.parent / run_id / "recipe.json")
        if recipe is not None:
            return recipe
    raise ValueError("no run recipe.json found for batch metadata")


def _llm_config_file(name) -> dict | None:
    if not isinstance(name, str) or not name.strip():
        return None
    value = name.strip()
    candidates = []
    path = Path(value)
    if path.is_file():
        candidates.append(path)
    if not value.endswith(".json"):
        candidates.append(REPO_ROOT / "agents" / "llm_configs" / f"{value}.json")
    else:
        candidates.append(REPO_ROOT / "agents" / "llm_configs" / path.name)
    for candidate in candidates:
        data = _json_object(candidate)
        if data is not None:
            return data
    return None


def _split_name(value) -> tuple[str | None, str | None]:
    if not isinstance(value, str) or not value.strip():
        return None, None
    match = re.fullmatch(r"\s*(.*?)\s*\(([^()]+)\)\s*", value)
    if match:
        return match.group(1).strip() or None, match.group(2).strip() or None
    return value.strip(), None


def _codex_effort(recipe_agent: dict, fallback) -> str | None:
    codex = recipe_agent.get("codex") if isinstance(recipe_agent.get("codex"), dict) else {}
    extra = codex.get("extra_args") if isinstance(codex.get("extra_args"), list) else []
    for index, arg in enumerate(extra):
        if not isinstance(arg, str):
            continue
        if arg == "--effort" and index + 1 < len(extra) and isinstance(extra[index + 1], str):
            return extra[index + 1].strip().lower()
        if arg.startswith("--effort="):
            return arg.split("=", 1)[1].strip().lower() or None
    if isinstance(fallback, str) and fallback.strip():
        return fallback.strip().lower()
    return None


def resolve_identity(
    summary: dict,
    recipe: dict,
    *,
    model_name: str | None = None,
    provider: str | None = None,
    reasoning_effort: str | None = None,
) -> dict:
    config = summary.get("config")
    if not isinstance(config, dict):
        raise ValueError("batch summary has no config object")
    agent = config.get("agent")
    if not isinstance(agent, str) or not agent.strip():
        raise ValueError("batch config has no agent")
    agent = agent.strip()
    language = config.get("hw_lang")
    if not isinstance(language, str) or not language.strip():
        raise ValueError("batch config has no hw_lang")
    language = language.strip()
    plan_first = config.get("plan_first")
    if plan_first is not None and not isinstance(plan_first, bool):
        raise ValueError("batch config plan_first must be a boolean or null")
    recipe_agent = recipe.get("agent") if isinstance(recipe.get("agent"), dict) else {}

    model = model_name.strip() if isinstance(model_name, str) and model_name.strip() else None
    provider_name = provider.strip() if isinstance(provider, str) and provider.strip() else None
    effort = reasoning_effort.strip().lower() if isinstance(reasoning_effort, str) and reasoning_effort.strip() else None

    if agent == "codex":
        model_id = config.get("model") or recipe_agent.get("model")
        known = CODEX_MODELS.get(model_id)
        if model is None:
            if known is None:
                raise ValueError(
                    f"unknown Codex model {model_id!r}; pass --model-name and --provider"
                )
            model = known[0]
            if provider_name is None:
                provider_name = known[1]
        if effort is None:
            effort = _codex_effort(recipe_agent, config.get("reasoning_effort"))
    elif agent == "opencode":
        llm_desc = recipe_agent.get("llm_config") if isinstance(recipe_agent.get("llm_config"), dict) else {}
        config_name = llm_desc.get("config") or config.get("llm_config")
        llm_config = _llm_config_file(config_name)
        parsed_model, parsed_provider = _split_name(
            llm_config.get("name") if llm_config else None
        )
        if model is None:
            model = parsed_model
        if provider_name is None:
            provider_name = parsed_provider
            if provider_name in PROVIDER_ALIASES:
                provider_name = PROVIDER_ALIASES[provider_name]
        if model is None:
            raise ValueError(
                f"cannot determine display model name for llm_config {config_name!r}; "
                "pass --model-name and --provider"
            )
        if effort is None:
            effort = llm_desc.get("reasoning_effort")
            if not isinstance(effort, str) or not effort.strip():
                effort = llm_config.get("reasoning_effort") if llm_config else None
            thinking = llm_desc.get("thinking")
            if thinking is None and llm_config:
                thinking = llm_config.get("thinking")
            if thinking is False:
                effort = "off"
            elif isinstance(effort, str) and effort.strip():
                effort = effort.strip().lower()
            else:
                effort = None
    else:
        if model is None:
            raise ValueError(f"unsupported agent {agent!r}; pass --model-name and --provider")

    if provider_name is not None and not provider_name:
        provider_name = None
    return {
        "model": model,
        "provider": provider_name,
        "agent": agent,
        "language": language,
        "reasoning_effort": effort,
        "plan_first": plan_first,
    }


def _load_report(batch_dir: Path, result: dict) -> dict | None:
    relative = result.get("report")
    run_id = result.get("run_id")
    candidates = []
    if isinstance(relative, str) and relative:
        path = Path(relative)
        candidates.append(path if path.is_absolute() else batch_dir.parent / path)
    if isinstance(run_id, str) and run_id:
        run_dir = batch_dir.parent / run_id
        candidates.extend(sorted(run_dir.glob("bench_*.json"), reverse=True))
    for candidate in candidates:
        if candidate.is_file():
            return _json_object(candidate, required=True)
    return None


def _usage_for(result: dict) -> dict:
    usage = result.get("usage")
    if not isinstance(usage, dict):
        return {}
    out = {}
    for key in USAGE_FIELDS:
        if key not in usage:
            continue
        value = usage.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"invalid usage field {key}: {value!r}")
        out[key] = value
    return out


def _reason_code(raw, status: str) -> str | None:
    text = raw.strip() if isinstance(raw, str) else ""
    low = text.lower()
    if not low:
        return None
    if "co-design requires both hardware and workload changes" in low:
        return "co_design_unchanged"
    if ("initialise_benchmark" in low or "protected object" in low
            or "protected/duplicate" in low or "protected declaration" in low
            or "protected symbol" in low):
        return "protected_workload_modified"
    if "fixed_compute_result" in low or "hardware_integrity" in low:
        return "hardware_integrity_failed"
    if build.REASON_RE.fullmatch(text):
        return text
    if status == "failed":
        return "grading_failed"
    if status == "invalid":
        return "invalid_submission"
    return None


def _annotations_for(result: dict, report: dict | None, lb_status: str) -> dict:
    usage = result.get("usage") if isinstance(result.get("usage"), dict) else {}
    report = report if isinstance(report, dict) else {}
    budget = (
        result.get("budget_exhausted") is True
        or report.get("budget_exhausted") is True
        or usage.get("budget_exhausted") is True
        or lb_status == "budget_exhausted"
    )
    forced = result.get("forced_grade") is True or report.get("forced_grade") is True
    trigger = result.get("grade_trigger") or report.get("grade_trigger")
    if trigger not in ("budget_exhausted", "timeout"):
        trigger = None
    if trigger is None:
        if budget:
            trigger = "budget_exhausted"
        elif lb_status == "timeout" or result.get("status") == "timeout":
            trigger = "timeout"
    annotations = {}
    if budget:
        annotations["budget_exhausted"] = True
    if forced:
        annotations["forced_grade"] = True
    if trigger is not None and (
        budget or forced or lb_status in ("timeout", "budget_exhausted")
    ):
        annotations["grade_trigger"] = trigger
    return annotations


def _failed_reason(result: dict, report: dict | None, lb_status: str) -> str | None:
    raw = result.get("soft_landing_reason")
    if not isinstance(raw, str) or not raw.strip():
        if isinstance(report, dict):
            raw = report.get("reason")
        if not isinstance(raw, str) or not raw.strip():
            raw = result.get("reason")
    if lb_status in ("timeout", "budget_exhausted", "no_submission"):
        code = _reason_code(raw, lb_status)
        if code and code not in (lb_status, "timeout", "budget_exhausted", "no_submission"):
            return code
        return None
    if lb_status == "failed":
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError("failed task has no failure reason; refusing to fabricate one")
    code = _reason_code(raw, lb_status)
    if code is None and lb_status == "invalid":
        code = "invalid_submission"
    return code


def _task_result(batch_dir: Path, result: dict, rule: str) -> dict:
    raw_status = result.get("status")
    if not isinstance(raw_status, str):
        raise ValueError("batch result has no status")
    usage = _usage_for(result)
    report = _load_report(batch_dir, result)
    if raw_status == "passed":
        if rule == "naive_yosys":
            reference = result.get("reference_cycles")
            cfu = result.get("cfu_cycles")
            cells = result.get("num_cells")
            if isinstance(report, dict):
                gates = report.get("gates") if isinstance(report.get("gates"), dict) else {}
                sim = gates.get("sim") if isinstance(gates.get("sim"), dict) else {}
                cost = gates.get("cost") if isinstance(gates.get("cost"), dict) else {}
                reference = sim.get("reference_cycles", reference)
                cfu = sim.get("cfu_cycles", cfu)
                cells = cost.get("num_cells", cells)
            if reference is None or cfu is None or cells is None:
                raise ValueError("passed Yosys task is missing cycles or cell count")
            record = {
                "status": "passed",
                "reference_cycles": reference,
                "cfu_cycles": cfu,
                "num_cells": cells,
            }
        elif rule == "vivado":
            if report is None:
                raise ValueError("passed Vivado task has no grade report")
            gates = report.get("gates") if isinstance(report.get("gates"), dict) else {}
            sim = gates.get("sim") if isinstance(gates.get("sim"), dict) else {}
            cost = gates.get("cost") if isinstance(gates.get("cost"), dict) else {}
            ppa = cost.get("ppa") if isinstance(cost.get("ppa"), dict) else None
            if ppa is None:
                raise ValueError("passed Vivado task report has no PPA summary")
            provenance = ppa.get("provenance") if isinstance(ppa.get("provenance"), dict) else {}
            soc = ppa.get("soc") if isinstance(ppa.get("soc"), dict) else {}
            timing = soc.get("timing") if isinstance(soc.get("timing"), dict) else {}
            setup = timing.get("setup") if isinstance(timing.get("setup"), dict) else {}
            hold = timing.get("hold") if isinstance(timing.get("hold"), dict) else {}
            cfu = ppa.get("cfu") if isinstance(ppa.get("cfu"), dict) else {}
            area = cfu.get("area") if isinstance(cfu.get("area"), dict) else {}
            record = {
                "status": "passed",
                "reference_cycles": sim.get("reference_cycles", result.get("reference_cycles")),
                "cfu_cycles": sim.get("cfu_cycles", result.get("cfu_cycles")),
                "part": ppa.get("part", provenance.get("requested_part")),
                "target_frequency_mhz": ppa.get(
                    "target_frequency_mhz", provenance.get("requested_frequency_mhz")
                ),
                "setup_slack_ns": setup.get("slack_ns"),
                "hold_slack_ns": hold.get("slack_ns"),
                "cfu_area": {
                    name: area.get(name)
                    for name in ("lut", "ff", "bram_36k", "dsp")
                },
            }
        else:
            raise ValueError(f"unsupported rule {rule!r}")
        if usage:
            record["usage"] = usage
        record.update(_annotations_for(result, report, "passed"))
        return record

    reason = result.get("reason")
    if raw_status == "agent_error" and (
        reason == "budget_exhausted"
        or (isinstance(result.get("usage"), dict)
            and result["usage"].get("budget_exhausted") is True)
    ):
        lb_status = "budget_exhausted"
    elif raw_status in ("failed", "invalid", "timeout", "budget_exhausted", "no_submission"):
        lb_status = raw_status
    elif raw_status in ("agent_error", "infra_error", "cancelled"):
        raise ValueError(
            f"unsupported batch status {raw_status!r} (reason={reason!r}); resolve it before publishing"
        )
    else:
        raise ValueError(f"unknown batch result status {raw_status!r}")
    record = {"status": lb_status}
    failure = _failed_reason(result, report, lb_status)
    if failure:
        record["reason"] = failure
    if usage:
        record["usage"] = usage
    record.update(_annotations_for(result, report, lb_status))
    return record


def _config_key(row: dict) -> tuple:
    return (
        row.get("model"), row.get("provider"), row.get("agent"),
        row.get("language"), row.get("reasoning_effort"), row.get("plan_first"),
    )


def _load_document(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"),
                          object_pairs_hook=build.unique_keys)
    except (OSError, ValueError) as exc:
        raise ValueError(f"invalid leaderboard results {path}: {exc}") from exc
    build._load_rule_input(raw)
    if not raw:
        return {}
    if set(raw) <= set(build.PRESETS):
        return {"naive_yosys": raw}
    if set(raw) <= set(build.RULE_ORDER):
        return raw
    raise ValueError("unexpected results.json top-level keys")


def _write_atomic(path: Path, data: dict) -> None:
    payload = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(payload, encoding="utf-8")
    os.replace(temporary, path)


def _git_publish(path: Path, message: str) -> dict:
    repo = Path(subprocess.check_output(
        ["git", "-C", str(path.parent), "rev-parse", "--show-toplevel"],
        text=True,
    ).strip())
    relative = Path(path).resolve().relative_to(repo).as_posix()
    status = subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain", "--", relative],
        text=True,
    ).strip()
    if not status:
        return {"changed": False, "commit": None, "pushed": False}
    for argv in (
        ["add", "--", relative],
        ["commit", "--only", "-m", message, "--", relative],
        ["push"],
    ):
        result = subprocess.run(
            ["git", "-C", str(repo), *argv],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()
            raise ValueError(f"git {' '.join(argv[:2])} failed: {detail}")
    commit = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], text=True
    ).strip()
    return {"changed": True, "commit": commit, "pushed": True}


def publish_batch(
    batch_ref: str | os.PathLike,
    *,
    batch_root: str | os.PathLike | None = None,
    results_path: str | os.PathLike | None = None,
    replace: bool = False,
    dry_run: bool = False,
    build_site: bool = True,
    push: bool = False,
    message: str | None = None,
    model_name: str | None = None,
    provider: str | None = None,
    reasoning_effort: str | None = None,
) -> dict:
    batch_dir = resolve_batch(batch_ref, batch_root)
    summary = _load_summary(batch_dir)
    suite = _suite_for(summary)
    config = summary["config"]
    backend = config.get("cost_backend")
    rule = {"yosys": "naive_yosys", "vivado": "vivado"}.get(backend)
    if rule is None:
        raise ValueError(f"unsupported cost_backend: {backend!r}")
    recipe = _batch_recipe(batch_dir, summary)
    identity = resolve_identity(
        summary, recipe, model_name=model_name, provider=provider,
        reasoning_effort=reasoning_effort,
    )
    preset = build.PRESETS[suite]
    tasks = list(preset["tasks"])
    results_by_task = {r["task"]: r for r in summary["results"]}
    if list(summary["tasks"]) != tasks:
        raise ValueError(f"batch tasks do not match preset {suite!r}")
    entry = {
        **identity,
        "results": {
            task: _task_result(batch_dir, results_by_task[task], rule)
            for task in tasks
        },
    }
    baselines = build.load_baselines()
    new_row = build.summarize(entry, preset, rule, baselines)
    path = Path(results_path) if results_path is not None else build.ROOT / "results.json"
    document = _load_document(path)
    entries = document.setdefault(rule, {}).setdefault(suite, [])
    new_key = _config_key(new_row)
    matches = []
    old_score = None
    for index, existing in enumerate(entries):
        existing_row = build.summarize(existing, preset, rule, baselines)
        if _config_key(existing_row) == new_key:
            matches.append(index)
            old_score = existing_row["score"]
    if len(matches) > 1:
        raise ValueError(f"multiple existing entries match configuration in {rule}/{suite}")
    replaced = bool(matches)
    if replaced and not replace:
        raise ValueError(
            f"configuration already exists in {rule}/{suite} (old score {old_score:.2f}); "
            "pass --replace to update it"
        )
    if replaced:
        entries[matches[0]] = entry
    else:
        entries.append(entry)
    # Validate the whole updated suite before touching the file.
    for existing in entries:
        build.summarize(existing, preset, rule, baselines)
    keys = [_config_key(build.summarize(existing, preset, rule, baselines))
            for existing in entries]
    if len(set(keys)) != len(keys):
        raise ValueError(f"duplicate configuration in {rule}/{suite}")
    outcome = {
        "batch_id": summary.get("batch_id") or batch_dir.name.removesuffix("-batch"),
        "batch_dir": str(batch_dir),
        "rule": rule,
        "suite": suite,
        "identity": identity,
        "score": new_row["score"],
        "passed": new_row["passed"],
        "old_score": old_score,
        "replaced": replaced,
        "results_file": str(path),
        "results": entry["results"],
    }
    if dry_run:
        outcome["dry_run"] = True
        return outcome
    old_text = path.read_text(encoding="utf-8") if path.exists() else None
    _write_atomic(path, document)
    try:
        if build_site:
            if path.resolve() != (Path(build.ROOT) / "results.json").resolve():
                raise ValueError("build_site requires results_path to be leaderboard/results.json")
            captured = io.StringIO()
            with contextlib.redirect_stdout(captured):
                build.build()
            outcome["built"] = captured.getvalue().strip()
    except Exception:
        if old_text is None:
            try:
                path.unlink()
            except OSError:
                pass
        else:
            _write_atomic(path, json.loads(old_text))
        raise
    if push:
        outcome["git"] = _git_publish(
            path,
            message or f"Publish {outcome['batch_id']} to leaderboard",
        )
    outcome["written"] = True
    return outcome


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", help="benchmark batch hash, batch id, or directory")
    parser.add_argument("--batch-root", default=str(DEFAULT_BATCH_ROOT),
                        help="root containing bench-*-batch directories")
    parser.add_argument("--results", default=None,
                        help="leaderboard results.json path (default: leaderboard/results.json)")
    parser.add_argument("--replace", action="store_true",
                        help="replace an existing entry with the same configuration")
    parser.add_argument("--dry-run", action="store_true",
                        help="parse and validate only; do not write results.json")
    parser.add_argument("--no-build", action="store_true",
                        help="write results.json without rebuilding _site")
    parser.add_argument("--push", action="store_true",
                        help="commit leaderboard/results.json and push the branch")
    parser.add_argument("--message", default=None, help="git commit message for --push")
    parser.add_argument("--model-name", default=None,
                        help="override the display model name")
    parser.add_argument("--provider", default=None, help="override the provider label")
    parser.add_argument("--reasoning-effort", default=None,
                        help="override the reasoning effort label")
    parser.add_argument("--json", action="store_true", help="print JSON outcome")
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    try:
        outcome = publish_batch(
            args.batch,
            batch_root=args.batch_root,
            results_path=args.results,
            replace=args.replace,
            dry_run=args.dry_run,
            build_site=not args.no_build and args.results is None,
            push=args.push,
            message=args.message,
            model_name=args.model_name,
            provider=args.provider,
            reasoning_effort=args.reasoning_effort,
        )
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"leaderboard publish: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(outcome, indent=2, ensure_ascii=False))
    else:
        ident = outcome["identity"]
        print(
            f"{outcome['batch_id']} -> {outcome['rule']}/{outcome['suite']}: "
            f"{ident['model']} ({ident.get('provider') or '—'}) · {ident['agent']} · "
            f"{ident['language']} · effort={ident.get('reasoning_effort') or '—'} · "
            f"plan={ident.get('plan_first')}"
        )
        old = outcome.get("old_score")
        suffix = f" (replaced {old:.2f})" if old is not None else ""
        print(f"score={outcome['score']:.2f} passed={outcome['passed']}/{len(outcome['results'])}{suffix}")
        if outcome.get("dry_run"):
            print("dry-run: no files written")
        else:
            print(f"written: {outcome['results_file']}")
            if outcome.get("built"):
                print(outcome["built"])
            if outcome.get("git"):
                print(f"git: {outcome['git']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
