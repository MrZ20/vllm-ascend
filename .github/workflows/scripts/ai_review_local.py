#!/usr/bin/env python3
"""Run a three-stage AI review of local Git snapshots and save the report."""

import argparse
import asyncio
import json
import os
import signal
import subprocess
import time
from collections import Counter, deque
from pathlib import Path

import yaml
from ai_review import render_template
from ai_review_context import prepare_context

# --- One independent DSH session per assignment ---


async def run_agent(answer_file: Path, effort: str, prompt: str) -> tuple[str, float]:
    """Run the headless profile in its own writable directory until completion or manual stop."""
    session = answer_file.parent / "sessions" / answer_file.stem
    session.mkdir(parents=True)
    model = os.environ["AI_REVIEW_MODEL"]
    provider = "ai-review-gateway"
    route = {
        "apiKeyEnv": "AI_REVIEW_KEY",
        "api": "openai-completions",
        "baseURL": os.environ["AI_REVIEW_API"],
        "compat": {"thinkingFormat": "deepseek", "supportsReasoningEffort": True},
        "models": [{"id": model, "reasoningEfforts": {"low": "low", "high": "high", "max": "max"}}],
    }
    patch = [
        {"id": "agent-instructions", "disabled": True},
        {"id": "session-title-llm", "disabled": True},
        {"id": "tool-web", "disabled": True},
        {"id": "agent-default-model", "config": {"provider": provider, "model": model, "reasoningEffort": effort}},
        {"id": "llm-pi-ai", "config": {"providers": {provider: route}}},
    ]
    if answer_file.stem == "lead":
        patch.append({"id": "subagent", "config": {"maxActiveSubagents": 2, "maxDepth": 1}})
    patch_path = session / "patch.yml"
    patch_path.write_text(yaml.safe_dump(patch))
    (session / "task.txt").write_text(prompt)
    command = [
        "dsh",
        "--profile",
        "headless",
        "--patch",
        str(patch_path),
        "--permission-mode",
        "workspace-write",
        "--json",
        "-",
    ]

    started = time.monotonic()
    print(f"Starting {answer_file.stem} ({model}, {effort})", flush=True)
    env = {
        **os.environ,
        "DSH_HOME": str(session / ".dsh"),
        "DSH_PERMISSION_MODE": "workspace-write",
        "DEEPSEEK_API_KEY": "boot-gate-placeholder",
    }
    events = session / "events.jsonl"
    with events.open("w") as stream:
        process = await asyncio.create_subprocess_exec(
            *command, cwd=session, env=env, stdin=subprocess.PIPE, stdout=stream, start_new_session=True
        )
        try:
            await process.communicate(prompt.encode())
        except asyncio.CancelledError:
            os.killpg(process.pid, signal.SIGKILL)
            await process.wait()
            raise

    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
    with events.open() as stream:
        final = json.loads(deque(stream, maxlen=1).pop())
    if final["reason"]["kind"] != "completed":
        raise RuntimeError(f"DSH ended with {final['reason']}. See {events}")
    answer = final["text"]
    for value in (os.environ["AI_REVIEW_KEY"], os.environ["AI_REVIEW_API"]):
        if value:
            answer = answer.replace(value, "***REDACTED***")
    elapsed = round(time.monotonic() - started, 1)
    answer_file.write_text(answer + "\n")
    print(f"Finished {answer_file.stem} in {elapsed:.1f}s", flush=True)
    return answer, elapsed


# --- Prepare evidence, review the change, and report the results ---


async def review(args: argparse.Namespace):
    """Carry one frozen review context through the three stages."""
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, asyncio.current_task().cancel)
    output = args.output.resolve()
    output.mkdir(parents=True)
    manifest = prepare_context(args.repo.resolve(), args.base, args.head, output, args.upstream, args.e2e)
    evidence = json.loads(manifest.read_text())
    kb = Path(evidence["knowledge_base"])
    prompts = kb / "prompts"
    common_rules = prompts / "common_rules.md"
    shared_rules = common_rules.read_text()
    changed_paths = {entry["path"] for entry in evidence["changed_files"]}
    brief_path = output / "brief.md"
    lead_dir = output / "sessions" / "lead"
    values = {
        "MANIFEST_PATH": manifest,
        "BRIEF_PATH": brief_path,
        "LEAD_DIR": lead_dir,
        "COMMON_RULES_PATH": common_rules,
        "REVIEWER_PROMPT_PATH": prompts / "reviewer.md",
        "L0_PATH": kb / "L0" / "general.md",
        "L1_PATH": kb / "L1" / "checklist.md",
        "CHANGED_PATHS": "\n".join(sorted(changed_paths)),
        "E2E_SCOPE": (
            "Attribute aligned E2E evidence only to its recorded snapshot and configuration. "
            "List unaligned jobs separately."
            if evidence["e2e"]
            else "No E2E evidence was supplied for this review."
        ),
    }

    def role_prompt(role: str) -> str:
        template = (prompts / f"{role}.md").read_text()
        return shared_rules + "\n\n" + render_template(template, values)

    # 1. Distill the frozen evidence without judging candidate defects.
    brief, brief_seconds = await run_agent(brief_path, "low", role_prompt("preprocessor"))
    values["BRIEF_CONTENT"] = brief

    # 2. Native reviewers write their notes; the lead returns only the assignments.
    lead_path = output / "lead.json"
    handoff, lead_seconds = await run_agent(lead_path, "high", role_prompt("lead"))
    raw_json = handoff.strip()
    if raw_json.startswith("```"):
        raw_json = raw_json.split("\n", 1)[1].removesuffix("```").strip()
    areas = json.loads(raw_json)["areas"]
    if not areas:
        raise ValueError("The coordinator assigned no review areas")
    expected_reviewers = {f"reviewer-{i}" for i in range(1, len(areas) + 1)}
    if {area["reviewer"] for area in areas} != expected_reviewers:
        raise ValueError("Assignments must have a unique reviewer-N name, starting at reviewer-1")
    lead_path.write_text(json.dumps({"areas": areas}, indent=2, ensure_ascii=False) + "\n")

    owners = Counter()
    reviewer_notes = []
    missing_notes = []
    for area in areas:
        reviewer = area["reviewer"]
        paths = area["paths"]
        owners.update(set(paths))
        note_path = lead_dir / f"{reviewer}.md"
        notes = note_path.read_text().strip() if note_path.is_file() else ""
        if not notes:
            missing_notes.append(reviewer)
            notes = "[MISSING NOTE]"
        reviewer_notes.append(f"### {reviewer} · {area['scope']}\nAssigned paths: {', '.join(paths)}\n\n{notes}")

    # Compare ownership with the manifest rather than relying on the lead's coverage claim.
    coverage = {
        "missing_notes": missing_notes,
        "unassigned_files": sorted(changed_paths - owners.keys()),
        "overlapping_files": sorted(path for path, count in owners.items() if count > 1),
        "unexpected_files": sorted(owners.keys() - changed_paths),
    }
    gap_labels = {
        "missing_notes": "缺少审查笔记",
        "unassigned_files": "未分配的改动文件",
        "overlapping_files": "有多个负责人的文件",
        "unexpected_files": "分配清单中多出的文件",
    }
    warnings = [f"- {gap_labels[k]}：{', '.join(items)}" for k, items in coverage.items() if items]
    coverage_warning = "\n".join(["## 派单覆盖差异", *warnings]) if warnings else ""
    values["REVIEW_NOTES"] = "\n\n".join(filter(None, [coverage_warning, *reviewer_notes]))

    # 3. The reporter decides the final severity and records unresolved evidence gaps.
    report_path = output / "report.md"
    report, report_seconds = await run_agent(report_path, "low", role_prompt("reporter"))
    if coverage_warning:
        report_path.write_text(f"{report.rstrip()}\n\n{coverage_warning}\n")
    metrics = {
        "model": os.environ["AI_REVIEW_MODEL"],
        "reviewers": len(areas),
        **coverage,
        "duration_seconds": {
            "preprocessor": brief_seconds,
            "lead_and_reviewers": lead_seconds,
            "reporter": report_seconds,
            "total": round(brief_seconds + lead_seconds + report_seconds, 1),
        },
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")
    print(output / "report.md", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="local Git repository with the review revisions")
    parser.add_argument("--base", required=True, help="PR base revision")
    parser.add_argument("--head", required=True, help="PR head revision")
    parser.add_argument("--output", type=Path, required=True, help="new directory for this review")
    parser.add_argument("--upstream", type=Path, help="version-matched upstream vLLM checkout")
    parser.add_argument("--e2e", type=Path, help="JSON manifest of E2E jobs")
    asyncio.run(review(parser.parse_args()))
