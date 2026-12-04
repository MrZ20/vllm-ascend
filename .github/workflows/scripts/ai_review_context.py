"""Collect a local review snapshot and the evidence used by the preprocessing agent."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import regex as re
import tree_sitter_python
from ai_review import collect_kb_map, git, resolve_domains
from tree_sitter import Language, Parser

# --- Python scopes and frozen E2E evidence ---


def changed_symbols(parser: Parser, source: str, hunks: list[range]) -> list[tuple[dict, bool]]:
    """Locate touched definitions and flag scopes inferred only from a zero-line hunk's anchor."""
    symbols = []

    def visit(node, parents: tuple[str, ...]):
        start = node.start_point.row + 1
        end = node.end_point.row + 1
        # On the empty side of a hunk, Git reports the line immediately before the change.
        overlaps = [hunk for hunk in hunks if hunk.start <= end and start <= max(hunk.start, hunk.stop - 1)]
        if not overlaps:
            return

        definition = node
        if node.type == "decorated_definition":
            definition = node.child_by_field_name("definition")
            if definition is None:
                return
        if definition.type in ("class_definition", "function_definition"):
            name = definition.child_by_field_name("name")
            if name is not None and not name.is_missing:
                parents = (*parents, name.text.decode())
                anchor_only = all(len(hunk) == 0 for hunk in overlaps)
                symbols.append(({"name": ".".join(parents), "start": start, "end": end}, anchor_only))
        for child in definition.named_children:
            visit(child, parents)

    visit(parser.parse(source.encode()).root_node, ())
    return symbols


def e2e_evidence(repo: Path, head: str, jobs_file: Path | None) -> list[dict]:
    """Keep full evidence only for jobs whose reported snapshot can be read locally."""
    evidence = []
    jobs = json.loads(jobs_file.read_text()) if jobs_file else []
    for job in jobs:
        if job.get("source_head") != head or not (job.get("tested_tree") and job.get("effective_base")):
            reason = "source_head mismatch or missing snapshot metadata"
        else:
            try:
                tree = git(repo, "rev-parse", "--verify", "--quiet", f"{job['tested_tree']}^{{tree}}").strip()
                base = git(repo, "rev-parse", "--verify", "--quiet", f"{job['effective_base']}^{{commit}}").strip()
            except subprocess.CalledProcessError:
                reason = "tested_tree or effective_base unavailable in the review repository"
            else:
                evidence.append({**job, "aligned": True, "tested_tree": tree, "effective_base": base})
                continue

        metadata = (
            "id",
            "job_id",
            "name",
            "job_name",
            "status",
            "conclusion",
            "url",
            "html_url",
            "source_head",
            "tested_tree",
            "effective_base",
        )
        summary = {key: job[key] for key in metadata if key in job}
        evidence.append({**summary, "aligned": False, "unaligned_reason": reason})
    return evidence


# --- Prepare the snapshot consumed by the local reviewer ---


def prepare_context(repo: Path, base: str, head: str, output: Path, upstream: Path | None, e2e: Path | None) -> Path:
    """Write the PR diff, a structural diff and a manifest of snapshot-specific evidence."""
    repo = repo.resolve()
    context = output.resolve() / "context"
    context.mkdir(parents=True, exist_ok=True)
    base = git(repo, "rev-parse", f"{base}^{{commit}}").strip()
    head = git(repo, "rev-parse", f"{head}^{{commit}}").strip()
    merge_base = git(repo, "merge-base", base, head).strip()

    # Git owns the PR scope and line numbers. Difftastic provides a second view.
    diff_args = ["--no-textconv", "--find-renames", "--find-copies-harder", merge_base, head]
    raw_diff = context / "raw.diff"
    raw_diff.write_text(git(repo, "diff", "--no-ext-diff", *diff_args))
    structural_diff = context / "structural.diff"
    structural_diff.write_text(
        git(repo, "-c", "diff.external=difft --color=never --display=inline", "diff", "--ext-diff", *diff_args)
    )

    # Route each changed path and collect the Python scopes on both sides of each hunk.
    knowledge_base = Path(__file__).resolve().parents[2] / "agent-review"
    registry = (knowledge_base / "domains.yaml").read_text()
    parser = Parser(Language(tree_sitter_python.language()))
    changes = git(repo, "diff", "--name-status", "-z", *diff_args)
    fields = iter(changes.split("\0")[:-1])
    files = []
    touched_domains = set()
    for status in fields:
        old_path = next(fields)
        path = next(fields) if status.startswith(("R", "C")) else old_path
        paths = [old_path, path] if path != old_path else [path]
        domains = [d["name"] for d in resolve_domains(registry, paths)] or ["general"]
        touched_domains.update(domains)
        entry = {"path": path, "status": status, "domains": domains}
        if path != old_path:
            entry["old_path"] = old_path
        if any(name.endswith(".py") for name in paths):
            # Compare only this pair of blobs: a copy source may also have its own modified-file entry.
            revisions = [f"{merge_base}:{old_path}", f"{head}:{path}"]
            if status in ("A", "D"):
                revisions = ["--no-renames", merge_base, head, "--", path]
            diff = git(repo, "diff", "--no-textconv", "--no-ext-diff", "-U0", *revisions)
            headers = re.findall(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", diff, re.MULTILINE)
            sides = {}
            for side, ref, name, offset in (("old", merge_base, old_path, 0), ("new", head, path, 2)):
                if (side == "old" and status == "A") or (side == "new" and status == "D") or not name.endswith(".py"):
                    continue
                spans = []
                for header in headers:
                    start = int(header[offset])
                    count = int(header[offset + 1] or "1")
                    spans.append(range(start, start + count))
                sides[side] = changed_symbols(parser, git(repo, "show", f"{ref}:{name}"), spans) if spans else []
            for side, scopes in sides.items():
                # When a whole function disappears, the new anchor may be in an unrelated neighbour.
                other = "new" if side == "old" else "old"
                touched_names = {scope["name"] for scope, anchor_only in sides.get(other, []) if not anchor_only}
                entry[f"{side}_symbols"] = [
                    scope for scope, anchor_only in scopes if not anchor_only or scope["name"] in touched_names
                ]
        files.append(entry)

    manifest = {
        "repo": str(repo),
        "base": base,
        "merge_base": merge_base,
        "head": head,
        "raw_diff": str(raw_diff),
        "structural_diff": str(structural_diff),
        "changed_files": files,
        "touched_domains": sorted(touched_domains),
        "knowledge_base": str(knowledge_base),
        "kb_map": collect_kb_map(knowledge_base),
        "upstream": {"path": str(upstream.resolve()), "sha": git(upstream, "rev-parse", "HEAD").strip()}
        if upstream
        else None,
        "e2e": e2e_evidence(repo, head, e2e),
    }
    manifest_path = context / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest_path
