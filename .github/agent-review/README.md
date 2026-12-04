# AI Review Knowledge Base (vllm-ascend, RFC #21451)

Review rules fed to the AI review agent. Structure mirrors the domain
ownership already encoded in `.github/CODEOWNERS`, so the people who own a
module own the review rules for it.

## Layout

```text
instructions.md        # Actions review protocol and JSON output contract
allowlist.txt          # operators allowed to start or reply to Actions reviews
prompts/               # shared local protocol and four role contracts
L0/general.md          # general defects, counterexamples and reporting exclusions
L1/checklist.md        # project-wide configuration, NPU and architecture rules
domains.yaml           # changed path patterns and their domain names
L2/<domain>/           # checklists maintained by the owners of the governed code
   checklist.md        # domain contracts and evidence interpretation
   lessons/*.md        # optional experience cards with stable rule IDs
```

## How it is consumed

The orchestrator resolves the PR's changed files against `domains.yaml` and
tells the agent which domains the PR touches. The agent gets only a
knowledge-base map (file paths + rule IDs) per round and reads the full
checklists itself — progressive disclosure, so adding domains does not
inflate the prompt.

## Running the local review prototype

Run `.github/workflows/scripts/ai_review_local.py` in the AI Review image.
Mount a checkout containing the scripts and knowledge base, the repository
under review, and a writable output directory. Set `AI_REVIEW_API` to the
OpenAI-compatible gateway base URL, `AI_REVIEW_MODEL` to its model ID, and
`AI_REVIEW_KEY` to its credential in the container environment.

```bash
python3 .github/workflows/scripts/ai_review_local.py \
    --repo /repo --base HEAD^ --head HEAD --output /runs/review-01
```

Use a new output directory per run. The three stages share a frozen Git snapshot.

1. **Preprocessing.** The script writes the full Git diff, a structural diff,
   changed Python symbols, matched domains and a rule index under `context/`.
   The preprocessing agent writes `brief.md` with coupled change groups,
   available test evidence and a list of collapsed material.
2. **Review.** The lead assigns each changed path to one owner. It hands each
   native DSH reviewer a module, its changed callers and tests, and the relevant
   L2 files. It waits for completion and records those assignments in `lead.json`.
   Up to two reviewers can work at once. Each reads L0, L1 and the assigned L2
   rules, checks possible counterevidence, and writes one
   `sessions/lead/reviewer-N.md` with coverage, candidates and cross-boundary
   observations. Reviewers can propose severity in these private notes.
3. **Reporting.** The reporter reconciles the notes, merges common root causes
   and assigns final severities in the Chinese `report.md`. Missing reviewer
   notes and assignment discrepancies appear in the report and `metrics.json`.
   The metrics also record the number of reviewers and elapsed time per stage.

The preprocessor and reporter use low reasoning effort. The lead and its native
reviewers share high effort. The lead role permits only `subagent` and
`wait_agent`. DSH 0.2.2-rc.5 registers waiting and messaging in the same
plugin, so this restriction is expressed in the role prompt. The stage's
`sessions/lead/events.jsonl` records the calls the lead actually made.
The operator can interrupt the local run manually.

Use `--upstream /vllm` for a version-matched upstream checkout and
`--e2e jobs.json` for collected E2E results. The JSON file contains an array
of jobs. Include the full PR commit in `source_head`, the CI base commit in
`effective_base`, and the actual tested Git tree in `tested_tree`. The latter
two must be available in the review repository for an aligned job. Include
the job status, upstream revision, hardware and log references when available.
An aligned job's base and tested tree identify the code used for that result.
The PR diff still uses its own merge base and head. For an unaligned job the
manifest retains identifying metadata and the reason the job could not be aligned.

## Writing an L2 rule

Use a stable rule ID and choose one default severity. State how to recognize a
relevant change, which contract or callers to inspect, and what evidence
establishes a failure. Keep supported exceptions with the failure criteria.

```markdown
- `L2-<domain>#<slug>` [Default: SHOULD-FIX]
    - **When**: Which changed paths or behaviors trigger this check?
    - **Check**: Which caller, upstream definition or state transition establishes the contract?
    - **Fail if**: What observed behavior violates it, and which cases are exempt?
```

Use `MUST-FIX` for a rule whose violation normally blocks merging. The reporter
calibrates the final severity against the observed impact. Keep advice on
interpreting CI results in a separate `## Evidence Interpretation` section.

## Maintenance rules

- **Owner-gated by CODEOWNERS, for free.** Adding `/vllm_ascend/foo`-governing
  rules means: create `L2/<domain>/checklist.md`, add a `domains:` entry in
  `domains.yaml`, and append a CODEOWNERS line
  `/.github/agent-review/L2/<domain>/ @<owners>` (later entries win). From
  then on, editing that domain's rules requires those owners' approval —
  the same gate as editing the code.
- **Rule IDs are stable.** Checklist entries cite IDs like `general#slug`, `L1#slug` or
  `L2-<domain>#slug`; agent findings must quote them. Renaming an ID is a
  breaking change for anything that cited it.
- **Entries must be checkable from a diff.** A rule the agent cannot verify
  by reading the PR diff belongs in human review docs, not here.
- Coarse domains only. Do not add per-file L2 directories; adjust the globs
  in `domains.yaml` instead.
