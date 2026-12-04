# L2 CI Domain Checklist

Apply these checks to changed workflows, CI scripts and test routing. Read the
trigger, job permissions, checkout revision and downstream consumers together.
Use the runner definitions and images at the reviewed revision; a workflow's
`schedule_` filename alone does not require a native cron trigger.

## Workflow contracts

- `L2-ci#self-hosted-bot-jobs` [Default: SHOULD-FIX]
    - **When**: A bot or orchestration job is added or its runner selection changes.
    - **Check**: Resolve `runs-on` and reusable-workflow inputs against established CPU bot
      jobs in the workflows and the job's actual commands. Use
      `.github/workflows/scripts/runner_label.json` for the test runner mappings it manages;
      it is not a complete inventory of bot runners.
    - **Fail if**: A CPU-only bot is placed on a GitHub-hosted runner or consumes an NPU
      lane. A job that actually executes NPU tests or benchmarks is outside this rule.
- `L2-ci#container-contract` [Default: SHOULD-FIX]
    - **When**: A job adds tooling or changes its container, image tag or setup steps.
    - **Check**: Trace required commands and packages to the declared image, its Dockerfile
      under `.github/workflows/dockerfiles/`, and any explicit installation steps.
    - **Fail if**: A tooling-dependent job relies on undeclared host packages or selects an
      image that cannot provide its commands. Action-provided runtimes and jobs needing no
      additional tooling do not require an otherwise unused container.
- `L2-ci#comment-body-not-argv` [Default: MUST-FIX]
    - **When**: PR titles, comment bodies, branch names or other untrusted text reach a script.
    - **Check**: Follow event values through expressions, environment variables, files and
      subprocess calls to shell parsing or option parsing.
    - **Fail if**: Untrusted text becomes executable shell syntax or unintended options.
      Passing data through a file, a quoted environment expansion or a subprocess argument
      list is valid when the consumer does not reinterpret it as code or options.
- `L2-ci#persist-credentials-false` [Default: SHOULD-FIX]
    - **When**: A checkout is added or its credentials, ref or later consumers change.
    - **Check**: Inspect `persist-credentials`, the job's actual push requirements and which
      later steps can read the checkout's Git configuration or credential material.
    - **Fail if**: Credentials are persisted without a required authenticated write. An
      explicit trusted push path may retain them; execution of untrusted code still needs
      the isolation required below.
- `L2-ci#untrusted-code-isolation` [Default: MUST-FIX]
    - **When**: A fork PR, comment or workflow result can trigger a privileged job or supply
      code, artifacts or commands consumed by it.
    - **Check**: Trace authorization, the trusted workflow/script revision, the checked-out
      code and artifact provenance, and credential exposure across the whole job and runner.
    - **Fail if**: Attacker-controlled code or commands can execute with privileged tokens,
      secrets or reusable privileged runner state. A trusted workflow definition alone does
      not make executing PR code safe; reading a diff as inert data is allowed.
- `L2-ci#concurrency-group` [Default: SHOULD-FIX]
    - **When**: An event-driven workflow changes shared PR state, comments, labels or artifacts.
    - **Check**: Trace overlapping events for the same PR through their concurrency group,
      cancellation behavior and any locking, idempotency or stale-head checks.
    - **Fail if**: Reachable overlap or cancellation can overwrite newer results, lose a state
      transition or publish a stale verdict. A read-only job or a proven equivalent
      serialization mechanism need not add another concurrency group.

## Test selection

- `L2-ci#select-tests-hints` [Default: SHOULD-FIX]
    - **When**: Tests are added, moved or renamed, or test recommendation and routing change.
    - **Check**: Follow the applicable path through coverage recommendations and
      `merge_extra_recommended_tests.py`, or the explicit, full-suite or curated entry point
      in `select_tests.py`. Inspect collection, `test_config.yaml` skips and runner mappings,
      partitions and the resulting test command for the claimed hardware and mode.
    - **Fail if**: A test intended for that lane becomes unreachable, is silently excluded or
      is routed to an incompatible runner or mode. Honor documented temporary skips and
      tests intentionally run by a separate nightly or hardware lane. Estimated times affect
      load balancing, not test eligibility; do not duplicate their mechanical CI validation.

## Evidence Interpretation

These stable IDs qualify evidence; they do not independently produce graded
findings. Read supplied logs and snapshots without executing tests or fetching
missing results. Record unresolved static checks or runtime gaps through the
active review protocol.

- `L2-ci#known-flaky` [Evidence guidance]
    - Compare the actual failure signature, upstream revision, configuration and available
      baseline or retry results before treating a failure as a known flake. Historical
      issue references are investigation leads, not unconditional exemptions.
    - A familiar test name alone does not establish flakiness. A new signature or a changed
      path that explains the failure still needs investigation; a reproduced baseline
      failure does not establish a regression introduced by this PR.
- `L2-ci#main-snapshot-first` [Evidence guidance]
    - For shared-lane failures, inspect the "Rebase on main snapshot" step and the actual
      code tested before assigning blame to the PR or main. Check `source_head`,
      `effective_base` and `tested_tree` when the manifest supplies them.
    - `aligned: true` means the recorded snapshot is available, not that every PR change
      was exercised. Compare the relevant tested paths, upstream pin, selected tests and
      configuration. Unaligned or missing metadata is an evidence gap, not a passing or
      failing result for the reviewed head.
- `L2-ci#e2e-needs-npu` [Evidence guidance]
    - CPU mocks and static inspection do not establish NPU execution, numerical accuracy,
      multi-card ordering or performance. Attribute supplied hardware results to their
      revisions, model, NPU/card count, mode and workload.
    - Name the missing hardware validation for the affected path. Its absence alone is not
      a code defect, and a passing lane does not prove untested devices or configurations.
