# L2 CI Domain Checklist

## Workflow authoring

- `L2-ci#self-hosted-bot-jobs` [Default: SHOULD-FIX]
    - **When**: A bot or orchestration job changes runners.
    - **Check**: Resolve its runner labels and purpose. The self-hosted CPU pool includes
      `linux-amd64-cpu-2-hk`.
    - **Fail if**: A bot job uses a GitHub-hosted or NPU runner.
- `L2-ci#container-contract` [Default: SHOULD-FIX]
    - **When**: A job depends on tools beyond those provided by the runner contract.
    - **Check**: Inspect its declared container, the corresponding image in
      `.github/workflows/dockerfiles/` and its scheduled image build.
    - **Fail if**: A step depends on undeclared tooling available only on some runner hosts.
- `L2-ci#comment-body-not-argv` [Default: MUST-FIX]
    - **When**: A shell step consumes contributor-controlled text such as a PR title, comment or
      branch name.
    - **Check**: Follow the value through workflow expansion to the shell. Use a file or a quoted
      environment variable for text.
    - **Fail if**: Untrusted text becomes shell syntax.
- `L2-ci#persist-credentials-false` [Default: SHOULD-FIX]
    - **When**: A job checks out code with `actions/checkout`.
    - **Check**: Inspect its credential persistence option and later Git operations.
    - **Fail if**: Checkout leaves credentials in the worktree without an explicit need to push.
- `L2-ci#untrusted-code-isolation` [Default: MUST-FIX]
    - **When**: A workflow handles fork PR code or uses privileged credentials.
    - **Check**: Identify the revision defining the workflow, the code each step runs and the
      credentials those steps inherit.
    - **Fail if**: A privileged workflow can be redefined by a PR, or a credential-bearing step
      executes untrusted PR code.
- `L2-ci#concurrency-group` [Default: SHOULD-FIX]
    - **When**: Multiple triggers or comments can schedule overlapping work for the same PR or
      issue.
    - **Check**: Follow writes or shared state and the workflow concurrency key.
    - **Fail if**: Competing runs can interleave updates because the group is absent or keyed to the
      wrong object.

## Test selection

- `L2-ci#select-tests-hints` [Default: SHOULD-FIX]
    - **When**: A change adds, moves or changes the selection of tests.
    - **Check**: Follow the applicable selector, including `merge_extra_recommended_tests.py` and
      `estimated_times.yaml`, to the chosen test.
    - **Fail if**: The intended CI lane can no longer select the test.
- `L2-ci#e2e-needs-npu` [Default: SHOULD-FIX]
    - **When**: A test lane or validation claim covers E2E or NPU performance.
    - **Check**: Match the selected runner, hardware, configuration and recorded measurements to the
      claim.
    - **Fail if**: A changed lane cannot exercise its stated NPU case, or reported validation is
      contradicted by the hardware actually used. Record missing runs as evidence gaps.

## Evidence Interpretation

Use these notes only when interpreting job evidence. Neither entry establishes
a code finding.

- Known flakes (`L2-ci#known-flaky`): compare sleep_wake failures (#19063/#19686)
  and test_d3 import-order failures (#21410) to their recorded signatures.
  A test name alone does not settle attribution.
- Shared-lane baselines (`L2-ci#main-snapshot-first`): check the effective
  base and the “Rebase on main snapshot” step before attributing a failure to
  the PR.
