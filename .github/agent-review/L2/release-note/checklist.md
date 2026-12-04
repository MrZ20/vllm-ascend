# L2 Release Note Checklist

Use these checks for changed release fragments and when deciding whether a PR
needs one. Read `release_notes/README.md` and `release_notes/TEMPLATE.yaml` at
the reviewed revision. The audience is a user upgrading a released wheel or
Docker image; assess the net user-visible change rather than each commit.

## Fragment inclusion

- `L2-rn#fragment-required` [Default: SHOULD-FIX]
    - **When**: The PR changes behavior users can observe in a released artifact or adds a
      substantial guide for a brand-new scenario.
    - **Check**: Compare the code and public documentation with the PR's fragment entries.
      Cover new models, hardware, operators and features; APIs/configuration; breaking,
      deprecated or default behavior; dependencies/toolchains; performance; and shipped bugs.
    - **Fail if**: An established user-facing change has no corresponding entry in
      `release_notes/fragments/<PR number>.yaml` or a supported suffixed fragment. Internal
      changes and changes that cancel out before release follow the exceptions below.
- `L2-rn#no-fragment-for-internal` [Default: SHOULD-FIX]
    - **When**: A fragment describes a refactor, code move, logging/typing cleanup, tests,
      CI/build tooling, a small documentation edit or preparation for a future feature.
    - **Check**: Trace whether the change has an observable effect for released-artifact
      users. Separate internal work from any user-facing behavior in the same PR.
    - **Fail if**: An entry presents implementation-only work as a released capability or
      gives users no observable change. Substantial guides for new scenarios are eligible
      under `documentation`; genuinely uncertain inclusion follows the README's preference
      to retain an entry for release-manager review.
- `L2-rn#cancelled-pr-fragment` [Default: SHOULD-FIX]
    - **When**: A PR fixes or reverts an earlier change that may not have shipped.
    - **Check**: Use available release history and active versus archived fragments to
      establish what users received. Compare the remaining behavior with the earlier entry.
    - **Fail if**: A proven zero-net-change fix/revert leaves an active fragment announcing
      cancelled behavior, or adds an entry claiming a bug existed in a released artifact
      when it did not. Remove or amend only the cancelled portion; preserve surviving
      changes and archived release history. A fix/revert of shipped behavior needs its own
      user-facing entry; unknown release status is not proof that no fragment is needed.

## Fragment content

- `L2-rn#user-language` [Default: SHOULD-FIX]
    - **When**: A fragment entry is added or its described behavior changes.
    - **Check**: Read it without the diff, then compare its claimed capability, scope,
      defaults and exact public switch names with the implementation and user documentation.
    - **Fail if**: Users cannot tell what changes for them or how to enable an opt-in feature,
      or the entry misstates the public interface. Internal names are acceptable when they
      are also an actual user interface or explain an actionable limitation.
- `L2-rn#perf-scenario` [Default: SHOULD-FIX]
    - **When**: A fragment claims a performance improvement.
    - **Check**: Identify the affected model/workload, hardware and enabling configuration.
      Match quantitative claims to supplied comparable measurements; without a benchmark,
      check the precise work or synchronization eliminated or reduced in the changed path.
    - **Fail if**: The entry omits the applicable scenario or effect, invents numbers,
      overgeneralizes supplied measurements or uses unsupported claims such as "faster".
      A concrete qualitative mechanism supported by the code is allowed by the README;
      missing benchmark results alone do not make such an entry invalid.
- `L2-rn#breaking-migration` [Default: SHOULD-FIX]
    - **When**: A public API, switch, default, deprecation or configuration behavior changes.
    - **Check**: Compare old and new behavior, exact names and defaults, the applicable
      category, required migration and the result of leaving an existing setup unchanged.
    - **Fail if**: The fragment omits or misstates a migration users need, hides a breaking
      change under a nonbreaking description, or leaves the new default and consequence
      unclear. An additive option that preserves existing use needs its name/default/effect,
      not an invented migration step.
- `L2-rn#bugfix-symptom` [Default: SHOULD-FIX]
    - **When**: A fragment describes a fix for a bug users could have encountered.
    - **Check**: Match the symptom, triggering conditions and affected model or feature with
      the corrected behavior and available evidence.
    - **Fail if**: The text only narrates an internal root cause, names the wrong affected
      scenario or claims a broader fix than the change supports. Root-cause detail is useful
      when it helps users recognize the symptom.
- `L2-rn#yaml-format` [Default: MUST-FIX]
    - **When**: A release fragment or its structure changes.
    - **Check**: Read the template and `parse_fragment` in
      `.agents/skills/vllm-ascend-release/scripts/collect_release_notes.py`. Check the filename
      and matching `pr`, nonempty `entries`, allowed categories, nonempty text and optional
      field types against what the aggregation code accepts.
    - **Fail if**: The changed fragment cannot be parsed or accepted by aggregation, or its
      PR identifier misattributes the entry. Supported suffixed filenames and multiple
      entries are valid; formatting preferences alone are not findings.

## Evidence Interpretation

- Cite the public behavior or fragment text that establishes the inclusion or
  wording problem. Missing measurements and unavailable release history are
  validation gaps unless they contradict a concrete claim.
- Read supplied artifacts and parser source; do not execute aggregation or
  fetch release history during review. Do not infer that an unarchived
  fragment alone proves a change never shipped.
