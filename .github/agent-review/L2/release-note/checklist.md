# L2 Release Note Checklist

Apply these rules to release fragments and to user-visible changes that may
need a fragment even when none appears in the diff. The reader is a user of
the released wheel or Docker image.

## Fragment selection

- `L2-rn#fragment-required` [Default: SHOULD-FIX]
    - **When**: The PR changes released behavior, model/hardware/operator support, a public API or
      switch, a default, a dependency/toolchain, performance or a user-observable bug. A new or
      substantially expanded guide for a brand-new scenario also qualifies.
    - **Check**: Look for `release_notes/fragments/<PR number>.yaml` describing the net change
      relative to the previous release. Account for cancellations below.
    - **Fail if**: A qualifying change has no matching fragment in the PR.
- `L2-rn#no-fragment-for-internal` [Default: SHOULD-FIX]
    - **When**: A fragment accompanies internal refactoring, code moves, logging, typing, tests, CI,
      development tooling, small documentation edits or unreleased plumbing.
    - **Check**: Identify what a released-wheel or image user would observe.
    - **Fail if**: The fragment describes only internal work.
- `L2-rn#cancelled-pr-fragment` [Default: SHOULD-FIX]
    - **When**: The PR fixes or reverts an unreleased change.
    - **Check**: Establish whether the behavior shipped and whether the original fragment is still
      pending. Check which parts of the behavior survive.
    - **Fail if**: The fix advertises a bug users never received or a pending fragment still
      promises canceled behavior.

## Fragment content

- `L2-rn#user-language` [Default: SHOULD-FIX]
    - **When**: A fragment describes a change affecting users.
    - **Check**: Read it without the diff and verify exact switch names against the interface.
    - **Fail if**: A user cannot identify the effect or the named switch is incorrect.
- `L2-rn#perf-scenario` [Default: SHOULD-FIX]
    - **When**: A fragment claims a performance improvement.
    - **Check**: Match its model, workload, hardware and measured effect or concrete user-visible
      mechanism to the PR evidence.
    - **Fail if**: The scenario or effect is missing, or a quoted number lacks supporting
      measurement.
- `L2-rn#breaking-migration` [Default: SHOULD-FIX]
    - **When**: A public setting, default or compatibility contract changes.
    - **Check**: Identify old and new behavior, the exact switch, the migration action and what
      happens without action.
    - **Fail if**: An affected user cannot determine how to migrate or the default result.
- `L2-rn#bugfix-symptom` [Default: SHOULD-FIX]
    - **When**: A fragment describes a bug fix.
    - **Check**: Identify the observable symptom and its trigger.
    - **Fail if**: Only the internal root cause is given or the stated trigger is incorrect.
- `L2-rn#yaml-format` [Default: SHOULD-FIX]
    - **When**: A PR adds or changes a fragment.
    - **Check**: Compare its schema, category and required fields with
      `release_notes/TEMPLATE.yaml`.
    - **Fail if**: The release aggregation cannot consume the fragment correctly.
