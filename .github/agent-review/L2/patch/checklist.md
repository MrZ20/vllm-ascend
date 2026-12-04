# L2 Patch Domain Checklist

Apply these rules to changed upstream monkey-patches under `vllm_ascend/patch/`.
The catalog in `vllm_ascend/patch/__init__.py` describes patches; it does not
activate them. Runtime imports live in `vllm_ascend/patch/platform/__init__.py`
and `vllm_ascend/patch/worker/__init__.py`, selected by `vllm_ascend.utils.adapt_patch`.
Use `docs/source/developer_guide/Design_Documents/patch.md` for the lifecycle
and catalog requirements.

## Activation and scope

- `L2-patch#registered` [Default: MUST-FIX]
    - **When**: A patch is added, moved, removed, or changes its installation path.
    - **Check**: Trace its runtime import or explicit installer from platform
      initialization or worker construction to the patched consumer. Check process
      boundaries, import order and version, hardware or feature guards; a catalog
      comment alone cannot install a patch.
    - **Fail if**: A required patch is never installed, runs after its consumer has
      captured the original binding, or installs in a process or configuration where
      it is invalid. A helper imported by an active patch or a deliberate feature-local
      installer does not require another unconditional import.
- `L2-patch#minimal-target` [Default: SHOULD-FIX]
    - **When**: A patch adds or broadens upstream symbol replacements.
    - **Check**: Compare the assigned symbols and their callers with the stated need
      and available extension points. Check the catalog's explanation for broad
      targets such as `torch.distributed` functions or entire upstream classes.
    - **Fail if**: Added replacements affect unrelated consumers without a necessary
      adaptation or an explanation of why narrower targets cannot serve the use
      case. A broad target required by the shared upstream interface is allowed
      when its scope and preserved behavior are established.
- `L2-patch#behavior-audit` [Default: MUST-FIX]
    - **When**: A patch changes upstream semantics or the condition that enables a
      replacement.
    - **Check**: Follow installation and call-time guards, including the feature-off
      path, then compare supported callers with the saved upstream implementation.
      Establish which models, processes and configurations actually receive the
      replacement and whether the PR explains any intended unconditional change.
    - **Fail if**: A supported caller outside the intended adaptation receives changed
      semantics, or a disabled feature no longer preserves its promised upstream
      behavior. Compatibility fixes can intentionally apply to all Ascend users;
      the absence of a new feature switch alone is not a defect.

## Catalog and configuration

- `L2-patch#catalog-entry` [Default: SHOULD-FIX]
    - **When**: A patch is added, removed, or changes its targets, purpose or implementation.
    - **Check**: Compare the corresponding entry in `vllm_ascend/patch/__init__.py`
      with the assignments and guards. It must explain the targets, why the patch
      is needed, how it works, and the related upstream PR or why none exists.
    - **Fail if**: The changed patch lacks an entry or leaves its targets, rationale
      or mechanism missing or materially stale. Removing a patch also removes its
      obsolete entry. Report a missing removal plan under the next rule once.
- `L2-patch#upstream-plan` [Default: SHOULD-FIX]
    - **When**: A patch is added or changes the upstream limitation it works around.
    - **Check**: Read the catalog's future plan and any supplied upstream evidence.
      The plan should identify the upstream fix, extension point or compatibility
      condition that would let the patch be removed across supported revisions.
    - **Fail if**: The new or changed patch has no meaningful removal condition, or
      its plan still refers to an unrelated limitation. An upstream PR number is
      not mandatory when the missing extension point and removal condition are
      explained; missing lifecycle documentation alone is not a runtime blocker.
- `L2-patch#deprecated-channel` [Default: SHOULD-FIX]
    - **When**: A patch changes a feature switch that has migrated from an environment
      variable to additional config, such as balance scheduling.
    - **Check**: Trace typed additional config through patch activation and compare
      the legacy fallback with the documented migration behavior. Inspect the
      deprecation notice and the handling of configurations supplying both channels.
    - **Fail if**: The patch makes a deprecated environment variable the only working
      switch, bypasses the supported additional-config path, or drops its deprecation
      notice while retaining the old channel. A documented compatibility fallback
      is allowed; review wholly new configuration channels under L1.

## Evidence Interpretation

- Inspect the actual upstream revision and import/installation path before claiming
  a patch is stale or inactive. An unavailable upstream checkout or release history
  leaves a coverage gap, not evidence that an upstream PR has already shipped.
- Import-only or mocked unit tests establish only the paths they exercise. Process
  startup, feature-off behavior and NPU performance require the corresponding
  supplied evidence. Record missing runtime evidence separately from source-proven
  registration, guard or behavior defects.
