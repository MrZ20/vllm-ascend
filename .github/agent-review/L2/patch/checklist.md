# L2 Patch Domain Checklist

The catalog in `vllm_ascend/patch/__init__.py` governs platform patches applied
globally before workers start and worker patches applied per worker.

- `L2-patch#registered` [Default: MUST-FIX]
    - **When**: A patch file or its target changes.
    - **Check**: Trace catalog registration, classification and load order for the affected process.
    - **Fail if**: The patch never loads on its supported path or its classification applies it in
      the wrong process.
- `L2-patch#catalog-entry` [Default: SHOULD-FIX]
    - **When**: A patch is added or its behavior changes.
    - **Check**: Compare the catalog's targets, why, how and future_plan fields with the
      implementation. Include related_pr when one exists.
    - **Fail if**: The entry is missing or leaves the target, rationale, implementation or future
      plan undocumented.
- `L2-patch#upstream-plan` [Default: MUST-FIX]
    - **When**: A patch introduces or extends a dependency on an upstream implementation detail.
    - **Check**: Read its future_plan and any related PR for a concrete condition under which the
      patch can be removed.
    - **Fail if**: Neither a removal plan nor a tracked upstream change bounds the lifetime of the
      patch.
- `L2-patch#minimal-target` [Default: SHOULD-FIX]
    - **When**: A patch replaces an upstream symbol or broadens its target set.
    - **Check**: Identify which callers need the behavior and read the justification for any broad
      override, especially process-wide functions.
    - **Fail if**: The patch reaches beyond its intended callers without an explicit rationale.
- `L2-patch#deprecated-channel` [Default: SHOULD-FIX]
    - **When**: A patch introduces a configuration switch or retains a deprecated environment
      switch.
    - **Check**: Trace additional config as the primary switch and the documented deprecation of the
      legacy environment variable.
    - **Fail if**: A new patch is environment-only, or an existing deprecated switch becomes primary
      again.
- `L2-patch#behavior-audit` [Default: SHOULD-FIX]
    - **When**: A patch changes upstream behavior for plugin users.
    - **Check**: Compare behavior with the feature enabled and disabled, including callers sharing a
      globally patched symbol.
    - **Fail if**: Users outside the intended feature receive altered semantics without a switch or
      an explicit project-wide justification.
