# L2 Model Execution Domain Checklist

Apply these rules to changed inheritance and dispatch boundaries in
`vllm_ascend/worker/`, `vllm_ascend/_310p/`, `vllm_ascend/attention/` and
`vllm_ascend/compilation/`. Trace the selected implementation and its callers
at the reviewed revisions; a similarly named method in another backend does
not by itself establish that the backend needs a change.

## Inherited interfaces

- `L2-exec#override-contract` [Default: MUST-FIX]
    - **When**: A worker or model-runner method, its caller, or a shared upstream
      interface changes its arguments, result, initialization order or state contract.
    - **Check**: Follow the relevant base method, `super()` calls and selected overrides
      in `vllm_ascend/worker/worker.py`, `vllm_ascend/worker/v2/model_runner.py`,
      `vllm_ascend/_310p/worker_310p.py` and `vllm_ascend/_310p/worker/v2/model_runner.py`.
      Check version guards and inherited behavior
      before requiring an override update.
    - **Fail if**: A supported call reaches an incompatible override or consumes a
      result or state that the override no longer provides. An unchanged subclass
      that inherits the compatible implementation needs no mechanical edit.
- `L2-exec#attention-positional` [Default: MUST-FIX]
    - **When**: An attention constructor, metadata-builder interface, `forward`
      signature or shared attention call site changes.
    - **Check**: Trace backend selection and the actual positional and keyword
      arguments through the affected `AttentionBackend`, `AttentionMetadataBuilder`
      and implementation. Include wrappers and inherited implementations, and compare
      parameter meaning as well as arity at the applicable upstream revision.
    - **Fail if**: A reachable backend binds an argument to the wrong parameter,
      rejects a supported call, or receives incompatible metadata or output storage.
      Independent backend interfaces and compatible optional arguments are exempt.

## Hardware boundaries

- `L2-exec#310p-parity` [Default: SHOULD-FIX]
    - **When**: A shared runner, attention or cache behavior changes and the 310P
      stack inherits or separately implements the affected behavior.
    - **Check**: Compare the shared path with the selected `_310p/` runner and
      attention implementation, including its own operators and quantization.
      Establish which behavior is supported on both paths and whether inheritance
      already supplies the fix.
    - **Fail if**: A concrete shared contract or fix is lost in the 310P override,
      leaving an affected supported case inconsistent. Intentional hardware-specific
      behavior and features explicitly unsupported on 310P do not require parity.
- `L2-exec#hardware-profile` [Default: SHOULD-FIX]
    - **When**: Shared execution code adds hardware-dependent dispatch or changes a
      hardware capability, policy or implementation family.
    - **Check**: Resolve the semantic contract in `vllm_ascend/device/hardware_profile.py`
      and its consumers. A capability establishes only its documented contract;
      model, dtype, shape, configuration and runtime preconditions still apply.
    - **Fail if**: Shared business logic bypasses the profile contract with a new
      device-name check, or routes a configuration to behavior outside the selected
      profile's contract. Hardware detection inside the device package and documented fallback
      or rejection paths are valid.
- `L2-exec#310p-containment` [Default: SHOULD-FIX]
    - **When**: A change introduces a 310P-specific implementation or a new 310P
      branch outside `vllm_ascend/_310p/`.
    - **Check**: Distinguish shared selection and interfaces from the 310P algorithm,
      state and operator implementation. Inspect the existing `_310p/` extension
      point and the reason the changed behavior must live in common code.
    - **Fail if**: 310P-only implementation is added to shared execution without a
      shared-interface requirement, or its state or behavior leaks into another
      hardware path. Common capability-based dispatch and necessary integration
      hooks are not containment violations.

## Evidence Interpretation

- Use the local upstream revision recorded for the review. If the required parent
  implementation is unavailable, record the unresolved interface as a coverage gap;
  do not infer a signature mismatch from method names or an unrelated revision.
- Attribute hardware results to their tested tree, upstream revision, backend and
  configuration. Success on one device or backend does not establish another's
  behavior. Missing NPU, graph-mode or 310P evidence is a runtime gap, not proof of a
  defect; a concrete source-level incompatibility can still support a finding.
