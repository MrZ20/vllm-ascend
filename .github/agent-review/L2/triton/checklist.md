# L2 Triton Operator Domain Checklist

Apply to changed Triton kernels, their public wrappers, production callers
and tests. Use `docs/source/developer_guide/contribution/triton_operators.md`
and `docs/source/developer_guide/Design_Documents/triton_jit_warmup.md` for
operator and warmup contracts. Establish the selected caller and supported
inputs before checking a kernel; device-specific paths may use a compatible
fallback on other applicable devices.

## Operator contracts

- `L2-triton#dispatch-contract` [Default: MUST-FIX]
    - **When**: A public wrapper, production call site or device dispatch changes.
    - **Check**: Follow the caller through input validation or existing guards, output allocation,
      tiling and launch. Compare supported shapes, dtypes, strides, layouts and return values with
      the operator document and consumers.
    - **Fail if**: A supported caller selects an incompatible implementation, bypasses required
      wrapper handling, or receives changed dtype, layout or contents outside the public contract.
      A guarded restriction, compatible fallback or documented in-place operation is allowed.
- `L2-triton#indexing` [Default: MUST-FIX]
    - **When**: Grid dimensions, pointer arithmetic, masks or tile boundaries change.
    - **Check**: Derive accessed addresses from real wrapper shapes and strides, including
      reachable tails, noncontiguous layouts, padding and empty inputs. Follow masks on each
      load and store rather than assuming a later mask protects an earlier access.
    - **Fail if**: A supported input accesses outside its allocation, reads the wrong logical
      element or omits a required output. Respect caller guarantees and upstream guards instead
      of requiring unsupported shapes.
- `L2-triton#write-ownership` [Default: MUST-FIX]
    - **When**: Program partitioning, reductions, scratch storage or aliasing changes.
    - **Check**: Map writers and subsequent readers for each output or scratch region, including
      tail programs and any aliased input. Inspect initialization, atomics and ordering.
    - **Fail if**: Programs race on a value without a valid reduction protocol, a consumer can
      read unwritten storage, or an in-place write destroys input still needed by another program.
      Proven disjoint ownership and explicitly supported atomic updates are valid.
- `L2-triton#numerics` [Default: MUST-FIX]
    - **When**: Arithmetic, accumulation dtype, casts, reduction order or accuracy assertions change.
    - **Check**: Compare the formula and declared reference on supported value ranges, including
      masking identities and intermediate precision. Inspect both tolerance and maximum-error
      checks required by the contribution guide; use exact comparison for copy and index outputs
      where their semantics require it.
    - **Fail if**: Source or aligned results establish wrong values, an invalid reduction identity
      or loss of required exactness, or changed assertions accept errors outside the stated
      accuracy contract. A mathematically equivalent rewrite is not itself proof of a regression.
- `L2-triton#delivery-evidence` [Default: SHOULD-FIX]
    - **When**: An operator is introduced or its production integration or declared interface changes.
    - **Check**: Read its document under `vllm_ascend/ops/triton/docs/`, the production callers and
      the referenced test entry points. Verify that the claimed production path can reach the
      wrapper. Compare the documented parameters, constraints, side effects, reference and test
      scope with the implementation and operator template.
    - **Fail if**: Required interface documentation is absent or contradicts the changed operator,
      claimed production integration is unreachable, a referenced test entry does not exist, or
      the purported operator test bypasses the production wrapper whose behavior it claims to
      validate. Explicit preparatory helpers need not claim a production caller. Missing hardware
      results are a runtime coverage gap, not evidence that the operator is incorrect.

## Specialization and warmup

- `L2-triton#specialization` [Default: SHOULD-FIX]
    - **When**: JIT arguments, constexpr values, specialization controls or compiler options change.
    - **Check**: Trace reachable parameter domains and the supplied Triton backend's specialization
      rules. Distinguish dtype, scalar class, alignment and compiler options from tensor contents
      or launch-grid changes; inspect the reason each value needs compile-time evaluation.
    - **Fail if**: A newly specialized runtime value creates avoidable variants over the reachable
      serving domain without a compile-time requirement, or a specialization control contradicts
      an assumption used by the kernel. A finite set of required variants is valid; do not infer
      compilation solely from changing tensor data, grid size or an autotune key.
- `L2-triton#warmup-registration` [Default: SHOULD-FIX]
    - **When**: A Triton wrapper or component gains or changes warmup integration.
    - **Check**: Trace the selected component's registration through the runner's active registry
      window and `kernel_warmup()` before capture. Confirm the wrapper derives from
      `AscendTritonJitKernel` and registration and runtime use the same instance.
    - **Fail if**: Promised registration is a no-op outside the active window, is pruned as an
      unsupported wrapper, or registers an instance different from the runtime caller. Account
      for the configured warmup gate and valid late registration after cache metadata is known;
      an operator without a warmup integration is not automatically defective.
- `L2-triton#warmup-coverage` [Default: SHOULD-FIX]
    - **When**: Warmup keys, dispatch, metadata inputs or launch binding change.
    - **Check**: Compare `CompileKey`, `get_warmup_keys`, `dispatch` and `warmup_inputs` with the
      actual runtime launch domain, including supported out-of-graph paths. Check every required
      launcher argument and dtype, stride, alignment and scalar specialization represented by
      compile-only metadata.
    - **Fail if**: A claimed warmup domain omits a reachable required variant, supplies incompatible
      launch arguments or performs a data-dependent operation on compile-only metadata. Declared
      lazy-compilation paths are allowed. A deduplicated `CompileKey` alone does not prove Triton
      cache-key equivalence or runtime coverage.

## Evidence Interpretation

- `L2-triton#performance-evidence` [Evidence guidance]
    - Compare supplied operator and model measurements only under their recorded revisions,
      hardware, input shapes, configuration and measurement method. Identify the actual metric
      and baseline; a faster kernel alone does not establish an end-to-end serving improvement.
      Record missing or incomparable results as coverage gaps instead of inventing a regression.
    - For JIT claims, distinguish compilation during dummy runs, explicit warmup, graph capture
      and serving, and note cold or warm cache conditions. Autotuning, artifact loading and new
      compilation are different events; a mock registry test cannot establish device compilation.

Inspect supplied tests and results without executing them. Match accuracy
coverage to the operator's declared scope: representative real model shapes
for shared operators, or reachable shapes and parameters for model-specific
operators. CPU mocks can establish key generation and registration behavior;
NPU results are needed for numerical, compilation and performance claims.
Leave missing evidence explicit in coverage notes.
