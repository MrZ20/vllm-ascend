# L2 Triton Operator Checklist

Use the [Triton operator contribution guide](../../../../docs/source/developer_guide/contribution/triton_operators.md)
for kernels, public wrappers, callers and tests. For changes under
`tests/ut/ops/`, apply these checks only to tests exercising a Triton
operator or its callers.

- `L2-triton#dispatch-contract` [Default: MUST-FIX]
    - **When**: A PR replaces a kernel, adds a fast path or changes a routing predicate.
    - **Check**: Trace the caller's algorithm choice, implementation eligibility and fallback into
      their wrappers. Match each path's dtype, shape, layout, optional arguments, output allocation
      and mutations. For a split between old and new kernels, check the constraint or experiments
      supporting the split and representative inputs on both sides. If benchmarks regress in part of
      the range, check whether the cause and need for two implementations are established.
    - **Fail if**: A supported input reaches an incompatible implementation, loses its fallback or
      violates the caller contract. Treat a missing justification or measurement for a split
      separately from a demonstrated dispatch failure.
- `L2-triton#indexing` [Default: MUST-FIX]
    - **When**: Launch dimensions, indexing, strides or masks change.
    - **Check**: Derive each load and store from program IDs and tile indices. Include tails,
      padding, sentinels and supported empty inputs. Check stride units and integer width before
      pointer addition. For independent buffers sharing a grid sized by their maximum length, check
      each mask for both relative lengths.
    - **Fail if**: A supported shape or stride causes an invalid access or misses valid elements.
- `L2-triton#write-ownership` [Default: MUST-FIX]
    - **When**: An in-place update or cache write changes.
    - **Check**: Identify the program owning each destination, readers of its old value and the
      stream ordering under the declared input contract.
    - **Fail if**: Stores overlap, clobber live history or write to padded slots.
- `L2-triton#numerics` [Default: MUST-FIX]
    - **When**: Data movement, a reduction, casts or fused arithmetic change.
    - **Check**: Compare values and rounding points with an independent reference. For data movement
      check exact values. Determine whether two tested modes share the computation under test.
    - **Fail if**: A supported input returns incorrect values or exceeds the required tolerance.
      Record missing independent accuracy evidence as a gap.
- `L2-triton#specialization` [Default: SHOULD-FIX]
    - **When**: A JIT signature, launch argument, dispatch choice or warmup path changes.
    - **Check**: Trace token counts, strides, optional pointers and launch options to concrete
      variants. Compare predicted variants with reported compilation counts. Match the chosen
      component's warmup registration window, variants and wrapper to runtime.
    - **Fail if**: A changing argument needlessly specializes the kernel or warmup misses a required
      variant or uses a different compiled wrapper.
- `L2-triton#performance-evidence` [Default: SHOULD-FIX]
    - **When**: A change claims a speedup or regression.
    - **Check**: Match the baseline, shapes, hardware and timing scope. Inspect the grid for the
      measured workload, including single-token decode when relevant.
    - **Fail if**: The reported comparison measures a different workload or confounds the claimed
      effect. Record missing measurements as gaps. Grid size or possible compiler behavior alone
      cannot establish a regression.
- `L2-triton#delivery-evidence` [Default: SHOULD-FIX]
    - **When**: A PR adds or changes a production operator, wrapper or its tests.
    - **Check**: Match operator documentation, integration, accuracy and performance evidence to
      supported devices, model baselines and representative boundaries/fallbacks. Follow each test
      to its actual path and assertion. Within each suite, extend `test_<operator>.py` with
      functions or parameters per scenario. Keep CPU tests for host dispatch and argument handling;
      compare duplicate CPU/NPU cases for distinct behavior and assertions before suggesting
      removal.
    - **Fail if**: A required deliverable is absent, tests are split without following the
      per-operator convention, or tests claiming coverage do not exercise and check the supported
      behavior. A model smoke test alone does not establish operator accuracy. Record unverified
      runtime comparisons with their device and path.
