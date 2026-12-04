# L0 General Defect Baseline

Apply these checks to every review. A default severity assumes the stated
failure is reachable and its impact is established.

- `general#runtime-crash` [Default: MUST-FIX]
    - **When**: An execution path, parser, loader or dispatch branch changes.
    - **Check**: Trace valid inputs, lookups, divisors, shapes, dtypes and devices to the modified
      operation.
    - **Fail if**: A supported input reaches an unhandled exception or an operation incompatible
      with its inputs.
- `general#logic-boundary` [Default: MUST-FIX]
    - **When**: A condition, loop, slice or fallback changes.
    - **Check**: Trace supported boundaries, including empty, single-element and padded cases where
      applicable.
    - **Fail if**: The branch or index produces incorrect behavior, including an incomplete fix for
      the PR's stated case.
- `general#contract-break` [Default: MUST-FIX]
    - **When**: A signature, return value, exception, default or shared configuration changes.
    - **Check**: Compare live callers, subclasses and upstream interfaces at the relevant revision.
    - **Fail if**: A supported consumer still relies on an incompatible contract.
- `general#state-lifecycle` [Default: MUST-FIX]
    - **When**: A change affects caches, buffers, locks, handles, asynchronous tasks or
      request-scoped state.
    - **Check**: Follow allocation, reuse, retirement and cleanup through consecutive requests and
      reachable error paths.
    - **Fail if**: A resource leaks, stale state affects another request, or storage is reused while
      in flight.
- `general#concurrency-order` [Default: MUST-FIX]
    - **When**: A thread, async task, rank guard or collective changes.
    - **Check**: Trace shared writes, locking and entry order across participating tasks or ranks.
    - **Fail if**: A supported schedule or topology admits a race, deadlock or mismatched
      collective.
- `general#silent-corruption` [Default: MUST-FIX]
    - **When**: Code changes error handling, fallback routing, slicing or numerical conversion.
    - **Check**: Compare output values, order and error signaling to the supported contract.
    - **Fail if**: A real failure is hidden or a reachable path returns incorrect data as a
      successful result.
- `general#test-validity` [Default: SHOULD-FIX]
    - **When**: A PR adds or modifies a test.
    - **Check**: Trace the test's selection, executed branch and assertion for the behavior it
      claims to cover.
    - **Fail if**: The test cannot reach the target, skips in the claimed mode or would still pass
      with the claimed behavior broken.

## Do Not Report

- Mechanical formatting, sorting and lint issues already enforced by CI.
- Pure naming, style and refactoring preferences.
- An unrelated pre-existing problem the PR neither worsens nor makes newly reachable.
- A hypothetical problem with no supported trigger or concrete source evidence.
