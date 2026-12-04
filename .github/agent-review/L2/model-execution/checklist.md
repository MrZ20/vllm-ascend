# L2 Model Execution Domain Checklist

Check inheritance across the main worker and V2 model runner, the
self-contained 310P stack, attention and compilation against the upstream
vLLM revision used by the plugin.

- `L2-exec#override-contract` [Default: MUST-FIX]
    - **When**: A worker or runner method changes its signature, return value or call order.
    - **Check**: Trace callers and applicable overrides in `worker/worker.py`,
      `worker/v2/model_runner.py`, `_310p/worker_310p.py` and `_310p/worker/v2/model_runner.py`.
      Include startup and model loading, memory and KV allocation, input and attention preparation,
      graph capture, execution and sampling as applicable.
    - **Fail if**: A live Ascend implementation or caller no longer satisfies the upstream contract.
- `L2-exec#attention-positional` [Default: MUST-FIX]
    - **When**: Attention backend, metadata builder or implementation parameters change.
    - **Check**: Match positional arguments in construction and forward calls across affected FA,
      MLA, SFA, DSA and FlashMLA implementations.
    - **Fail if**: A supported backend binds the wrong value or cannot be called.
- `L2-exec#310p-parity` [Default: SHOULD-FIX]
    - **When**: A V2 runner or attention change affects behavior also implemented by the 310P stack.
    - **Check**: Trace inheritance and 310P's own attention, fused MoE, ops and quantization
      implementations for that behavior.
    - **Fail if**: 310P silently diverges for a configuration it supports.
- `L2-exec#hardware-profile` [Default: SHOULD-FIX]
    - **When**: A change adds device-specific selection for A2, A3, A5 or 310P.
    - **Check**: Compare the branch with HardwareProfile and HardwareCapability in
      `device/hardware_profile.py`.
    - **Fail if**: A new call-site chip check duplicates capability policy that belongs in the
      hardware profile.
- `L2-exec#310p-containment` [Default: SHOULD-FIX]
    - **When**: A change introduces 310P-specific execution logic.
    - **Check**: Locate the applicable override in `vllm_ascend/_310p/` and review the rationale for
      a branch elsewhere.
    - **Fail if**: Shared code gains an unjustified 310P-specific path.
- `L2-exec#model-runner-justified` [Default: SHOULD-FIX]
    - **When**: A change introduces new model runner behavior.
    - **Check**: Identify the upstream or plugin extension point considered, the reason a runner
      change is necessary, and the NPU performance and model compatibility implications.
    - **Fail if**: The change duplicates an applicable extension point or its rationale leaves the
      affected execution or compatibility contract unexplained.
