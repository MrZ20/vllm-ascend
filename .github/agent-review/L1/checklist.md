# L1 Global Checklist

Apply these project-specific constraints across domains. Cite the stable rule
ID and establish the impact in the changed path.

## Configuration

- `L1#no-new-env-vars` [Default: SHOULD-FIX]
    - **When**: A change adds a user-facing environment switch.
    - **Check**: Prefer typed additional config. For a value required before config exists, check
      the bootstrap justification, `VLLM_ASCEND_*` naming, registration in `vllm_ascend/envs.py` and
      documentation.
    - **Fail if**: An environment switch bypasses additional config without need, or an exceptional
      bootstrap switch lacks the project registration, naming or documentation.
- `L1#no-raw-dict-config` [Default: SHOULD-FIX]
    - **When**: A change introduces a user-facing additional config key.
    - **Check**: Follow the key through typed parsing in `vllm_ascend/ascend_config.py`, the
      consumer and the additional configuration table.
    - **Fail if**: The key bypasses typed sub-config parsing, lacks its documentation or
      unnecessarily ties the public name to one workload.

## NPU hot paths

- `L1#no-item-sync` [Default: MUST-FIX]
    - **When**: A step adds a scalar or list read from a device tensor.
    - **Check**: Trace tensor residency, frequency, scheduling impact and available profiling.
      Account for existing synchronization and CPU-resident values.
    - **Fail if**: The change introduces an avoidable or unjustified host wait on a per-step NPU hot
      path. Cite the actual synchronization point and its impact.
- `L1#no-cpu-transfer-hot-path` [Default: SHOULD-FIX]
    - **When**: Execution adds a copy between host and device.
    - **Check**: Verify source and destination residency, per-step frequency and whether the data
      can stay in place or on device.
    - **Fail if**: The change adds an avoidable transfer in an active hot path.

## Shared state and architecture

- `L1#no-new-globals` [Default: SHOULD-FIX]
    - **When**: A module adds mutable process-wide state.
    - **Check**: Trace who owns, mutates and resets it across requests or workers. Allow constants
      and immutable configuration.
    - **Fail if**: A new mutable global lacks a necessary shared lifetime or isolation for its
      consumers.
- `L1#model-registry-pattern` [Default: MUST-FIX]
    - **When**: A change introduces or modifies an Ascend model adapter.
    - **Check**: Trace registration through `vllm_ascend/models/__init__.py` and the inherited
      upstream model interface.
    - **Fail if**: The adapted model cannot be selected or invoked through the supported registry
      and interface.
