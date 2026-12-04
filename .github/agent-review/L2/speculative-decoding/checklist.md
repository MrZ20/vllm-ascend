# L2 Speculative Decoding Checklist

Apply these checks to changes affecting draft proposal, target verification,
rejection sampling and their state or parallelism, including shared runner,
attention, cache and model code that feeds those paths.

## Dispatch and configuration

- `L2-speculative-decoding#upstream-hook-reuse` [Default: SHOULD-FIX]
    - **When**: A change introduces a draft wrapper or override.
    - **Check**: Trace the active hook in the vLLM revision pinned by
      `.github/vllm-main-verified.commit`. Compare the inputs, outputs and call order of the
      equivalent Ascend path.
    - **Fail if**: Proposal, sampling or state handling duplicates a hook that already preserves the
      needed contract.
- `L2-speculative-decoding#dispatch-eligibility` [Default: MUST-FIX]
    - **When**: A selector, guard or fallback for a speculator or attention backend changes.
    - **Check**: Compare base and head for the affected model, hardware, topology and eager/graph
      mode. Follow serving configuration to dispatch. Check that tests assert the selected path even
      when both paths produce valid tokens.
    - **Fail if**: A previously eligible supported configuration unintentionally loses its path or
      routes to an incompatible implementation.
- `L2-speculative-decoding#config-default` [Default: SHOULD-FIX]
    - **When**: A draft setting or its default changes.
    - **Check**: Trace omitted and explicit settings from parsing to the active caller. Check
      documentation and that a default regression test actually omits the setting.
    - **Fail if**: Existing opt-in behavior or the documented default changes outside the PR's
      intended contract.

## Draft loading and target interfaces

- `L2-speculative-decoding#draft-weight-loading` [Default: MUST-FIX]
    - **When**: The draft loader, checkpoint mapping or draft/target weight sharing changes.
    - **Check**: Trace checkpoint names, aliases, shards, dtype and quantization metadata to the
      consuming parameter. Verify draft-only processing of shared embeddings or LM heads preserves
      target weights.
    - **Fail if**: A supported path loads the wrong weight, omits a required shard or corrupts
      shared target parameters.
- `L2-speculative-decoding#target-features` [Default: MUST-FIX]
    - **When**: A draft consumes target hidden states.
    - **Check**: Verify capture points, layer order, normalization and token rows. Trace producer
      and consumer stages under pipeline parallelism and feature ordering across chunked prefill
      steps.
    - **Fail if**: The draft receives features from the wrong stage, layer, token or representation.
- `L2-speculative-decoding#draft-vocabulary` [Default: MUST-FIX]
    - **When**: Draft logits, candidate selection or draft-to-target token mapping changes.
    - **Check**: Follow IDs through the LM head, mapping and verification for supported identity and
      reduced vocabularies. Check the mask on sharding padding.
    - **Fail if**: An invalid padded ID can be selected or a valid draft token maps to the wrong
      target token.

## Verification and state

- `L2-speculative-decoding#verification-state` [Default: MUST-FIX]
    - **When**: Proposal or verification changes token counts, positions or slot mappings.
    - **Check**: Trace accepted, replacement and bonus tokens through target verification to the
      next step for the proper requests. Check committed lengths, slots and padding.
    - **Fail if**: The next step uses uncommitted state, advances the wrong request or mutates state
      for a padded slot.
- `L2-speculative-decoding#sampler-semantics` [Default: MUST-FIX]
    - **When**: Verification or rejection sampling changes.
    - **Check**: Compare greedy and probabilistic branches with the reference, including target
      logits processing, the first rejection, replacement and bonus tokens and emitted logprobs.
      Check regular target sampling for zero-draft requests in mixed batches.
    - **Fail if**: The supported sampling path uses the wrong distribution, emits incorrect tokens
      or logprobs, or mishandles a zero-draft request.
- `L2-speculative-decoding#verification-budget` [Default: MUST-FIX]
    - **When**: A change affects dynamic draft length or adaptive verification.
    - **Check**: Follow per-request counts from scheduling through logit offsets, verification and
      state updates. Include zero, partial, maximum and mixed budgets.
    - **Fail if**: A consumer uses scheduled, verified or accepted counts inconsistently for a
      supported request.
- `L2-speculative-decoding#request-state-isolation` [Default: MUST-FIX]
    - **When**: Reused buffers or asynchronous updates change.
    - **Check**: Follow a request through batch reorder, shrinking batches, retirement and slot
      reuse. Check for in-flight copies to and from the reused storage.
    - **Fail if**: A fresh request reads stale tokens, lengths or state, or storage is reused while
      a copy is outstanding.

## Graphs and parallelism

- `L2-speculative-decoding#draft-graph-replay` [Default: MUST-FIX]
    - **When**: FULL graph capture or replay changes.
    - **Check**: Trace padded batch shape to the attention builder and kernel; follow updates to
      per-step metadata such as sequence lengths and slot mappings and to tensor storage addresses.
    - **Fail if**: Replay observes stale per-step metadata, incompatible shapes or replaced captured
      storage.
- `L2-speculative-decoding#draft-parallelism` [Default: MUST-FIX]
    - **When**: A layout, rank guard or collective changes.
    - **Check**: Identify owners and consumers of draft inputs and KV state. Trace token order and
      per-rank shapes through gathers/scatters. Compare draft placement with existing target
      parallelism and collective order across all ranks, including padded steps.
    - **Fail if**: A supported topology loses or misorders data, changes placement outside the
      intended contract or enters different collectives across participating ranks.

## Cache and disaggregated serving

- `L2-speculative-decoding#draft-cache-layout` [Default: MUST-FIX]
    - **When**: Draft cache allocation or layout changes.
    - **Check**: Follow a cache group from its specification through allocation, writes and
      attention reads. Compare page size, block table, slot mapping, strides and valid KV length
      across users of the same storage.
    - **Fail if**: A producer and consumer address different locations or disagree on valid
      contents.
- `L2-speculative-decoding#prefix-cache-hit` [Default: MUST-FIX]
    - **When**: Speculative prefix reuse changes.
    - **Check**: Follow draft state restoration or rebuilding on a hit and positions appended during
      chunked prefill or decode. Check that warm-path tests actually hit the cache and compare
      against a cold request.
    - **Fail if**: Reuse changes output or committed state for an otherwise equivalent request.
- `L2-speculative-decoding#draft-transfer-lifecycle` [Default: MUST-FIX]
    - **When**: A change affects disaggregated prefill/decode or draft context transfer.
    - **Check**: Trace readiness of target KV and draft context. Follow failures and cancellations
      across ranks, outstanding writes to destination buffers and late completions after slot reuse.
    - **Fail if**: Decode starts before its inputs are ready, buffers are reclaimed early or a stale
      completion updates a replacement request.

## Regression coverage

- `L2-speculative-decoding#regression-assertion` [Default: SHOULD-FIX]
    - **When**: A test for a speculative path is added, changed or removed.
    - **Check**: Identify each case's actual production branch and assertion about emitted tokens,
      accepted counts, committed state or another affected result. Distinguish cases exercising
      different modes.
    - **Fail if**: Claimed coverage never checks the changed behavior or removal drops distinct
      coverage of a supported mode.
- `L2-speculative-decoding#ci-selection` [Default: SHOULD-FIX]
    - **When**: A speculative E2E or nightly case is added or moved.
    - **Check**: Trace workflow selection, test configuration and skip conditions to the executed
      draft method, graph mode, hardware and rank topology.
    - **Fail if**: The intended CI job cannot select or exercise the stated combination.
- `L2-speculative-decoding#acceptance-metrics` [Default: SHOULD-FIX]
    - **When**: Acceptance counters or a speculative benchmark comparison changes.
    - **Check**: Identify tokens counted after truncation, rejection and padding. Match baseline and
      candidate workload, model, NPU, topology and speculative length outside the variable under
      test.
    - **Fail if**: A counter misrepresents acceptance, a confounded comparison is attributed to the
      PR, or the claim substitutes acceptance, latency or throughput for a different measured
      metric.
