# L2 Speculative Decoding Domain Checklist

Apply to changed draft proposal, target verification, rejection sampling and
speculative state, including shared runner, attention, cache and model paths
that feed them. Trace only supported configurations affected by the change.
Use the supplied Ascend and upstream revisions; unavailable upstream source
or runtime evidence belongs in coverage gaps.

## Dispatch and configuration

- `L2-speculative-decoding#upstream-hook-reuse` [Default: SHOULD-FIX]
    - **When**: A draft wrapper or override adds proposal, sampling or state handling.
    - **Check**: Compare the active upstream hook and its Ascend caller at the supplied revision,
      including required inputs, outputs and call order.
    - **Fail if**: The replacement skips or changes a required upstream step that the existing
      hook would preserve. An Ascend-specific adaptation or duplication alone is not a defect.
- `L2-speculative-decoding#dispatch-eligibility` [Default: MUST-FIX]
    - **When**: Speculator or draft attention selection, a guard or a fallback changes.
    - **Check**: Follow serving configuration to the selected path and compare base and head for
      the affected model, hardware, topology and eager or graph mode.
    - **Fail if**: A supported configuration reaches an incompatible path or unintentionally
      loses its eligible implementation. Respect explicit support limits and equivalent fallbacks.
- `L2-speculative-decoding#config-default` [Default: SHOULD-FIX]
    - **When**: A speculative setting's default, parsing or consumption changes.
    - **Check**: Trace both omitted and explicit values to the active caller and compare the
      documented default and existing opt-in behavior.
    - **Fail if**: The effective value contradicts the declared contract, or an omitted value
      unintentionally enables, disables or changes speculative behavior. An intentional default
      change with consistent callers and documentation is allowed.

## Draft loading and target interfaces

- `L2-speculative-decoding#draft-weight-loading` [Default: MUST-FIX]
    - **When**: Draft checkpoint loading, aliases, sharding or shared weights change.
    - **Check**: Trace required checkpoint names to consumed parameters, including shard layout,
      dtype and quantization metadata; follow ownership of shared embeddings and LM heads.
    - **Fail if**: A required draft weight is missing or misbound, its representation is
      incompatible with the consumer, or draft-only processing corrupts shared target weights.
      Account for deliberate aliases and transformations already performed by the loader.
- `L2-speculative-decoding#target-features` [Default: MUST-FIX]
    - **When**: A draft's target hidden-state capture, assembly or consumption changes.
    - **Check**: Compare capture layers, order, normalization and token rows with the draft input
      contract. For supported pipeline or chunked-prefill paths, trace stage transfer and row
      order across chunks.
    - **Fail if**: The draft receives missing, stale or misordered target features for a supported
      request. Do not require features or stages that the selected draft method does not consume.
- `L2-speculative-decoding#draft-vocabulary` [Default: MUST-FIX]
    - **When**: Draft logits, LM heads, token mapping or candidate selection change.
    - **Check**: Follow token IDs through the draft vocabulary, any draft-to-target map and target
      verification; inspect padded shard entries and the supported reduced-vocabulary path.
    - **Fail if**: A reachable candidate is interpreted as the wrong target token or a padded
      vocabulary entry can be selected. Identity mappings are valid when the vocabularies agree.

## Verification and state

- `L2-speculative-decoding#verification-state` [Default: MUST-FIX]
    - **When**: Proposal, verification or the next-step state update changes.
    - **Check**: Trace per-request draft counts, positions and slots through accepted tokens,
      replacement or bonus tokens, and the next scheduled step.
    - **Fail if**: The next step uses uncommitted lengths or slots, advances the wrong request,
      or commits rejected or padding tokens. Include the zero-accepted and all-accepted cases
      where the changed path admits them.
- `L2-speculative-decoding#sampler-semantics` [Default: MUST-FIX]
    - **When**: Verification, rejection sampling or emitted logprobs change.
    - **Check**: Compare the applicable greedy or probabilistic branch with its reference,
      including target logits processing, first rejection, replacement and bonus sampling.
      Trace ordinary target sampling for zero-draft requests in mixed batches.
    - **Fail if**: The change alters required acceptance or output semantics, reports logprobs for
      the wrong token, or makes zero-draft requests follow incompatible speculative sampling.
      Apply only the sampling modes supported by the selected method.
- `L2-speculative-decoding#verification-budget` [Default: MUST-FIX]
    - **When**: Dynamic draft lengths, adaptive verification or per-request budgets change.
    - **Check**: Follow scheduled, verified and accepted counts through logit offsets, sampling
      and state updates for reachable zero, partial, maximum and mixed budgets.
    - **Fail if**: A consumer uses the wrong count, verification reads another request's logits,
      or a length update includes unverified tokens. Different counts are valid when their
      distinct meanings and conversions agree at each boundary.
- `L2-speculative-decoding#request-state-isolation` [Default: MUST-FIX]
    - **When**: Speculative buffers, request indexing or asynchronous state updates change.
    - **Check**: Follow draft tokens, accepted lengths and cache state through batch reorder,
      shrinking batches, retirement and slot reuse; inspect copy completion and reuse order.
    - **Fail if**: A request consumes another request's speculative state or storage is reused
      before its in-flight update completes. Existing guards or synchronization can establish
      safe reuse without clearing the entire buffer.

## Graphs and parallelism

- `L2-speculative-decoding#draft-graph-replay` [Default: MUST-FIX]
    - **When**: Draft FULL graph capture, replay or its metadata preparation changes.
    - **Check**: Trace the effective padded shape into the attention builder and kernel, and
      compare captured storage with replay updates to sequence lengths and slot mappings.
    - **Fail if**: A supported replay uses stale metadata, mismatched padded dimensions or
      replacement storage that the captured graph does not read. Check eager fallback before
      treating a shape outside capture coverage as a failure.
- `L2-speculative-decoding#draft-parallelism` [Default: MUST-FIX]
    - **When**: Draft placement, distributed layout, rank guards or collectives change.
    - **Check**: Identify draft input and KV owners and output consumers under the supported
      target topology. Trace token order, per-rank shapes and collective order, including padding.
    - **Fail if**: A participating rank lacks required data, receives misordered tokens, or enters
      an incompatible collective sequence. Target parallelism need not equal draft parallelism;
      preserve the selected draft's actual placement contract.

## Cache and disaggregated serving

- `L2-speculative-decoding#draft-cache-layout` [Default: MUST-FIX]
    - **When**: Draft cache specifications, allocation, layout, writes or reads change.
    - **Check**: Follow each affected cache group through allocation and attention, comparing page
      size, block table, slot mapping, strides and valid KV length for shared backing storage.
    - **Fail if**: A producer and consumer disagree on the location or validity of draft KV.
      Separate target and draft layouts are valid when their respective metadata stays consistent.
- `L2-speculative-decoding#prefix-cache-hit` [Default: MUST-FIX]
    - **When**: Speculative prefix reuse or the state needed after a hit changes.
    - **Check**: Trace which draft state is restored or rebuilt, then follow appended positions
      through the affected chunked-prefill or decode path and compare with the cold path.
    - **Fail if**: A reachable cache hit reuses incompatible draft state, omits required context
      or appends at the wrong position. A deliberate cold fallback is valid when it preserves
      the declared behavior.
- `L2-speculative-decoding#draft-transfer-lifecycle` [Default: MUST-FIX]
    - **When**: Disaggregated serving changes draft context transfer or readiness.
    - **Check**: Follow target KV and required draft context to decode readiness on participating
      ranks, including failure, cancellation, destination lifetime and completion identity.
    - **Fail if**: Decode runs before its required context is ready, a transfer outlives its
      destination, or a stale completion updates a replacement request. No draft transfer is
      required when the supported decode path reconstructs that context locally.

## Regression coverage

- `L2-speculative-decoding#regression-assertion` [Default: SHOULD-FIX]
    - **When**: A speculative regression test or parameterized case is added, modified or removed.
    - **Check**: Trace the production entry point and the assertion on emitted tokens, accepted
      counts or committed cache state. Identify distinct branches represented by mode cases.
    - **Fail if**: The claimed regression can remain broken while the changed test passes, a
      changed case silently stops covering its stated mode, or removing a case drops a distinct
      supported branch or assertion without equivalent replacement coverage. Equivalent duplicate
      cases may be consolidated; absent runtime results alone are not a defective test.
- `L2-speculative-decoding#ci-selection` [Default: SHOULD-FIX]
    - **When**: A speculative E2E or nightly case is added, moved or reconfigured.
    - **Check**: Follow workflow selection, suite configuration, parameters and skip conditions
      to the intended draft method, graph mode and hardware or rank topology.
    - **Fail if**: A case intended for that lane cannot be selected or is always skipped there,
      or the selected configuration exercises a different speculative path. Explicitly manual
      cases and unsupported topology exclusions are allowed.
- `L2-speculative-decoding#acceptance-metrics` [Default: SHOULD-FIX]
    - **When**: Acceptance accounting or a speculative benchmark comparison changes.
    - **Check**: Trace numerator and denominator after truncation, rejection and padding.
      Compare baseline and candidate workload, model, NPU, topology and speculative length.
    - **Fail if**: Counters include invalid tokens or inconsistent units, or a comparison claims
      an effect that its measured metric and differing conditions cannot establish. A declared
      multi-variable comparison is valid when its conclusions respect those limits.

## Evidence Interpretation

Read supplied results without running tests. Attribute them to their recorded
revision, selected draft method, graph mode and topology; unmatched or missing
results leave runtime coverage unverified. A dispatch test must identify the
selected implementation, and a default test must omit the setting it claims to
cover. A prefix-cache regression needs evidence of an actual hit as well as an
output or committed-state comparison. CPU mocks can establish indexing and
control flow, but do not establish NPU numerical correctness, graph replay or
transfer completion. Acceptance rate alone does not establish latency or
throughput improvement. Record such remaining questions as coverage gaps.
