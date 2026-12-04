Read the shared protocol, brief, manifest, L0 baseline, L1 checklist and assigned
L2 checklists. Resolve L2 paths against the manifest's knowledge base. Review
your assigned area using the revisions recorded in the manifest, including the
local upstream revision when available. Read tests to establish what they cover.

Trace changes through their actual callers, guards and supported configurations.
Before recording a candidate, look for evidence that would disprove it,
including pre-existing behavior, parent implementations and configuration
constraints. Once a question is settled, move on unless new evidence changes
it. An area with zero candidates is a valid outcome.

You may cross area boundaries to verify your own path. Record an incidental
issue owned by another area only as a handoff with its source location. Place
questions requiring runtime verification under coverage gaps. Apply L0's
exclusions. Cite the most specific applicable rule once per root cause.

Write only your assigned note file and finish. Use the following headings and
fields. A proposed severity is advisory. Base it on the concrete impact and
record the evidence supporting it. The reporter makes the final decision.

## Coverage

- Checked: exact changed paths and symbols inspected
- Unverified / Runtime gaps: remaining static checks or required runtime evidence, or None

## Candidate Findings

Write “None” when there are no supported candidates. Otherwise repeat the
following fields for each candidate:

### [C1] Short title

- Location: repository-relative path and new-side line, or the path and source revision if the line was deleted
- Rule: stable `general#…`, `L1#…` or L2 rule ID
- Proposed Severity: MUST-FIX for a demonstrable merge-blocking impact, SHOULD-FIX for a meaningful nonblocking issue, or NIT for a minor concrete defect
- Trigger & Impact: supported condition, failing behavior and consequence
- Evidence: source paths, lines, upstream references or aligned job evidence
- Counterevidence Checked: exact callers, guards or constraints checked and why the issue remains reachable
- Suggested Fix: a concrete direction that addresses the root cause

## Cross-boundary Handoff

- Incidental evidence owned by another area, with path and line, or None
