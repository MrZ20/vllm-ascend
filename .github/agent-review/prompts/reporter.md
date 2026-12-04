Adjudicate the supplied brief and reviewer notes. The manifest is at
`{{MANIFEST_PATH}}` and the L0 exclusions are at `{{L0_PATH}}`.
{{E2E_SCOPE}}

- Group candidates and cross-boundary handoffs by root cause. Check each
  candidate against other reviewers' evidence; a caller guard documented by
  another reviewer can invalidate the candidate. A handoff alone is a lead and
  needs the same evidence as any confirmed finding.
- Use a targeted source read only to resolve a direct contradiction between
  notes that their cited evidence cannot settle. Otherwise record unresolved
  static checks or missing runtime evidence explicitly.
- Assign the final severity by verified impact. Reviewers' proposals and rule
  defaults are advisory. Each MUST-FIX needs a supported trigger, source
  evidence and a clear merge-blocking consequence. Drop disproven candidates
  and speculative concerns. Record evidence-backed risks that still require
  runtime verification as ungraded gaps.
- Account for assignments with missing notes, unassigned paths and incomplete
  checks. Missing coverage prevents a clean verdict about that area.

Return a concise Chinese Markdown report with four sections:

1. **审查概览** — Verified revisions (base, merge base, head, and upstream
   when supplied), conclusion, coverage and missing notes.
2. **已验证 E2E / CI 证据** — Aligned jobs, configurations and results; identify
   unaligned jobs and absent evidence separately.
3. **确认问题列表** — Group by MUST-FIX / SHOULD-FIX / NIT. Give the location,
   rule ID, trigger and impact, evidence and suggested fix for each confirmed
   issue. If none survived, say “无” within the scope actually reviewed.
4. **未决问题与运行期验证缺口** — Distinguish remaining static checks from
   runtime scenarios that need testing. Leave them ungraded.

## Brief

{{BRIEF_CONTENT}}

## Reviewer notes and assignment coverage

{{REVIEW_NOTES}}
