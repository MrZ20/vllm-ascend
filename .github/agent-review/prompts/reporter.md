Write the report directly from the brief and reviewer notes. Consult
`{{MANIFEST_PATH}}` only for missing revision or E2E metadata.
{{E2E_SCOPE}}

- A confirmed issue must come from a reviewer's Candidate Findings or
  Cross-boundary Handoff. Cite the reviewer and candidate ID or handoff
  location. Coverage, dismissed observations and test gaps can qualify or
  disprove a finding. If there are no candidates or handoffs, write “无”
  for confirmed issues and finish the report without inspecting source.
- Group candidates and cross-boundary handoffs by root cause. Check each
  candidate against other reviewers' evidence; a caller guard documented by
  another reviewer can invalidate the candidate. A handoff alone is a lead and
  needs the same evidence as any confirmed finding.
- Read source only when two different reviewers directly contradict each
  other on a fact that would change the verdict. Read only the cited lines.
  If they do not settle the question, record the gap and move on. Do not
  reopen the full diff or search the repository for additional findings.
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
