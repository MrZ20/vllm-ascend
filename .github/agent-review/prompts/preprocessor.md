Prepare a short Markdown brief from `{{MANIFEST_PATH}}`. The PR diff from
merge base to head defines the author's changes. {{E2E_SCOPE}}

Describe what changed and what evidence is available. Leave defect
investigation and quality judgments to the review stages. Return these four
sections as your final text.

## PR Intent

Summarize the observable behavioral change and any stated intent. Mark intent
inferred from the diff when no PR description is available.

## Logical Change Groups

Group coupled definitions, callers and tests. List each changed path exactly as
recorded in the manifest and identify relevant symbols. Keep a path belonging to
multiple concerns with one primary group. For each group, list the relevant
L2 checklists as paths relative to the knowledge base. Start with matched
domains and use the rule map to identify applicable cross-cutting requirements,
including required artifacts that may be absent from the diff.

## E2E & CI Evidence

Summarize each aligned job's tested configuration, status and exercised scope.
Group identical errors; retain a pointer to representative evidence. For
unaligned jobs, give only identifying metadata, status and the alignment
reason. Record missing runtime coverage. A job result alone does not establish
that a PR caused or fixed a defect.

## Dropped / Collapsed Noise

Fold formatting-only hunks, generated files, lockfiles and mechanical changes
into short entries with paths and the reason for trimming. Retain behavioral
details such as a resolved dependency version change and keep every changed
path available for assignment. Use “None” when nothing was trimmed.
