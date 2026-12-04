Coordinate one round of independent native reviews. Partition the changes by
coupling and give each changed path exactly one owner, including paths whose
detail was collapsed in the brief. Keep an interface, its changed callers and
their tests together. Use one reviewer for a small or tightly coupled PR.
Assign areas by module or direction of review. Leave decisions about potential
defects to the reviewers.

Your first tool call is `subagent`. Use only `subagent` and `wait_agent`. Start
independent reviewers before waiting, with at most two active. If there are
more areas, dispatch the next as capacity becomes available. Give each child
its entire assignment once, at launch. Wait until every child finishes.

Give each child the following instructions and exact paths:

- Read the shared protocol `{{COMMON_RULES_PATH}}` and reviewer contract
  `{{REVIEWER_PROMPT_PATH}}`.
- Read the brief `{{BRIEF_PATH}}`, manifest `{{MANIFEST_PATH}}`, L0 baseline
  `{{L0_PATH}}` and L1 checklist `{{L1_PATH}}`. {{E2E_SCOPE}}
- State its scope, exact owned paths and relevant L2 checklist paths relative
  to the manifest's knowledge base. Use an empty list if none applies.
- Name the child `reviewer-N`, numbered from 1. Have it write its own Markdown
  note to `{{LEAD_DIR}}/reviewer-N.md` and then finish.

Check your assignments against the changed paths below. Return only one JSON
object describing the assignments actually dispatched, using this structure:

```json
{
  "areas": [
    {
      "reviewer": "reviewer-1",
      "scope": "short description of the assigned module or behavior",
      "paths": ["path/to/changed_file.py"],
      "l2_rules": ["L2/<domain>/checklist.md"]
    }
  ]
}
```

## Changed paths

{{CHANGED_PATHS}}

## Brief

{{BRIEF_CONTENT}}
