# L2 Documentation Quality Domain Checklist

Apply the supplied documentation standards to changed text and examples. Use
the active review protocol's output language and finding lifecycle.

- `L2-doc-quality#upstream-rule` [Default: SHOULD-FIX]
    - **When**: Documentation or a translated documentation entry changes.
    - **Check**: Start with the pinned `upstream/common/h2_registry.json` beside this file.
      Read each applicable dimension's `SKILL.md` and registered rule files, including scope
      and exemptions. Compare the changed instructions with the relevant implementation at
      the reviewed revision; apply the translation scope below to Chinese `.po` entries.
    - **Fail if**: Changed content violates an applicable upstream clause or the translation
      contract below, with a concrete consequence supported by the text or implementation.
      Cite the topic and clause for an upstream-rule finding, the affected passage and its
      consequence. Honor the clause's exemptions; unavailable standards are a coverage gap,
      not evidence of a violation.

## Translation scope

For Chinese `.po` files, inspect changed entries with a nonempty translation
(`msgstr`). Read the complete multiline source (`msgid`) and translation,
including plural forms when present. Verify meaning, placeholders and markup
so the translated instructions preserve the source's behavior and rendering.
Skip catalog headers, obsolete entries and empty untranslated entries. Do not
report a source-document defect as a translation error when the translation
faithfully preserves it.

## Evidence Interpretation

- The workflow supplies pinned `ascend-ci/doc-quality` files under `upstream/`;
  a local review may not have them. If the registry or an applicable rule file
  is missing, identify the unverified scope and continue checks supported by
  the available source and translation text. Do not fetch standards or invent
  their clauses, scores or exemptions.
- Upstream F, S and N/H correspond to suggested `MUST-FIX`, `SHOULD-FIX` and
  `NIT` levels. The active reviewer/reporter protocol calibrates final severity
  against the established consequence; a grade alone does not prove impact.
- If an author says a documentation change was withdrawn, compare the current
  diff and source with the original finding. A reverted change whose issue is
  gone can be resolved without reloading upstream standards. Moved text that
  retains the defect remains open at its new location. Preserve finding IDs
  when the active protocol supports updates; otherwise record the conclusion
  in the assigned note without inventing an Actions update payload.
