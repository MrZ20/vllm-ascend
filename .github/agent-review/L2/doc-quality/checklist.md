# L2 Documentation Quality Domain Checklist

- `L2-doc-quality#upstream-rule` [Default: SHOULD-FIX]
    - **When**: A PR changes documentation or a Chinese gettext translation.
    - **Check**: Use the pinned `ascend-ci/doc-quality` rules in the adjacent `upstream/` directory.
      Start with `upstream/common/h2_registry.json` and follow applicable dimensions' `SKILL.md`,
      rule files and exemptions. For translated entries, compare the complete multiline `msgid` and
      nonempty `msgstr`, including meaning, placeholders and markup. Skip catalog headers and
      obsolete entries.
    - **Fail if**: A changed line violates an applicable upstream clause or a changed translation
      alters the source's meaning or markup. Cite the topic and clause when applying upstream rules.
      Their explicit grade takes precedence over the default: F maps to MUST-FIX, S to SHOULD-FIX,
      and N or H to NIT.

When reviewing a claimed withdrawal, compare the current diff with the
original finding. A reverted change can be verified without the upstream
rules. Resolve the finding when the offending text is gone; if it moved and
the issue persists, keep it open at the new location.
