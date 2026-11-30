# Workspace: zzr

Read the root AGENTS.md and shared status before work. This directory is the independent
workspace for `zzr`, with no permanent research assignment.

- During search, change policies/configs here; propose shared-core fixes separately.
- Read HANDOFF.md and related published research before starting a new hypothesis.
- policy.py now implements balanced speed batching and its matched unbatched control.
  Read the three-round results before reuse; it has not demonstrated superiority to SCAFFOLD.
- Record sources when inheriting another method; retain negative and failed experiments.
- Never overwrite published runs/*.json. Publish through scripts/publish_run.py.
- End each session with a runnable version, evidence, recovery instructions and next step in HANDOFF.md.
- Do not access confirmation/test labels during search or change shared training/time rules.
