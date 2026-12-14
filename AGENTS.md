# SilentVoice development instructions

- Read PROJECT_STRUCTURE.md and docs/data-contract.md first. Do not modify, relocate, or delete any existing README file.
- Work sequentially: Face first, Body second, Sound third; leave Spinal and Hardware to the owner and Vishal until integration is authorized. Fusion and final application follow validated modules.
- Preserve local source, checkpoints and data; no destructive cleanup, force push, or history rewriting. Sync safely and inspect diffs before committing. Do not overwrite team contributions.
- Face and Body previews must be tested by the owner on local webcam; report actual results and distinguish demo from research validation. Save each module in a separate commit. Explain work simply.
- Never upload raw datasets (including the 30 GB body dataset), identifiable recordings, secrets, or unapproved weights. Review staged contents; the repository is public. Keep restricted data outside agent-accessible folders unless permitted.
- Do not fabricate results. Missing data is not no pain. Simulated signals are not measured physiology. No claims of clinical diagnosis or exact pain localization. Document model versions, reproducible commands, actual metrics and blockers.
- Update PROJECT_STATUS.md and HANDOFF.md at milestones for Codex/Claude Code continuity. Do not advance to the next module until owner reviews the current module.
