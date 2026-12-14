# CellMatchR Git workflow

- Keep exactly two local branches on each development machine: `main` for the published version and `test` for development. Use the existing `test` checkout for edits and testing. Never create feature, backup, release, or per-task branches or worktrees for routine changes.
- For each local code, test, or documentation change, run the relevant checks, commit the change on `test`, and push it to `origin/test` as part of the same task. Keep commits on the remote testing branch so the same build is available on every machine. Keep credentials, research data, generated results, and machine-specific settings out of the repository.
- Merge the tested `test` revision into `main` and publish it only when the user explicitly approves it. Verify the approved revision is the one being merged, then sync `test` and `main` with GitHub. Retain both branches for the next change.
- If a checkout has local work, preserve it before synchronizing or removing an obsolete branch. Archive old history without adding another branch. Use separate checkouts for `main` and `test` only when both versions need to be open at the same time.
