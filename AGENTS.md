# AGENTS.md

Project context for the `mlx-porting` agent skill repository.

## What this repo is

The source-of-truth for the **`mlx-porting`** agent skill (standard `SKILL.md` format) — a workflow guide for porting PyTorch / CUDA models to Apple MLX. Released as a `.skill` tarball on GitHub releases.

## Layout

```
mlx-porting/           # The skill itself (SKILL.md + references/ + scripts/ + evals/)
.github/workflows/     # CI (validate + intendant audit + commitlint) and Release (tarball on tag)
.github/scripts/       # validate.py — schema check for SKILL.md frontmatter
docs/                  # Project docs (not shipped in the skill tarball)
.intendant.toml        # Governance config (stack=auto, advisory mode)
release-please-config.json + .release-please-manifest.json  # Release-please scaffolding
```

## Single source

Agents load the skill straight from this checkout (Hermes `skills.external_dirs`, a Claude
Code symlink at `~/.claude/skills/mlx-porting`), so there is no deployed copy to sync.

- An agent that improves the skill during a session edits `mlx-porting/` in this working
  tree: review the diff and ship it through a PR like any other change.
- Whatever branch is checked out is what agents load: return to `main` after a PR.

## Commands

```bash
python3 .github/scripts/validate.py          # Validate SKILL.md frontmatter and structure
tar czf mlx-porting.skill mlx-porting        # Build the release tarball locally
uvx intendant audit . --severity=required    # Run governance audit (matches CI)
pre-commit run --all-files                   # Run hooks (trailing whitespace, gitleaks, etc.)
```

## Branching workflow

`main` is protected: direct pushes are blocked, and `validate` + `commitlint` CI checks must pass before merge. All changes go through a PR (0 approvals required, but CI is mandatory and admins are not exempt).

```bash
git checkout -b <type>/<topic>          # e.g. feat/new-pitfall, docs/clarify-step-5
# ...edit, commit with conventional commits...
git push -u origin <branch>
gh pr create --fill
gh pr merge --squash --auto             # auto-merge when CI is green
```

## Release workflow

- Tag-driven: pushing `vX.Y.Z` triggers `.github/workflows/release.yml`, which validates, builds `mlx-porting.skill`, and attaches it to the GitHub release.
- Versions are tracked in `.release-please-manifest.json`. Use release-please conventions for changelog generation.

## Conventions

- **Conventional commits required** (enforced by commitlint in CI). Common prefixes: `feat(pitfalls):`, `feat(skill):`, `fix:`, `chore:`, `ci:`, `docs:`.
- **Pitfalls are numbered and append-only** in `mlx-porting/references/common-pitfalls.md`. New pitfalls get the next integer (currently #14) and a corresponding `feat(pitfalls): add #N — <topic>` commit.
- **Don't refactor pitfall numbering** — referenced from `SKILL.md` checklists; renumbering breaks cross-references.
