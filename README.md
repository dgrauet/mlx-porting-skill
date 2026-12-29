# mlx-porting-skill

[![CI](https://github.com/dgrauet/mlx-porting-skill/actions/workflows/ci.yml/badge.svg)](https://github.com/dgrauet/mlx-porting-skill/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/github/license/dgrauet/mlx-porting-skill)](./LICENSE)
[![Release](https://img.shields.io/github/v/release/dgrauet/mlx-porting-skill)](https://github.com/dgrauet/mlx-porting-skill/releases)
[![Last commit](https://img.shields.io/github/last-commit/dgrauet/mlx-porting-skill)](https://github.com/dgrauet/mlx-porting-skill/commits/main)
[![Triggering accuracy](https://img.shields.io/badge/triggering-100%25-brightgreen)](#measured-performance)

An agent skill in the standard `SKILL.md` format (loaded by [Hermes Agent](https://hermesagent.com/docs/user-guide/features/skills), [Claude Code](https://docs.claude.com/en/docs/claude-code/skills) and other `SKILL.md` loaders) that captures the end-to-end workflow for **porting PyTorch / CUDA models to Apple MLX** for inference on Apple Silicon. It distills the pitfalls, conventions, and reusable helpers accumulated across ~10 production MLX ports (LTX-2, Hunyuan3D-2.1, CogVideoX-Fun, Matrix-Game, Mistral-Small, Qwen Image, and others).

When installed, the agent invokes the skill automatically whenever you start working on an MLX port — scaffolding a new `-mlx` fork, translating attention / RoPE / VAE layers, setting up PyTorch↔MLX parity tests, or diagnosing wrong numerics.

## Why this skill

MLX ports fail in subtle, silent ways. The same line of code that works in PyTorch can load without error in MLX and produce garbage output because of:

- `diffusers` `attention_head_dim` misnomer (it's actually `num_attention_heads`)
- Fused QKV with `cat → view → chunk` interleaving that breaks under a standard per-tensor reshape
- Constructor defaults diverging from the trained model's config (boolean flags like `include_pi`, `qk_norm`, `flip_sin_to_cos`)
- Lazy MLX tensors serialized as zeros before materialization
- PyTorch Conv `(O, I, *K)` vs MLX `(O, *K, I)` weight layout

Each of these has burned a real port. The skill turns this hard-won knowledge into a checklist-driven workflow an agent can follow on your behalf.

The layers are the smaller part of the problem. On one port, 77 divergences from the reference were fixed after the first version, most of them outside the network: a scheduler that carried the reference's name and ran another algorithm, library behaviour rewritten from memory, "improved" post-processing, and a status document that said "match" on the strength of one small forward pass. The skill therefore treats a port as everything the reference executes, requires each difference to be marked and justified, and only calls a port validated once the reference pipeline and the MLX one agree on the same inputs and noise.

## What's inside

```
mlx-porting/
├── SKILL.md                        # Choice of route, 7-step workflow, reading-time traps, pipeline parity gate
├── references/
│   ├── mlx-docs.md                 # Curated official MLX URLs (core, nn, fast, quant, WWDC25…)
│   ├── common-pitfalls.md          # Numbered pitfalls with concrete past-failure examples
│   ├── attention-patterns.md       # Standard MHA / GQA / RoPE / interleaved QKV / SDPA fast path
│   ├── weight-conversion.md        # mlx-forge recipe pattern, materialization rule, transpose
│   ├── parity-testing.md           # PT↔MLX test templates, threshold table, bisection, pipeline gate
│   ├── reference-oracle.md         # Running the unmodified reference on a Mac (shims, blockwise attention)
│   ├── upstream-reference-run.md   # Upstream's model at production size on MPS, from the MLX pack
│   ├── generated-networks.md       # MLX networks generated with torch.export, under the upstream pipeline
│   └── repo-layout.md              # `-mlx` fork standard layout, pyproject, HF auto-download
├── scripts/
│   ├── torch_to_mlx.py             # Generate an MLX function from a torch module, swap it in a pipeline
│   └── parity_helpers.py           # Reusable PT↔MLX helpers (assert_parity, load_pt_state_into_mx…)
└── evals/
    └── evals.json                  # Seven representative test cases used to validate the skill
```

## Installation

Keep one checkout and point your agent at it, so there is a single copy to update:

```bash
git clone https://github.com/dgrauet/mlx-porting-skill.git
```

### Hermes Agent

Add the checkout to the skill search path; Hermes loads `mlx-porting/` in place:

```bash
hermes config set skills.external_dirs '["/absolute/path/to/mlx-porting-skill"]'
```

### Claude Code

Link the skill folder instead of copying it:

```bash
ln -s "$PWD/mlx-porting-skill/mlx-porting" ~/.claude/skills/mlx-porting
```

The skill is picked up on the next session.

### `.skill` package

Each GitHub release attaches `mlx-porting.skill`, a tarball of `mlx-porting/`. Unpack it
into your agent's skills directory (for Claude Code, `~/.claude/skills/`, or
`/skill install <path>`).

## Usage

Once installed, simply describe your porting task normally. The skill auto-triggers on phrasings like:

- *"Port OmniGen2 to MLX"*
- *"Scaffold a new -mlx fork for a diffusion model"*
- *"My MLX UNet port is producing cyan textures, what's wrong?"*
- *"Set up PT vs MLX parity tests for my VAE"*
- *"How do I use `mx.fast.scaled_dot_product_attention` with GQA?"*
- *"Write an mlx-forge recipe for my Llama fine-tune"*

The agent reads `SKILL.md`, consults the relevant reference file(s), helps choose between PyTorch on MPS, generated networks and a hand port, then applies the 7-step workflow. For conversion-recipe authoring specifically, it delegates to a companion [`mlx-recipe`](https://github.com/dgrauet/mlx-forge/tree/main/.claude/skills/mlx-recipe) skill (shipped in the mlx-forge repo) if installed.

## Companion tools

The skill references two complementary open-source libraries. They are optional but recommended:

- **[mlx-forge](https://github.com/dgrauet/mlx-forge)** — CLI tool for PyTorch → MLX weight conversion with per-model recipes. The skill explicitly delegates recipe authoring to an `mlx-recipe` skill; `mlx-forge` is its runtime.
- **[mlx-arsenal](https://github.com/dgrauet/mlx-arsenal)** — Reusable MLX ops (flow-matching primitives, spatial ops, norms, attention masks, tiling, encoding) extracted from production ports. Check here before hand-rolling an op.

## Measured performance

Validated on 3 evaluation iterations against a baseline of Claude Opus 4.7 with the same prompt but no skill context:

| Metric | Value |
|---|---|
| Triggering accuracy (20 queries, precision + recall) | **100%** |
| Pass-rate lift vs baseline, workflow-intensive tasks | +10 to +25 percentage points |
| Strongest lift on | parity-harness layout, scaffolding, inter-skill delegation, bundled helpers |
| Saturated (baseline already handles well) | diagnostic Q/A about known MLX APIs |

The skill's durable value sits in **workflow discipline** (conventions, parity testing, delegation boundaries) — not in raw MLX knowledge, which modern frontier models already possess.

## Contributing

This skill grows organically as new MLX ports surface new pitfalls. If you hit a bug class not in `common-pitfalls.md` or use a pattern worth sharing, please open an issue or PR.

Particularly valuable contributions:

- **New entries in `common-pitfalls.md`** with a concrete past-failure example.
- **New reference files** if a whole class of port (audio, 3D mesh, speech, sparse) has distinct conventions worth documenting.
- **Additions to `scripts/parity_helpers.py`** for commonly duplicated helper code.
- **Additional trigger-eval queries** in `evals/evals.json` to improve the test surface.

## License

MIT — see [`LICENSE`](./LICENSE).
