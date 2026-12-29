# The upstream model at production size, on MPS, from the MLX pack

Use when a render differs from upstream, before a PR that claims parity, and after a fix that changes renders. It runs upstream's own PyTorch classes and sampling loop on the weights of the MLX pack, so only the code differs and nothing is downloaded. A 22B DiT stored in q4 runs this way in float32 on a 32 GB Mac. For the CPU route, CUDA shims and import stubs, see `reference-oracle.md`.

## Procedure

1. **Clone upstream at a fixed commit** in the scratch directory and install its packages there with `mlx`. If `uv sync` fails on a CUDA-only package index, use `uv pip install --no-sources -e packages/<a> -e packages/<b>`.
2. **Record the inputs from the port's real pipeline**: patch the name of the sampling loop in the pipeline module, and save what each stage receives (starting latents, clean latents, masks, positions, text embeddings, sigmas) and the latents after each step. This covers the pipeline's own preparation code, which a hand-built input skips.
3. **Load the model block by block** (below) and assert that the parameter names match exactly in both directions.
4. **Let upstream build its own positions and markers**, and compare them with the port's before running.
5. **Run upstream's loop twice, in fp32 and in bf16.** The distance between the two is the noise floor of that prompt.
6. **Run the port before and after the change on the same inputs.** Check each module's `__file__` to prove which copy ran.
7. **Compare one forward per step on the same input**, then the final latents, then the videos decoded by one decoder.

```python
with torch.device("meta"):
    model = Configurator.from_metadata({"config": config})

def tensor(name):                       # one weight of the MLX pack, dequantized in float32
    w = W[name]
    if w.dtype == mx.uint32:
        stem = name.removesuffix(".weight")
        w = mx.dequantize(w, W[stem + ".scales"].astype(mx.float32), W[stem + ".biases"].astype(mx.float32), group_size, bits)
    return torch.from_numpy(np.array(w.astype(mx.float32)))

def fill(module, prefix):
    for n, p in list(module.named_parameters()):
        if not prefix and n.startswith("transformer_blocks."):
            continue                    # the blocks are filled by the hooks
        t = tensor(prefix + n)
        assert t.shape == p.shape, prefix + n
        owner, _, leaf = n.rpartition(".")
        setattr(module.get_submodule(owner), leaf, torch.nn.Parameter(t.to("mps", dtype), requires_grad=False))

def release(block, *_):
    torch.mps.synchronize()             # before freeing: the GPU may still read the weights
    block.to("meta")
    torch.mps.empty_cache()

fill(model, "")
for i, block in enumerate(model.transformer_blocks):
    block.register_forward_pre_hook(lambda b, *_, i=i: fill(b, f"transformer_blocks.{i}."))
    block.register_forward_hook(release)
```

## Cases that need care

- **Ancestral or SDE sampler**: record the noise tensors drawn by the port and return them, in order, from upstream's noise hook (`new_noise_fn` or equivalent). Assert the number of draws. Without this the two runs are different samples.
- **Several stages**: start every engine from the same latents at each stage. Otherwise stage 2 measures the drift of stage 1 again, and its own error stays hidden.
- **LoRA**: add `strength * B @ A` to the dequantized weight in `tensor()`, and assert that every pair of the file was used. Read upstream's loader first for how it treats alpha.
- **Sampling loop dtype**: a loop with a `model_dtype` argument defaults to bf16. Pass fp32 for the fp32 reference.

## Reading the result

- **A port as close to the fp32 reference as upstream's own bf16 run is correct.** The floor depends on the prompt: from 7% to 50% of the final latents on few-step distilled models. Always print it in the same table, or the remaining difference looks like a bug.
- **The forward on the same input decides whether the code is right**; the final distance only shows how far the sampler amplified it. A real defect gave 24% on one forward, against 0.2% to 3% once fixed.
- **Test every step, never only the first**: sigma 1.0 is exact in bf16, so a rounded timestep does not show there.
- **Look at the frames too.** A render can be far from the reference and look equally good: report "different from upstream", not "degraded".

## After a fix that changes renders

The case that revealed the bug is not enough. In this order, before a release: another prompt and image to video, each model generation the port supports (its sampler and markers differ), a public LoRA at full strength against the same seed without it, then the guided model. For the LoRA, use one prompt that names the style and one that does not. Run the guided model once with its step cache on (TeaCache or similar) and compare the number of computed and skipped steps before and after: the cache decides from the timestep embedding, so a corrected timestep can change the speed or the quality without any error. List by name what was not run, and what was calibrated or trained on the old behaviour (caches, LoRAs from the port's own trainer).
