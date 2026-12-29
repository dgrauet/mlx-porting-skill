# Generated Networks: `torch.export` to MLX

A torch module can be traced and replayed as MLX ops, with no per-model code. The upstream pipeline then runs unmodified on torch, and only its networks run on MLX. The scheduler, the guidance and the conditioning are the reference itself, so the largest source of port bugs disappears.

`scripts/torch_to_mlx.py` holds the generic code: `convert(module, inputs)` and `swap(module, name)`.

## What is proven and what is not

Against torch on the CPU in float32, with random weights:

| Checked | Result |
|---|---|
| V-JEPA 2.1 ViT-L at production size | same error (about 1e-5) and same speed as the hand port |
| LTX-2 DiT and video VAE, ERNIE-Image DiT, FLUX.2 VAE, CogVideoX DiT and VAE, Wan DiT, reduced size | relative error under 1e-5 |
| diffusers' LTX-2 pipelines on its tiny test models (T2V, guided T2V, I2V, keyframes, in-context, DFR), every network swapped | pixels within 1e-5 |
| LTX-2.3 distilled q4, real weights, 48 blocks, 480×704, 97 frames, on a 32 GB M2 Pro | clean video, no watchdog crash; 6% slower per step than the hand port, same denoising peak (13 GB) |
| Same render in fp32, against the hand port with exact timesteps | final latents 9% apart, the size of a control run |

Weak points on that render: the video VAE decode peaked at 25.5 GB (the hand port tiles it at 14.9 GB), and tracing the 48 blocks took 36 s per run, not cached.

Not proven: the torch text encoder at real size, LoRA, two stages, CFG and image conditioning with real weights, block streaming, training.

## Against PyTorch on MPS

Measured with random weights on an M2 Pro:

| | MPS | generated MLX |
|---|---|---|
| V-JEPA 2.1 ViT-L, fp32 | 520 ms | 504 ms |
| LTX-2.3-shaped DiT, 4 blocks, bf16 | 4.55 s | 2.97 s |

Measure MPS first, since it needs no translation. Call `torch.mps.synchronize()` before and after each timing. MPS has no float64: a RoPE computed in double precision fails there, and a config switch such as diffusers' `rope_double_precision=False` is fine for a timing, not for a parity test.

## Setup

Throwaway venv in the scratch directory, never the port's own:

```bash
git clone --depth 1 -b exporters-mlx https://github.com/huggingface/transformers hf
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python ./hf torch mlx diffusers accelerate
```

The exporter is experimental and the script imports its private functions. Look first at whether the branch was merged or moved.

## Procedure

1. **Networks, reduced size.** Build each class with a small config and random weights, `convert` it, compare with torch. No download is needed.
2. **One network at production size**, against the hand port if there is one: error, then time.
3. **Pipeline on tiny components.** diffusers' tests (`tests/pipelines/<model>/`) contain tiny component builders and hard-coded expected values: an oracle independent of your own torch run. Swap `text_encoder`, `connectors`, `transformer`, `vae.encoder`, `vae.decoder`, `vocoder`, then check in `STATS` that each one really was called.
4. **Real weights at the production configuration**: memory first, since it is the most likely blocker, then the Step 6 gate and the time. Run one denoising step before the full render.

## Loading an existing MLX pack

A large model is traced without its weights, which then come from the pack:

1. Build the torch module under `FakeTensorMode(allow_non_fake_inputs=True)`, with the default dtype set to the target one: fake parameters cannot be cast afterwards with `.to()`.
2. Export it, and give the exporter the pack's arrays where it asks for the fake tensors, by parameter name. Raise an error for any fake tensor without a weight.
3. Rename the keys: pack → upstream → diffusers. The second half is the table in diffusers' own conversion script (`scripts/convert_<model>_to_diffusers.py`). Put the conv weights back in torch's layout. Check every name and shape, and that no weight is missing or unused.
4. For a quantized weight, attach its `.scales` and `.biases`, and rewrite the linear nodes that read it as the exporter's `MLXQuantizer` does.
5. Keep the model's weights out of `fold`, or it evaluates layers that only depend on them.
6. Keep one network in memory at a time: load at the first call, and release the previous one.

## Auditing a hand port

Save the hand port's inputs (text embeddings, noise, sigmas) and its latents after each step, feed the same inputs to the upstream pipeline with generated networks in fp32, and compare. Follow "Two runs drift apart" in `parity-testing.md`. A difference can come from either side: suspect the hand port as much as the generated graph.

## Pitfalls

- **`float64 is not supported on the GPU`**: upstream computes its RoPE frequencies in float64. `fold` evaluates the input-independent part once on the CPU, instead of lowering the precision, which would change the numbers.
- **`no conversion for [aten.…]`**: add the op to `MLX_OPS`, usually one line. It is a gap in the table, not a limit of the approach.
- **Swap submodules, not `vae.decode`**: the wrapper replaces `forward`, and methods such as `decode` reach it through `vae.decoder`.
- **Python arguments are baked into the graph** (frame count, height, guidance flags), so each combination is a separate export. Tensor sizes can be dynamic with `dynamic_shapes={…: Dim.AUTO}`.
- **Custom CUDA code does not trace** (rasterizers, sparse voxel ops): it still needs a hand-written kernel.
- **Users need torch installed**, about 500 MB, which hand ports avoid. Say so when proposing this route.
- **Same dtype on both sides before comparing times.** Print the output dtype of each engine: a hand port that keeps its residual stream in float32 looks slower than a bf16 graph for a reason that has nothing to do with generation.
- **One engine per process for timings and peak memory**, and alternate the runs.
- **Tile the VAE decode.** diffusers' `vae.enable_tiling()` works with swapped submodules: spatial tiles gave 18.6 GB instead of 25.5. Adding its temporal tiles saved more memory but visibly changed the video (23 dB against the untiled decode), so compare with the untiled frames.
- **`swap` puts its own `forward` back after each export**, so a recorder set on `module.forward` disappears after the first call. Set it again inside the recorder.
