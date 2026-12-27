# Ideogram 4.6 optimizations on one NVIDIA B200

Simple optimizations for [Ideogram 4.6 dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) with PyTorch and Diffusers. At 1024×1024, the time to generate one image dropped from **1.90 to 1.03 seconds** after warmup. The recipe provides upto **2.5x latency speedup**, depending on the workload.

Find the entire trace here: [sayakpaul/ideogram46-b200-traces](https://huggingface.co/datasets/sayakpaul/ideogram46-b200-traces).

## Results

**Seconds per batch. Lower is better.** From left to right, we compiled the model’s repeated layers, tuned the image decoder and compiler settings, then added FlashAttention-4. Speedup compares the final setup with the original.

| Workload | Images | Original | Compiled | + Decoder tuning | + FlashAttention-4 | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| 512×512 | 1 | 0.534 | 0.314 | **0.286** | 0.296 | 1.81× |
| 512×512 | 4 | 1.663 | **0.943** | 0.952 | 0.959 | 1.74× |
| 1024×1024 | 1 | 1.900 | 1.229 | 1.232 | **1.028** | 1.85× |
| 1024×1024, same prompt | 2 | 3.708 | 2.366 | 2.252 | **1.933** | 1.92× |
| 1024×1024, different prompt lengths | 2 | 4.891 | 3.455 | 3.396 | **1.948** | 2.51× |
| 1536×1024 | 1 | 3.056 | 2.061 | 1.981 | **1.542** | 1.98× |
| 2048×2048 | 1 | 11.011 | 8.559 | 8.293 | **4.747** | 2.32× |
| 768×512, guidance 1.5 | 1 | 1.402 | 0.802 | 0.866 | **0.769** | 1.82× |
| 1024×1024, image edit | 1 | 2.656 | 1.814 | 2.048 | **1.512** | 1.76× |
| 768×768, one edit and one new image | 2 | 3.717 | 2.504 | 2.472 | **1.545** | 2.41× |

The full setup was fastest in 8 of 10 tests. At 512×512, the simpler setups were slightly faster.

We used PyTorch 2.12 nightly, 12 steps and seed 1. Each time is the median of 10 runs after 5 warmups. We excluded model loading and file saving. All runs were executed on a single B200.

## Same prompt, four outputs

These [four images](https://huggingface.co/datasets/sayakpaul/ideogram46-optims) used the same prompt, seed 1 and 1024×1024 resolution. Click any image to see it at full size.

> A vintage travel poster of a red sailboat under the stars, bold cream lettering reads "NORTH SEA", navy blue and amber screen print on textured paper.

<table>
  <tr>
    <th width="50%">Original · 1.900&nbsp;s</th>
    <th width="50%">Compiled · 1.229&nbsp;s</th>
  </tr>
  <tr>
    <td>
      <a href="https://huggingface.co/datasets/sayakpaul/ideogram46-optims/resolve/1d3a69800d6898ed572df91481c0d4636ae2d599/images/original.png">
        <img src="https://huggingface.co/datasets/sayakpaul/ideogram46-optims/resolve/1d3a69800d6898ed572df91481c0d4636ae2d599/images/original.png" width="100%" alt="Original poster">
      </a>
    </td>
    <td>
      <a href="https://huggingface.co/datasets/sayakpaul/ideogram46-optims/resolve/1d3a69800d6898ed572df91481c0d4636ae2d599/images/compiled.png">
        <img src="https://huggingface.co/datasets/sayakpaul/ideogram46-optims/resolve/1d3a69800d6898ed572df91481c0d4636ae2d599/images/compiled.png" width="100%" alt="Compiled model">
      </a>
    </td>
  </tr>
  <tr>
    <th width="50%">+ Decoder tuning · 1.232&nbsp;s</th>
    <th width="50%">+ Flash<wbr>Attention-4 · 1.028&nbsp;s</th>
  </tr>
  <tr>
    <td>
      <a href="https://huggingface.co/datasets/sayakpaul/ideogram46-optims/resolve/1d3a69800d6898ed572df91481c0d4636ae2d599/images/decoder.png">
        <img src="https://huggingface.co/datasets/sayakpaul/ideogram46-optims/resolve/1d3a69800d6898ed572df91481c0d4636ae2d599/images/decoder.png" width="100%" alt="With decoder tuning">
      </a>
    </td>
    <td>
      <a href="https://huggingface.co/datasets/sayakpaul/ideogram46-optims/resolve/1d3a69800d6898ed572df91481c0d4636ae2d599/images/flash-attention.png">
        <img src="https://huggingface.co/datasets/sayakpaul/ideogram46-optims/resolve/1d3a69800d6898ed572df91481c0d4636ae2d599/images/flash-attention.png" width="100%" alt="With FlashAttention-4">
      </a>
    </td>
  </tr>
</table>

All four spell “NORTH SEA” correctly. The stars, sails and waves differ slightly.

## Run on Hugging Face Jobs

We recommend **one H200** for the full recipe. The pinned FlashAttention-4 kernel supports Ideogram's 256-wide attention heads on Hopper. The benchmark numbers above come from a B200.

With [uv](https://docs.astral.sh/uv/) installed, accept the [Ideogram 4.6 model terms](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) and sign in with access to the model, Jobs and writable Hub buckets. Run these commands from the repo folder.

```bash
uvx hf auth login
uv run hf_job.py --dry-run --size 1024 1024
uv run hf_job.py --size 1024 1024
```

The dry run previews the command locally. The last command starts a paid [HF Job](https://huggingface.co/docs/hub/jobs-overview) on an H200 with a 15-minute timeout. It streams logs and downloads the poster to `outputs/0.png`. The launcher passes `HF_TOKEN` as a secret and stages the code, references and outputs in a unique folder in your `jobs-artifacts` bucket. It prints the remote output path so you can retrieve the images if you disconnect.

The launcher accepts the same options as `run.py`, including local reference images and benchmarking.

```bash
uv run hf_job.py --reference outputs/0.png --prompt "Make the sails green" --output-dir outputs/edit
uv run hf_job.py --size 1024 1024 --benchmark --output-dir outputs/benchmark
```

For a lower hourly rate, pass `--flavor rtx-pro-6000`. This configuration uses PyTorch SDPA with compiled transformer blocks and decoder GroupNorm.

## Run locally

On Linux with a B200 and `uv` installed, run these commands from the repo folder.

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu130
uv pip install -r requirements.txt
python run.py --size 1024 1024
```

The first run downloads the model and saves the poster to `outputs/0.png`. Use `python run.py --help` for more options or edit the recipe in [optimize.py](optimize.py).

```bash
# Generate two images
python run.py --prompt "A fox in snow" "A lighthouse at sunset" --size 1024 1024 --output-dir outputs/batch

# Edit the poster
python run.py --reference outputs/0.png --prompt "Make the sails green" --output-dir outputs/edit

# Compare the original and final setups
python run.py --size 1024 1024 --benchmark --eager --output-dir outputs/original
python run.py --size 1024 1024 --benchmark --output-dir outputs/optimized
```

## Other optimizations

We tried custom kernels for  QK-RMSNorm + RoPE and fused gate and up projections in SwiGLU.
But they didn't lead to significant speedups compared to the effort involved.

We eliminated a bunch of syncs from the pipeline implementation (`Ideogram46Pipeline`) and
the `forward()` of the denoiser (`Ideogram46Transformer2DModel`). But they didn't have
meaningful contribution to the speedups, either.

Then, the `hidden_states` provided to `Ideogram46Transformer2DModel` [comes padded](https://github.com/huggingface/diffusers/blob/0fe91f0368fa636e43701120873fd4270a2e0915/src/diffusers/pipelines/ideogram4_6/pipeline_ideogram4_6.py#L852) from the pipeline.

Inside the denoiser `forward`, we [have](https://github.com/huggingface/diffusers/blob/0fe91f0368fa636e43701120873fd4270a2e0915/src/diffusers/models/transformers/transformer_ideogram4_6.py#L462-L463):

```py

hidden_states = hidden_states * output_image_mask
hidden_states = self.input_proj(hidden_states) * output_image_mas
```

We tried:

```py
image = self.input_proj(hidden_states[:, cond_length:])
hidden_states = torch.cat((text, image), dim=1)
```

This avoids projecting text and reference tokens and eliminates the two mask multiplications.

We also tried projecting first and slicing afterward:

```py
image = self.input_proj(hidden_states)[:, cond_length:]
hidden_states = torch.cat((text, image), dim=1)
```

Neither delivered meaningful end-to-end gains.

We deliberately didn't try any quantization experiments to keep the scope
manageable. But users are encouraged to try them out.

## Skill

This project started by conversating with Codex (Astra 6.3) with the simple instruction
to optimize the Ideogram 4.6 pipeline on a single B200 across different workloads. We
provided it with instructions derived from our past optimization-related project
experiences (references: [1](https://pytorch.org/blog/accelerating-generative-ai-3/), [2](https://pytorch.org/blog/presenting-flux-fast-making-flux-go-brrr-on-h100s/), [3](https://pytorch.org/blog/faster-diffusion-on-blackwell-mxfp8-and-nvfp4-with-diffusers-and-torchao/)).

We kept certain guiding principles in mind while doing this:

* Preference on keeping things simple
* Avoiding intrusive code changes to Diffusers
* Custom kernels only when there's significant improvement across workloads

Once we were satisfied with the results, we turned this into a reasonably
generalizable skill that others can also use on Diffusers. Find the skill
here: [sayakpaul/optimize-diffusers-skill](https://github.com/sayakpaul/optimize-diffusers-skill/).
