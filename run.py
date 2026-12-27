"""Run one Ideogram 4.6 workload on a single GPU."""

import argparse
import statistics
import time
from pathlib import Path

MODEL = "ideogram-ai/Ideogram-4.6-dev"
REVISION = "3293483fef40536b15b2edbb9696ecb870432493"
PROMPT = (
    'A vintage travel poster of a red sailboat under the stars, bold cream lettering reads "NORTH SEA", '
    "navy blue and amber screen print on textured paper."
)


def file_arguments():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--reference", nargs="+", help="One image path per prompt. Use - for text only.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    return parser


def parse_args(files, description=__doc__):
    parser = argparse.ArgumentParser(description=description, parents=[files])
    parser.add_argument("--prompt", nargs="+", default=[PROMPT], help="One quoted string per prompt.")
    parser.add_argument("--size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--images-per-prompt", type=int, default=1)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eager", action="store_true", help="Use the original Diffusers pipeline.")
    parser.add_argument("--benchmark", action="store_true", help="Run five warmups and time ten full generations.")
    args = parser.parse_args()
    if args.reference and len(args.reference) != len(args.prompt):
        parser.error("Provide one --reference entry per prompt, using - for a prompt without an image.")
    return args


def generate(args):
    import torch
    from diffusers import Ideogram46Pipeline
    from PIL import Image

    references = None
    if args.reference:
        references = []
        for path in args.reference:
            if path == "-":
                references.append([])
            else:
                with Image.open(path) as image:
                    references.append([image.convert("RGB")])
    width, height = args.size or (None, None)

    pipe = Ideogram46Pipeline.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    if not args.eager:
        from optimize import optimize_pipeline

        optimize_pipeline(pipe)

    warmups, runs = (5, 10) if args.benchmark else (0, 1)
    times = []
    for i in range(warmups + runs):
        generator = torch.Generator(device="cuda").manual_seed(args.seed)
        torch.cuda.synchronize()
        if i == warmups:
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        images = pipe(
            prompt=args.prompt,
            reference_images=references,
            width=width,
            height=height,
            num_images_per_prompt=args.images_per_prompt,
            num_inference_steps=12,
            guidance_scale=args.guidance_scale,
            negative_prompt=args.negative_prompt,
            generator=generator,
        ).images
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if i == 0:
            print(f"First call {elapsed:.3f} s")
        if i >= warmups:
            times.append(elapsed)

    if args.benchmark:
        print(f"Median {statistics.median(times):.3f} s/batch, std {statistics.stdev(times):.3f} s")
        print(f"Peak allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for i, image in enumerate(images):
        path = args.output_dir / f"{i}.png"
        image.save(path)
        print(f"Saved {path}")


def main():
    args = parse_args(file_arguments())
    import torch

    torch.compiler.reset()
    with (
        torch.inference_mode(),
        torch._inductor.utils.fresh_inductor_cache(),
        torch._dynamo.config.patch(error_on_recompile=True),
        torch.fx.experimental._config.patch(use_duck_shape=False),
    ):
        generate(args)


if __name__ == "__main__":
    main()
