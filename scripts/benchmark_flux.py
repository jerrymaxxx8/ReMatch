"""FLUX.1-dev benchmark for ReMatch on COCO captions (paper main setting by default).

Measures per-image latency and peak GPU memory, optionally saves the images and computes FID
against a reference image folder with clean-fid. Results are written to ``metrics.json``.

Example:
    python scripts/benchmark_flux.py --caption-json coco/annotations/captions_val2017.json \
        --num-samples 5000 --save-images --fid-reference coco/val2017
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from diffusers import FluxPipeline
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from a source checkout
import rematch  # noqa: E402

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def coco_prompts(caption_json: Path):
    """One prompt per COCO image: its longest caption, ordered by image id."""
    with caption_json.open(encoding="utf-8") as f:
        annotations = json.load(f)["annotations"]
    longest = {}
    for ann in annotations:
        image_id, caption = ann["image_id"], ann["caption"]
        if len(caption) > len(longest.get(image_id, "")):
            longest[image_id] = caption
    return [longest[i] for i in sorted(longest)]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="black-forest-labs/FLUX.1-dev")
    p.add_argument("--caption-json", type=Path, default=Path("coco/annotations/captions_val2017.json"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/flux_rematch"))
    p.add_argument("--num-samples", type=int, default=5000, help="<= 0 uses every caption")
    p.add_argument("--batch-size", type=int, default=1, help="ReMatch on FLUX requires 1")
    p.add_argument("--height", type=int, default=1024)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--guidance-scale", type=float, default=3.5)
    p.add_argument("--ratio", type=float, default=0.4, help="reduction ratio r")
    p.add_argument("--passes", type=int, default=2, help="relaxed matching passes M")
    p.add_argument("--interval", type=int, default=4, help="structural inertia interval k")
    p.add_argument("--no-inertia", action="store_true", help="recompute the topology in every block")
    p.add_argument("--disable-rematch", action="store_true", help="run the unmodified model")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", choices=sorted(DTYPES), default="bf16")
    p.add_argument("--device", default="cuda")
    p.add_argument("--allow-download", action="store_true", help="let Diffusers download the model")
    p.add_argument("--save-images", action="store_true")
    p.add_argument("--fid-reference", type=Path, default=None, help="reference folder for clean-fid")
    p.add_argument("--show-progress", action="store_true", help="show the per-step progress bar")
    return p.parse_args()


def main():
    args = parse_args()
    if args.fid_reference is not None and not args.save_images:
        raise SystemExit("--fid-reference needs --save-images (FID is computed on the saved images).")

    prompts = coco_prompts(args.caption_json)
    if args.num_samples > 0:
        prompts = prompts[: args.num_samples]
    image_dir = args.output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    pipe = FluxPipeline.from_pretrained(
        args.model, torch_dtype=DTYPES[args.dtype], local_files_only=not args.allow_download
    ).to(args.device)
    pipe.set_progress_bar_config(disable=not args.show_progress)

    use_rematch = not args.disable_rematch and args.ratio > 0
    if use_rematch:
        rematch.apply_patch(pipe, ratio=args.ratio, passes=args.passes, interval=args.interval,
                            use_inertia=not args.no_inertia)

    on_cuda = args.device.startswith("cuda")
    if on_cuda:
        torch.cuda.reset_peak_memory_stats()

    elapsed = 0.0
    with torch.inference_mode():
        for start in tqdm(range(0, len(prompts), args.batch_size)):
            batch = prompts[start: start + args.batch_size]
            generators = [torch.Generator(device=args.device).manual_seed(args.seed + start + i)
                          for i in range(len(batch))]
            if on_cuda:
                torch.cuda.synchronize()
            tic = time.time()
            images = pipe(batch, height=args.height, width=args.width, num_inference_steps=args.steps,
                          guidance_scale=args.guidance_scale, generator=generators).images
            if on_cuda:
                torch.cuda.synchronize()
            elapsed += time.time() - tic
            if args.save_images:
                for j, image in enumerate(images):
                    image.save(image_dir / f"{start + j:05d}.png")

    fid_score = None
    if args.fid_reference is not None:
        from cleanfid import fid
        fid_score = fid.compute_fid(fdir1=str(image_dir), fdir2=str(args.fid_reference))

    metrics = {
        "model": args.model,
        "rematch": use_rematch,
        "ratio": args.ratio if use_rematch else 0.0,
        "passes": args.passes,
        "interval": args.interval,
        "inertia": not args.no_inertia,
        "resolution": [args.height, args.width],
        "steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "num_samples": len(prompts),
        "batch_size": args.batch_size,
        "latency_per_image_sec": elapsed / len(prompts),
        "total_time_sec": elapsed,
        "peak_memory_mb": torch.cuda.max_memory_allocated() / 2 ** 20 if on_cuda else None,
        "fid": fid_score,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))

    if use_rematch:
        rematch.remove_patch(pipe)


if __name__ == "__main__":
    main()
