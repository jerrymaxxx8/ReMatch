"""Generate one 1024x1024 image with FLUX.1-dev accelerated by ReMatch (paper main setting)."""

import torch
from diffusers import FluxPipeline

import rematch


def main():
    pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=torch.bfloat16).to("cuda")

    # r = 0.4, M = 2 relaxed matching passes, k = 4 blocks per cached topology.
    rematch.apply_patch(pipe, ratio=0.4, passes=2, interval=4)

    image = pipe(
        "A high-quality photo of a corgi wearing sunglasses on a beach.",
        height=1024,
        width=1024,
        num_inference_steps=20,
        guidance_scale=3.5,
        generator=torch.Generator("cuda").manual_seed(0),
    ).images[0]
    image.save("rematch_flux.png")

    rematch.remove_patch(pipe)


if __name__ == "__main__":
    main()
