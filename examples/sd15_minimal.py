"""Generate one 512x512 image with Stable Diffusion v1.5 accelerated by ReMatch.

On the U-Net, ReMatch merges tokens around self-attention in the highest-resolution
transformer blocks (``max_downsample=1``); cross-attention always sees every token.
"""

import torch
from diffusers import StableDiffusionPipeline

import rematch


def main():
    pipe = StableDiffusionPipeline.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-v1-5", torch_dtype=torch.float16
    ).to("cuda")

    rematch.apply_patch(pipe, ratio=0.4, passes=2, interval=4)

    image = pipe(
        "A photo of a golden retriever sitting on green grass, sunny day.",
        num_inference_steps=50,
        generator=torch.Generator("cuda").manual_seed(0),
    ).images[0]
    image.save("rematch_sd15.png")

    rematch.remove_patch(pipe)


if __name__ == "__main__":
    main()
