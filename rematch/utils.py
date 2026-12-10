"""Small helpers shared by the ReMatch modules."""

from typing import Optional

import torch


def isinstance_str(obj: object, class_name: str) -> bool:
    """Return True if any class in ``obj``'s MRO is named ``class_name``.

    Matching by name avoids importing (and pinning) the concrete Diffusers classes.
    """
    return any(cls.__name__ == class_name for cls in type(obj).__mro__)


def fork_generator(device: torch.device, fallback: Optional[torch.Generator] = None) -> torch.Generator:
    """Create a generator on ``device`` that starts from the current global RNG state.

    Forking (instead of seeding) keeps ReMatch's random partitions reproducible under
    ``torch.manual_seed`` without consuming numbers from the global stream.
    """
    if device.type == "cpu":
        return torch.Generator(device="cpu").set_state(torch.get_rng_state())
    if device.type == "cuda":
        return torch.Generator(device=device).set_state(torch.cuda.get_rng_state(device))
    # Devices without a forkable RNG state (e.g. mps) partition on the CPU generator.
    return fallback if fallback is not None else fork_generator(torch.device("cpu"))
