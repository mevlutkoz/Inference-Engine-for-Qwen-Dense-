"""Sampling (phase 4): per-request parameters and the batched sampler."""

from qengine.sampling.params import SamplingParams

__all__ = ["SamplingParams", "Sampler"]


def __getattr__(name):
    # Lazy (PEP 562): the sampler imports torch, Triton and FlashInfer. The API process
    # (phase 5) imports SamplingParams from this package and must not pay for those.
    if name == "Sampler":
        from qengine.sampling.sampler import Sampler
        return Sampler
    raise AttributeError(name)
