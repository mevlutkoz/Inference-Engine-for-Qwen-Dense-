"""Quantized weights and activations: FP8 block-wise (phase 6) and NVFP4.

fp8.py / nvfp4.py hold the reference math (plain PyTorch, exact) that every fast kernel is
tested against. shapes.py lists the GEMM shapes of a model, read from its config.json.
"""
