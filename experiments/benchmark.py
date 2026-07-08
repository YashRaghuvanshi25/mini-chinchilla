"""
Mini-Chinchilla Benchmark

Phase 1

This benchmark is responsible for measuring:

• GPU capabilities
• Dataset statistics
• Parameter counts
• FLOPs
• Memory usage
• Forward speed
• Backward speed
• Training throughput

The results determine the entire experimental design
for the scaling-law study.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tabulate import tabulate

from transformer.transformer_lm import TransformerLM

# ============================================================
# Configuration
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

VOCAB_SIZE = 10_000
CONTEXT_LENGTH = 128
BATCH_SIZE = 16

TRAIN_PATH = Path("datasets/artifacts/tiny_train_tokens.npy")
VALID_PATH = Path("datasets/artifacts/tiny_valid_tokens.npy")

BENCHMARK_STEPS = 100

# ------------------------------------------------------------
# Candidate models
# ------------------------------------------------------------

MODELS = [

    {
        "name": "Tiny",
        "d_model": 256,
        "layers": 6,
        "heads": 4,
        "d_ff": 1024,
    },

    {
        "name": "Small",
        "d_model": 384,
        "layers": 8,
        "heads": 6,
        "d_ff": 1536,
    },

    {
        "name": "Medium",
        "d_model": 512,
        "layers": 8,
        "heads": 8,
        "d_ff": 2048,
    },

    {
        "name": "Large",
        "d_model": 768,
        "layers": 12,
        "heads": 12,
        "d_ff": 3072,
    },

]

# ============================================================
# Helper Functions
# ============================================================

def count_parameters(model):

    return sum(p.numel() for p in model.parameters())


def count_trainable_parameters(model):

    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


def bytes_to_gb(x):

    return x / 1024**3


def print_title(title):

    print()
    print("=" * 80)
    print(title)
    print("=" * 80)


# ============================================================
# Parameter Breakdown
# ============================================================

def parameter_breakdown(model):

    embedding = 0
    transformer = 0

    for name, param in model.named_parameters():

        if "embedding" in name.lower():

            embedding += param.numel()

        else:

            transformer += param.numel()

    total = embedding + transformer

    return {

        "embedding": embedding,

        "transformer": transformer,

        "total": total,

    }


# ============================================================
# FLOP Estimate
# ============================================================

def estimate_flops(
    params,
    train_tokens,
):

    """
    Chinchilla approximation

    FLOPs ≈ 6 * N * D
    """

    return 6 * params * train_tokens


# ============================================================
# Batch Sampling
# ============================================================

def get_batch(
    tokens,
    batch_size,
    context_length,
):

    max_start = len(tokens) - context_length - 1

    starts = np.random.randint(
        0,
        max_start,
        size=batch_size,
    )

    x = np.stack(
        [
            tokens[s : s + context_length]
            for s in starts
        ]
    )

    y = np.stack(
        [
            tokens[
                s + 1 :
                s + context_length + 1
            ]
            for s in starts
        ]
    )

    return (
        torch.from_numpy(x).long().to(DEVICE),
        torch.from_numpy(y).long().to(DEVICE),
    )


# ============================================================
# Dataset
# ============================================================

print_title("Loading Dataset")

assert TRAIN_PATH.exists(), f"{TRAIN_PATH} not found"
assert VALID_PATH.exists(), f"{VALID_PATH} not found"

train_tokens = np.load(TRAIN_PATH, mmap_mode="r")
valid_tokens = np.load(VALID_PATH, mmap_mode="r")

print(f"Training Tokens : {len(train_tokens):,}")
print(f"Validation Tokens : {len(valid_tokens):,}")
print(f"Total Tokens : {len(train_tokens)+len(valid_tokens):,}")

# ============================================================
# Benchmark Function
# ============================================================

def benchmark_model(model_cfg):

    print_title(f"Benchmarking {model_cfg['name']}")

    if DEVICE == "cuda":
       torch.cuda.empty_cache()

    model = TransformerLM(
        vocab_size=VOCAB_SIZE,
        context_length=CONTEXT_LENGTH,
        d_model=model_cfg["d_model"],
        num_layers=model_cfg["layers"],
        num_heads=model_cfg["heads"],
        d_ff=model_cfg["d_ff"],
        rope_theta=10000.0,
    ).to(DEVICE)

    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    breakdown = parameter_breakdown(model)

    total_params = breakdown["total"]

    print(f"Total Parameters      : {total_params:,}")
    print(f"Embedding Parameters  : {breakdown['embedding']:,}")
    print(f"Transformer Parameters: {breakdown['transformer']:,}")

    x, y = get_batch(
        train_tokens,
        BATCH_SIZE,
        CONTEXT_LENGTH,
    )

    # Warmup
    for _ in range(10):

        logits = model(x)

        loss = F.cross_entropy(
            logits.view(-1, VOCAB_SIZE),
            y.view(-1),
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    for _ in range(BENCHMARK_STEPS):

        logits = model(x)

        loss = F.cross_entropy(
            logits.view(-1, VOCAB_SIZE),
            y.view(-1),
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    steps_per_second = BENCHMARK_STEPS / elapsed

    tokens_processed = (
        BENCHMARK_STEPS
        * BATCH_SIZE
        * CONTEXT_LENGTH
    )

    tokens_per_second = tokens_processed / elapsed

    peak_memory = 0

    if DEVICE == "cuda":

        peak_memory = bytes_to_gb(
            torch.cuda.max_memory_allocated()
        )

    estimated_flops = estimate_flops(
        total_params,
        tokens_processed,
    )

    return {

        "Model": model_cfg["name"],

        "Params (M)": total_params / 1e6,

        "Embedding (M)": breakdown["embedding"] / 1e6,

        "Transformer (M)": breakdown["transformer"] / 1e6,

        "VRAM (GB)": peak_memory,

        "Steps/sec": steps_per_second,

        "Tokens/sec": tokens_per_second,

        "Elapsed (s)": elapsed,

        "Estimated FLOPs": estimated_flops,

    }


# ============================================================
# Run Benchmark
# ============================================================

results = []

for cfg in MODELS:

    try:

        results.append(
            benchmark_model(cfg)
        )

    except RuntimeError as e:

        print(f"\nOOM for {cfg['name']}")

        print(e)

        if DEVICE == "cuda":
           torch.cuda.empty_cache()

        continue


# ============================================================
# Results
# ============================================================

print_title("Benchmark Summary")

df = pd.DataFrame(results)

# Round values for cleaner display
display_df = df.copy()

display_df["Params (M)"] = display_df["Params (M)"].map(lambda x: f"{x:.2f}")
display_df["Embedding (M)"] = display_df["Embedding (M)"].map(lambda x: f"{x:.2f}")
display_df["Transformer (M)"] = display_df["Transformer (M)"].map(lambda x: f"{x:.2f}")
display_df["VRAM (GB)"] = display_df["VRAM (GB)"].map(lambda x: f"{x:.2f}")
display_df["Steps/sec"] = display_df["Steps/sec"].map(lambda x: f"{x:.2f}")
display_df["Tokens/sec"] = display_df["Tokens/sec"].map(lambda x: f"{x:,.0f}")
display_df["Elapsed (s)"] = display_df["Elapsed (s)"].map(lambda x: f"{x:.2f}")
display_df["Estimated FLOPs"] = display_df["Estimated FLOPs"].map(
    lambda x: f"{x:.3e}"
)

print(
    tabulate(
        display_df,
        headers="keys",
        tablefmt="github",
        showindex=False,
    )
)

# ============================================================
# Runtime Estimates
# ============================================================

print_title("Estimated Runtime")

TARGET_BUDGETS = [
    50_000_000,
    100_000_000,
    250_000_000,
    500_000_000,
]

runtime_rows = []

for row in results:

    tps = row["Tokens/sec"]

    estimates = {}

    for budget in TARGET_BUDGETS:

        hours = budget / tps / 3600

        estimates[f"{budget//1_000_000}M Tokens (hrs)"] = round(hours, 2)

    runtime_rows.append({

        "Model": row["Model"],

        **estimates

    })

runtime_df = pd.DataFrame(runtime_rows)

print(
    tabulate(
        runtime_df,
        headers="keys",
        tablefmt="github",
        showindex=False,
    )
)

# ============================================================
# Save Results
# ============================================================

results_dir = Path("results")
results_dir.mkdir(exist_ok=True)

csv_path = results_dir / "benchmark.csv"

df.to_csv(csv_path, index=False)

print()
print(f"Benchmark saved to: {csv_path}")

# ============================================================
# Recommendation
# ============================================================

print_title("Recommendation")

fastest = df.loc[df["Tokens/sec"].idxmax()]

largest = df.loc[df["Params (M)"].idxmax()]

print(f"Fastest Model          : {fastest['Model']}")
print(f"Largest Model Tested   : {largest['Model']}")

print()

print("Suggested next step:")

print(
    """
Use these numbers to decide the final model family
for the scaling-law experiments.

Example:

8M
12M
16M
24M
32M
48M
64M

Only include models that comfortably fit within
the available GPU memory and runtime budget.
"""
)

print("=" * 80)
print("Benchmark Complete")
print("=" * 80)