"""Profiler integration excerpt. Requires ScotGen trainer interfaces. See docs/profiling.md.

Copyright 2026 Joe Elliott. SPDX-License-Identifier: Apache-2.0
"""
import dataclasses
import time
import torch
# Requires the full trainer; this is a reading excerpt, not a standalone entry point.
from scotgen import train as trainer

def sync(model):
    """Force the device to finish its queued work."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        return
    for parameter in model.parameters():
        if parameter.grad is not None:
            parameter.grad.flatten()[0].item()
            return


def measure_tier(model, source, size, cfg, device, probe, steps, warmup):
    """Seconds per training micro-batch at one crop size, using the trainer's own step."""
    tokens = (size // model.config["patch_size"]) ** 2
    batch_size = max(1, cfg.batch_tokens // tokens)
    result = {"latent": size, "tokens": tokens, "batch": batch_size, "ok": False}
    source.crop_sizes, source.crop_weights = (size,), None
    repa_w = trainer.repa_weight(cfg, 1)
    probe.reset()

    try:
        timings = []
        for index in range(warmup + steps):
            model.zero_grad(set_to_none=True)
            start = time.perf_counter()
            loss, _, _ = trainer.micro_step(
                model, source.train_batch(cfg.batch_tokens), source, cfg, device, repa_w
            )
            value = loss.item()
            (loss / cfg.accumulation_steps).backward()
            sync(model)
            if index >= warmup:
                timings.append(time.perf_counter() - start)
        if value != value:
            raise RuntimeError("loss was NaN")
        result.update(ok=True, seconds=sum(timings) / len(timings),
                      fastest=min(timings), slowest=max(timings))
    except RuntimeError as error:
        result["error"] = str(error).splitlines()[0][:200]

    model.zero_grad(set_to_none=True)
    result["memory"] = probe.peak()
    return result


def run_trainer(cfg, tiers, mix, text_tokens, steps, probe, folder, references=0,
                reference_size=32):
    """Real trainer steps with the crop mix. Returns timings from its metrics."""
    probe.reset()
    source = trainer.make_synthetic_source(cfg, text_tokens, tiers, mix,
                                           references, reference_size)
    run_cfg = dataclasses.replace(
        cfg, run_dir=str(folder), checkpoint_every=10 ** 9, validate_every=0,
    )
    result = {"ok": False, "steps": steps, "accumulation": cfg.accumulation_steps}
    try:
        history = trainer.train(run_cfg, source, steps=steps, resume=False, external=False)
        count = len(history)
        result.update(
            ok=True,
            step_seconds=sum(r["step_s"] for r in history) / count,
            micro_seconds=sum(r["micro_steps_s"] for r in history) / count
            / cfg.accumulation_steps,
            round_trip_seconds=sum(r["step_s"] - r["micro_steps_s"] for r in history) / count,
            grad_to_cpu_seconds=sum(r.get("grad_to_cpu_s", 0.0) for r in history) / count,
            adamw_seconds=sum(r["adamw_s"] for r in history) / count,
            weights_to_gpu_seconds=sum(r.get("weights_to_gpu_s", 0.0) for r in history) / count,
            samples_per_step=sum(r["samples"] for r in history) / count,
            checkpoint_seconds=history[-1].get("checkpoint_s"),
            final_loss=history[-1]["flow_loss"],
        )
    except RuntimeError as error:
        result["error"] = str(error).splitlines()[0][:200]
    result["memory"] = probe.peak()
    return result

