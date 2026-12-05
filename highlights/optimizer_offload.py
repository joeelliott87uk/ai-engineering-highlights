"""CPU-offloaded AdamW, extracted from the Luvio trainer. See docs/optimizer.md.

Copyright 2026 Joe Elliott. SPDX-License-Identifier: Apache-2.0
"""
import math
import time
import torch
import torch.nn as nn

def parameter_groups(named_parameters, weight_decay):
    """Weight decay on weight matrices only (not biases, norm gains or AdaLN tables)."""
    decay, no_decay = [], []
    for name, parameter in named_parameters:
        is_matrix = parameter.ndim >= 2 and not name.endswith("table")
        (decay if is_matrix else no_decay).append(parameter)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


class CPUOffloadedAdamW:
    """
    AdamW whose master weights and moments stay in system RAM. PyTorch's own
    AdamW does the update on the CPU; the GPU only holds weights + gradients.
    """

    location = "cpu"

    def __init__(self, model, cfg):
        self.entries = []               # (name, gpu_parameter, cpu_master)
        for name, gpu_parameter in model.named_parameters():
            if gpu_parameter.requires_grad:
                master = nn.Parameter(gpu_parameter.detach().to("cpu", copy=True))
                self.entries.append((name, gpu_parameter, master))

        self.optimizer = torch.optim.AdamW(
            parameter_groups([(n, m) for n, _, m in self.entries], cfg.weight_decay),
            lr=cfg.lr, betas=cfg.betas, eps=cfg.eps,
        )
        self.parameter_count = sum(m.numel() for _, _, m in self.entries)

    def zero_grad(self):
        for _, gpu_parameter, _ in self.entries:
            gpu_parameter.grad = None

    @torch.no_grad()
    def step(self, lr, max_grad_norm):
        start = time.perf_counter()

        active = []
        squared = 0.0
        for entry in self.entries:
            _, gpu_parameter, master = entry
            if gpu_parameter.grad is None:
                master.grad = None
                continue
            master.grad = gpu_parameter.grad.to("cpu")
            gpu_parameter.grad = None            # free VRAM straight away
            squared += float(torch.linalg.vector_norm(master.grad)) ** 2
            active.append(entry)

        gradient_norm = math.sqrt(squared) if math.isfinite(squared) else float("nan")
        transferred = time.perf_counter()

        if not math.isfinite(gradient_norm):
            for _, _, master in active:
                master.grad = None
            return float("nan"), {}

        # Same rule as torch.nn.utils.clip_grad_norm_, applied to the CPU copy.
        scale = min(1.0, max_grad_norm / (gradient_norm + 1e-6))
        if scale < 1.0:
            for _, _, master in active:
                master.grad.mul_(scale)

        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.step()
        updated = time.perf_counter()

        for _, gpu_parameter, master in active:
            gpu_parameter.copy_(master.to(gpu_parameter.device))
            master.grad = None

        return gradient_norm, {
            "grad_to_cpu_s": transferred - start,
            "adamw_s": updated - transferred,
            "weights_to_gpu_s": time.perf_counter() - updated,
        }

    @torch.no_grad()
    def push(self, weights=None):
        """Copy CPU weights onto the GPU model: the masters, or e.g. EMA weights."""
        for name, gpu_parameter, master in self.entries:
            source = master if weights is None else weights[name]
            gpu_parameter.copy_(source.to(gpu_parameter.device))

    def weights(self):
        return {name: master.detach() for name, _, master in self.entries}

    def state_dict(self):
        return self.optimizer.state_dict()

    @torch.no_grad()
    def load(self, weights, optimizer_state=None):
        for name, _, master in self.entries:
            master.copy_(weights[name])
        self.push()
        if optimizer_state is not None:
            self.optimizer.load_state_dict(optimizer_state)

