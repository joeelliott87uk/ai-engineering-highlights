# CPU-offloaded optimiser

[Implementation](../highlights/optimizer_offload.py) · [Tests](../tests/test_optimizer.py)

Training needs more memory than the model weights alone. AdamW keeps optimiser moments, and activations and gradients need room too. This implementation keeps master parameters and AdamW state in CPU RAM while the training model stays on its device.

Each step copies available gradients to CPU, releases the device gradients, computes a global gradient norm, clips when needed, updates with PyTorch AdamW and copies the updated parameters back. Weight decay applies to matrices rather than biases or normalisation gains. A non-finite norm returns without applying an update.

The return value separates gradient transfer, AdamW computation and weight transfer time. That distinction matters: offloading can make a model fit while making each step slower. I would choose it from measured step time and memory use, rather than assuming less VRAM means a cheaper run.

The same object exposes weights and optimiser state for checkpointing. Tests compare multiple clipped updates with ordinary AdamW and check continuation after saving and loading state.

**Boundary:** this is synchronous offload, not a distributed or overlapped optimiser. Master parameters preserve the input parameter dtype; the class does not independently guarantee FP32 master weights. Tests run with FP32 CPU tensors. PCIe transfer cost, GPU memory savings and large-model throughput need hardware measurements.
