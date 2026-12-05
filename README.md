# AI engineering highlights

**Joe Elliott · AI engineer · Ayrshire, Scotland · Remote**

I build Luvio Studios: the software I use to develop models, prepare training data and make things with them. I write the code, work through the failures and use the system myself. These are selected parts of that work, with enough context to explain why they exist.

I am particularly interested in the engineering between a model and a system you can actually use: fitting training into available memory, knowing where the time goes, handling asynchronous results safely, and making sure the data reaching a model is what the software says it is.

This repository is a curated code sample. The full application stays private. The model architecture is published separately in [ScotGen](https://github.com/joeelliott87uk/scotgenpro).

## Start here

If you have five minutes, start with the optimiser and its parity test. Then read the cache checks or batch-result handling, depending on whether your interest is training infrastructure or applied AI systems.

| Example | Engineering problem | Code and explanation |
| --- | --- | --- |
| CPU-offloaded AdamW | Optimiser state competes with activations for VRAM. Move state to CPU while retaining gradient clipping, resumable state and useful timings. | [Code](highlights/optimizer_offload.py) · [Trade-offs](docs/optimizer.md) |
| Verified model cache | A cache directory can exist while a weight shard is missing, truncated or outside the expected cache. Check what the loader will actually use. | [Code](highlights/cache_validation.py) · [Design](docs/cache.md) |
| Training profiler | A fast forward pass does not tell you the cost of a complete optimiser step. Measure forward/backward and the training loop separately. | [Excerpt](excerpts/training_profiler.py) · [Method](docs/profiling.md) |
| Batch caption reconciliation | Results can arrive out of order, repeat, fail, or refer to a photo edited while the job was running. | [Excerpt](excerpts/batch_results.py) · [State handling](docs/batches.md) |
| Image geometry contract | Pixels, latent cells and tokens are different units. A UI label must resolve consistently all the way to the worker. | [Code](highlights/geometry.py) · [Contract](docs/geometry.md) |

## Run the checks

Python 3.10 or newer. Cache and geometry checks use the standard library; optimiser checks require PyTorch.

```bash
python -m unittest discover -s tests -v
# To include the optimiser checks:
python -m pip install torch
python -m unittest discover -s tests -v
```

The tests cover a missing/truncated weight file, an incomplete shard index, path traversal, inconsistent geometry, optimiser parity against PyTorch AdamW, non-finite gradients and save/resume continuity. They use synthetic data and make no network calls.

`highlights/` contains independently importable extracts. `excerpts/` contains selected integration code that needs the original application or trainer; it is provided for review, not as a runnable service. Their boundaries and dependencies are explained in the linked notes.

## What these examples establish

They show implementation choices and checks you can inspect. The CPU optimiser tests establish numerical agreement on a small CPU fixture; they do not measure GPU transfer performance. Cache validation establishes file completeness and index consistency, not cryptographic authenticity. Batch length checks do not establish caption accuracy. I have kept those distinctions explicit rather than attaching performance claims these examples cannot substantiate.

## About my work

I designed and built Luvio and wrote the substantial majority of its code. My work spans the Python backend, training and inference workers, data preparation, and the interface used to operate them. Building it has meant dealing with the practical details as well as the models: memory limits, interrupted jobs, stale results and the cost of running experiments.

I am based in Scotland and interested in remote AI engineering work where I can keep building and get deeper into model and systems engineering.

- [Luvio Studios](https://luviostudios.com)
- [ScotGen model repository](https://github.com/joeelliott87uk/scotgenpro)
- [Agent service project](https://github.com/joeelliott87uk/ai-agent-service)
- [Contact](https://luviostudios.com/contact)

## Source and ownership

**Engineering and source code: Joe Elliott.** These extracts come from my private `ai-research` repository. Module imports and surrounding application code have been trimmed for this collection; [PROVENANCE.json](PROVENANCE.json) records the original files, symbols and source revision. The tests here are focused checks for the public extracts.

Copyright © 2026 Joe Elliott. Published under the repository's existing [Apache 2.0 licence](LICENSE). No application database, model weights, datasets, credentials or private Git history are included.
