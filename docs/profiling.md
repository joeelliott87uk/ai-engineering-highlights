# Measure the work the trainer actually does

[Integration excerpt](../excerpts/training_profiler.py)

`measure_tier` calls the trainer's actual micro-step, performs backward propagation, excludes warm-up iterations and synchronises queued device work before recording elapsed time. It records the average and range alongside a memory probe. Different crop sizes receive a token-based batch size.

`run_trainer` measures complete training steps using a synthetic source. It separates micro-step time from the rest of the step and reports CPU gradient transfer, AdamW update and transfer back to the device. This helps distinguish a model-compute problem from an optimiser or offload bottleneck.

**Dependencies:** the full trainer supplies configuration, source construction, `micro_step`, `repa_weight` and `train`. The probe supplies `reset` and `peak`. The excerpt intentionally does not duplicate the architecture or publish the training application.

**Limits:** this is diagnostic code, not a benchmark result. Synthetic inputs do not establish real-data loading throughput. Checkpoint cadence is suppressed during this short run, so its checkpoint field does not represent steady-state checkpoint overhead. CUDA synchronisation uses the current device; multi-device profiling needs explicit device handling. No speedup or hardware utilisation claim is made here.
