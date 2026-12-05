# Reconcile results before releasing data downstream

[Integration excerpt](../excerpts/batch_results.py)

Submitting a batch is only the start. A response must be associated with the correct local item, still be relevant to the current photo, and contain a usable caption before encoding can use it.

`import_line` uses the provider's `custom_id` to find an item, verifies its batch membership and only processes waiting items. Already processed output is ignored. Provider failures, refusals, malformed JSON and empty or implausibly sized captions become failures. Token usage is recorded independently of whether the caption is accepted.

The actual save is delegated to the application's shared caption-result handler, passing the original input hash and a stable receipt. That handler owns the stale-input check and queue transition. A conflict is recorded as `changed`, preserving the owner's edit. `collect` handles both output and error files and explicitly marks items without results as failed.

**Dependencies:** `Item` and `Photo` are database models; `part` identifies the local batch; `call` is the provider client; `prep_caption_result` is the shared save handler. These are deliberately not published with this excerpt. The relative imports and integration names are retained to make that boundary visible.

**Limits:** the status check protects sequential replay, not concurrent collectors by itself. The enclosing worker serialises collection. This excerpt alone does not establish exactly-once processing across multiple hosts. Caption length checks are structural screening, not a judgement of factual accuracy.
