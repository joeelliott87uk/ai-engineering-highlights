# A cache hit needs evidence

[Implementation](../highlights/cache_validation.py) · [Tests](../tests/test_core.py)

Repeated model downloads consume paid startup time. But treating an existing directory as a hit can move the failure later, after a GPU has been rented and the loader starts.

The selected functions build an inference-file manifest, prefer safetensors when available, require configuration and tokenizer files, check expected file sizes, and verify that a shard index only names files in the manifest. Missing or truncated files produce an explicit incomplete result.

Resolved paths must remain within the Hub cache root. This permits the Hub's shared blob layout while rejecting references outside the cache. Supplied filenames cannot contain traversal components or absolute paths. Metadata files can be selected, but this code does not execute them.

**Boundary:** these are completeness checks, not content hashes or a malware scanner. Same-size corruption is not detected. Revision resolution, download locking, mount verification and loader integration remain in the full worker; this extract does not claim to implement those pieces.
