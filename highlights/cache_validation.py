"""Model snapshot completeness checks, extracted from the worker cache. See docs/cache.md.

Copyright 2026 Joe Elliott. SPDX-License-Identifier: Apache-2.0
"""
import json
from pathlib import Path, PurePosixPath

class CacheError(RuntimeError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def filename(value):
    name = str(value)
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or "\\" in name:
        raise CacheError("cache_manifest_path_invalid")
    return name


def inference_files(siblings):
    files = {}
    for item in siblings:
        name = filename(item.rfilename if hasattr(item, "rfilename") else item["rfilename"])
        size = item.size if hasattr(item, "size") else item.get("size")
        if isinstance(size, int) and size >= 0:
            files[name] = size
    safe = [name for name in files if name.endswith(".safetensors")]
    weights = safe or [name for name in files if name.endswith(".bin") and ("pytorch_model" in name or name == "model.bin")]
    extensions = (".json", ".txt", ".model", ".tiktoken", ".jinja", ".jinja2", ".py", ".yaml", ".yml")
    selected = {name: size for name, size in files.items() if (name in weights or name.endswith(extensions))
                and not (safe and name.endswith("pytorch_model.bin.index.json"))}
    has_tokenizer = any(name in selected for name in ("tokenizer.json", "tokenizer.model", "vocab.txt")) or all(name in selected for name in ("vocab.json", "merges.txt"))
    if not weights or "config.json" not in selected or not has_tokenizer or len(selected) > 5000:
        raise CacheError("cache_inference_manifest_incomplete")
    return selected


def verify_snapshot(snapshot, files):
    snapshot = Path(snapshot)
    # The files must stay inside the hub cache. They used to be required to sit inside the model's own folder, but the
    # Hub client now keeps large files in one blob store for the whole cache (hub/blobs/ab/abcd...), outside that
    # folder: every big file of a freshly downloaded model was refused though its size was right.
    repository = snapshot.parent.parent.parent.resolve()
    missing, present, total = [], 0, 0
    for name, size in files.items():
        try:
            path = snapshot / filename(name)
            resolved = path.resolve(strict=True)
            valid = resolved.is_relative_to(repository) and resolved.is_file() and resolved.stat().st_size == size
        except (OSError, RuntimeError):
            valid = False
        if valid:
            present += 1
            total += size
        else:
            missing.append(name)
    if not missing:
        for name in files:
            if name.endswith((".safetensors.index.json", "pytorch_model.bin.index.json")):
                try:
                    with (snapshot / name).open("rb") as stream:
                        raw = stream.read(8_000_001)
                    index = json.loads(raw) if len(raw) <= 8_000_000 else {}
                    shards = index.get("weight_map")
                    if not isinstance(shards, dict) or not shards or any(filename(shard) not in files for shard in shards.values()):
                        missing.append(name)
                except (OSError, ValueError, TypeError):
                    missing.append(name)
    return {"complete": not missing, "missing": missing, "files_verified": present, "bytes_verified": total}

