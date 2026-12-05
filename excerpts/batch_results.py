"""Batch result reconciliation excerpt. Read alongside docs/batches.md; not standalone.

Copyright 2026 Joe Elliott. SPDX-License-Identifier: Apache-2.0
"""
import json
from fastapi import HTTPException
from sqlalchemy import select
# Integration excerpt: Item, models, main, schemas, MODEL and call belong to the private app.
# Relative application imports inside these functions are retained intentionally.

def import_line(db, part, line):
    from . import main, schemas
    if not isinstance(line.get("custom_id"), str):
        return
    item = db.get(Item, line.get("custom_id"))
    if item is None or item.part_id != part.id or item.status != "waiting":
        return
    try:
        response = line.get("response") or {}
        body = response.get("body") or {}
        usage = body.get("usage") or {}
        item.input_tokens = int(usage.get("input_tokens") or 0)
        item.output_tokens = int(usage.get("output_tokens") or 0)
        if line.get("error") or response.get("status_code") != 200 or body.get("status") != "completed":
            raise ValueError("OpenAI did not return a completed caption.")
        content = [c for out in body.get("output", []) if out.get("type") == "message" for c in out.get("content", [])]
        if any(c.get("type") == "refusal" for c in content):
            raise ValueError("OpenAI declined this image; its existing caption is unchanged.")
        answer = json.loads("".join(c.get("text", "") for c in content if c.get("type") == "output_text"))
        caption = " ".join(str(answer.get("caption") or "").split())
        if not 12 <= len(caption.split()) <= 650 or caption.lower().startswith(("i cannot", "i can't", "sorry", "i'm sorry", "i am sorry")):
            raise ValueError("The response was empty, too short, too long or a refusal.")
        photo = db.get(models.Photo, item.photo_id)
        if photo is None:
            raise HTTPException(409, "The photo was removed while the batch ran.")
        result = main.prep_caption_result(item.photo_id, schemas.CaptionResult(
            input_hash=item.snapshot["input_hash"], receipt="batch-" + item.id,
            caption={"caption": caption, "by": MODEL, "doubt": 0, "notes": []},
            group=answer.get("group") or None), db)
        if result.get("gone"):
            raise HTTPException(409, "The photo was removed.")
        item.status, item.caption = "saved", caption
    except HTTPException as error:
        item.status, item.error = "changed", str(error.detail)[:250]
    except (ValueError, TypeError, KeyError, AttributeError):
        item.status, item.error = "failed", "No usable caption returned. Original photo and caption kept."
    db.commit()


def collect(db, part, remote):
    for field in ("output_file_id", "error_file_id"):
        if remote.get(field):
            # Files are bounded by CHUNK * max_output_tokens; results may arrive in any order.
            result = call("GET", f"/files/{remote[field]}/content")
            for line in result.text.splitlines():
                if line.strip():
                    try:
                        parsed = json.loads(line)
                        if isinstance(parsed, dict):
                            import_line(db, part, parsed)
                    except (ValueError, TypeError):
                        continue  # an unreadable row becomes a visible missing result below
    for item in db.scalars(select(Item).where(Item.part_id == part.id, Item.status == "waiting")):
        item.status = "failed"
        item.error = f"No result: batch {remote['status']}. Saved captions were kept."
    part.status = "imported"
    db.commit()

