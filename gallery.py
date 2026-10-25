"""Load paired local images/captions or the small public image-text dataset."""

from dataclasses import dataclass
import json
from pathlib import Path

from PIL import Image


DATASET_REVISION = "93edd1bca752c19f2cf64a5b24e2f3cf3a1e7fb1"


@dataclass
class Entry:
    id: str
    caption: str
    image: Image.Image


def open_image(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def local_gallery(path):
    path = Path(path)
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Gallery JSON must be a nonempty list")
    entries = []
    for row in rows:
        if not isinstance(row, dict) or any(not isinstance(row.get(k), str) or not row[k].strip() for k in ("id", "caption", "image")):
            raise ValueError("Each gallery row requires nonempty id, caption, and image strings")
        entries.append(Entry(row["id"], row["caption"], open_image(path.parent / row["image"])))
    if len({entry.id for entry in entries}) != len(entries):
        raise ValueError("Gallery IDs must be unique")
    return entries


def dataset_gallery(*, limit=21, revision=DATASET_REVISION):
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("Dataset limit must be a positive integer")
    from datasets import load_dataset

    dataset = load_dataset("jamescalam/image-text-demo", split="train", revision=revision, trust_remote_code=False)
    entries = []
    for i in range(min(limit, len(dataset))):
        row = dataset[i]
        if not isinstance(row.get("text"), str) or not row["text"].strip() or not isinstance(row.get("image"), Image.Image):
            raise ValueError("Expected dataset columns text (string) and image (PIL image)")
        entries.append(Entry(str(i), row["text"], row["image"].convert("RGB")))
    if not entries:
        raise ValueError("Dataset contains no image-text rows")
    return entries
