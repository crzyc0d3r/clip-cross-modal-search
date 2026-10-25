"""Batched CLIP embeddings, cosine retrieval, and zero-shot classification."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


MODEL_ID = "openai/clip-vit-base-patch32"
MODEL_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"


def normalize(rows):
    values = np.asarray(rows, dtype=np.float32)
    if values.ndim != 2 or not all(values.shape) or not np.isfinite(values).all():
        raise ValueError("Embeddings must be a nonempty finite matrix")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Embedding rows must have finite nonzero norms")
    return values / norms


def rank(query, candidates, top_k=3):
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    query, candidates = normalize(query), normalize(candidates)
    if len(query) != 1 or query.shape[1] != candidates.shape[1]:
        raise ValueError("One query and matching embedding dimensions are required")
    scores = (query @ candidates.T)[0]
    order = np.argsort(-scores, kind="stable")[:top_k]
    return [(int(i), float(scores[i])) for i in order]


class ClipEncoder:
    """Uses the tensor-returning feature API in Transformers 4.57.3."""

    def __init__(self, model, processor, *, model_id=MODEL_ID, revision=MODEL_REVISION, device="cpu", batch_size=8):
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.model = model.to(device).eval()
        self.processor = processor
        self.model_id, self.revision = model_id, revision
        self.device, self.batch_size = device, batch_size

    @classmethod
    def load(cls, *, model_id=MODEL_ID, revision=MODEL_REVISION, device="cpu", batch_size=8, local_files_only=False):
        from transformers import CLIPModel, CLIPProcessor

        model = CLIPModel.from_pretrained(model_id, revision=revision, local_files_only=local_files_only, use_safetensors=True)
        processor = CLIPProcessor.from_pretrained(model_id, revision=revision, local_files_only=local_files_only)
        return cls(model, processor, model_id=model_id, revision=revision, device=device, batch_size=batch_size)

    def _features(self, items, modality):
        if not items:
            raise ValueError("At least one input is required")
        batches = []
        with torch.inference_mode():
            for start in range(0, len(items), self.batch_size):
                batch = items[start:start + self.batch_size]
                if modality == "text":
                    if any(not isinstance(text, str) or not text.strip() for text in batch):
                        raise ValueError("Text inputs must be nonempty strings")
                    inputs = self.processor(text=batch, return_tensors="pt", padding=True, truncation=True,
                                            max_length=self.model.config.text_config.max_position_embeddings)
                    inputs = {key: value.to(self.device) for key, value in inputs.items()}
                    features = self.model.get_text_features(**inputs)
                else:
                    inputs = self.processor(images=[image.convert("RGB") for image in batch], return_tensors="pt")
                    inputs = {key: value.to(self.device) for key, value in inputs.items()}
                    features = self.model.get_image_features(**inputs)
                if not isinstance(features, torch.Tensor) or features.ndim != 2 or len(features) != len(batch):
                    raise ValueError("The pinned CLIP feature API must return one tensor row per input")
                batches.append(features.detach().float().cpu().numpy())
        return normalize(np.concatenate(batches, axis=0))

    def text(self, texts):
        return self._features(texts, "text")

    def images(self, images):
        return self._features(images, "image")

    def classify(self, image, labels):
        if not labels or any(not isinstance(label, str) or not label.strip() for label in labels):
            raise ValueError("At least one nonempty label is required")
        labels = [label.strip() for label in labels]
        if len(set(labels)) != len(labels):
            raise ValueError("Labels must be unique")
        prompts = [f"a photo of a {label}" for label in labels]
        inputs = self.processor(text=prompts, images=[image.convert("RGB")], return_tensors="pt", padding=True,
                                truncation=True, max_length=self.model.config.text_config.max_position_embeddings)
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.inference_mode():
            logits = self.model(**inputs).logits_per_image
            if logits.shape != (1, len(labels)) or not torch.isfinite(logits).all():
                raise ValueError("Invalid image-label logits")
            probabilities = logits.softmax(dim=1)[0].float().cpu().numpy()
        order = np.argsort(-probabilities, kind="stable")
        return [{"label": labels[i], "probability": float(probabilities[i])} for i in order]


@dataclass
class SearchIndex:
    ids: list[str]
    captions: list[str]
    image_features: np.ndarray
    text_features: np.ndarray
    model_id: str
    revision: str

    def __post_init__(self):
        self.image_features, self.text_features = normalize(self.image_features), normalize(self.text_features)
        if not isinstance(self.ids, list) or not self.ids or any(not isinstance(i, str) or not i.strip() for i in self.ids):
            raise ValueError("Index IDs must be unique nonempty strings")
        if len(self.ids) != len(set(self.ids)):
            raise ValueError("Index IDs must be unique")
        if not isinstance(self.captions, list) or len(self.ids) != len(self.captions) or any(not isinstance(c, str) or not c.strip() for c in self.captions):
            raise ValueError("Every image needs a nonempty caption")
        if self.image_features.shape != self.text_features.shape or len(self.ids) != len(self.image_features):
            raise ValueError("Image and caption embeddings must have matching rows and dimensions")
        if any(not isinstance(value, str) or not value.strip() for value in (self.model_id, self.revision)):
            raise ValueError("Index model identity is required")

    @classmethod
    def build(cls, entries, encoder):
        return cls([e.id for e in entries], [e.caption for e in entries],
                   encoder.images([e.image for e in entries]), encoder.text([e.caption for e in entries]),
                   encoder.model_id, encoder.revision)

    def save(self, path):
        with Path(path).open("wb") as stream:
            np.savez_compressed(stream, ids=np.array(self.ids, dtype=str), captions=np.array(self.captions, dtype=str),
                                image_features=self.image_features, text_features=self.text_features,
                                model_id=np.array(self.model_id), revision=np.array(self.revision))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            for key, dimensions in (("ids", 1), ("captions", 1), ("model_id", 0), ("revision", 0)):
                value = archive[key]
                if value.ndim != dimensions or value.dtype.kind != "U":
                    raise ValueError(f"Index field {key} has an invalid shape or string type")
            return cls(archive["ids"].tolist(), archive["captions"].tolist(), archive["image_features"],
                       archive["text_features"], archive["model_id"].item(), archive["revision"].item())

    def search(self, query, *, target="images", top_k=3):
        if target not in {"images", "captions"}:
            raise ValueError("target must be images or captions")
        candidates = self.image_features if target == "images" else self.text_features
        return [{"id": self.ids[i], "caption": self.captions[i], "cosine_similarity": score}
                for i, score in rank(query, candidates, top_k)]

    def similarity_matrix(self):
        """Rows are images, columns are captions; useful for a heatmap."""
        return self.image_features @ self.text_features.T
