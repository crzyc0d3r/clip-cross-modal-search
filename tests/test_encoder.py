from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
import torch

from clip_search import ClipEncoder


class ControlledProcessor:
    def __init__(self):
        self.calls = []

    def __call__(self, *, text=None, images=None, **kwargs):
        self.calls.append((text, images, kwargs))
        result = {}
        if text is not None:
            indices = [next((i + 1 for i, color in enumerate(("red", "green", "blue")) if color in line), 1)
                       for line in text]
            result["input_ids"] = torch.tensor([[0, i, 7, 7] for i in indices])
            result["attention_mask"] = torch.ones((len(text), 4), dtype=torch.long)
        if images is not None:
            arrays = [np.asarray(image.resize((8, 8)), dtype=np.float32).transpose(2, 0, 1) / 255 for image in images]
            result["pixel_values"] = torch.tensor(np.stack(arrays))
        return result


class ControlledModel:
    def __init__(self):
        self.config = SimpleNamespace(text_config=SimpleNamespace(max_position_embeddings=8))
        self.training = True
        self.calls = []

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        self.training = False
        return self

    def get_text_features(self, input_ids, attention_mask):
        assert not torch.is_grad_enabled()
        self.calls.append(("text", len(input_ids)))
        return torch.nn.functional.one_hot(input_ids[:, 1] - 1, 3).float() * 3

    def get_image_features(self, pixel_values):
        assert not torch.is_grad_enabled()
        self.calls.append(("image", len(pixel_values)))
        return pixel_values.mean(dim=(2, 3)) * 2

    def __call__(self, input_ids, attention_mask, pixel_values):
        texts = self.get_text_features(input_ids, attention_mask)
        images = self.get_image_features(pixel_values)
        return SimpleNamespace(logits_per_image=torch.nn.functional.normalize(images) @ torch.nn.functional.normalize(texts).T * 2)


def controlled_encoder(batch_size=2):
    return ClipEncoder(ControlledModel(), ControlledProcessor(), model_id="controlled-test-model", revision="test", batch_size=batch_size)


class EncoderTests(unittest.TestCase):
    def test_batches_normalized_on_device_with_no_grad(self):
        encoder = controlled_encoder()
        features = encoder.text(["red", "green", "blue", "red", "green"])
        np.testing.assert_allclose(np.linalg.norm(features, axis=1), np.ones(5))
        self.assertEqual(encoder.model.calls, [("text", 2), ("text", 2), ("text", 1)])
        self.assertEqual(encoder.model.device, "cpu")
        self.assertFalse(encoder.model.training)
        self.assertEqual(encoder.processor.calls[0][2]["max_length"], 8)
        self.assertTrue(encoder.processor.calls[0][2]["truncation"])

    def test_images_batch_and_convert_rgb(self):
        encoder = controlled_encoder(1)
        features = encoder.images([Image.new("RGBA", (2, 2), (255, 0, 0, 1)), Image.new("RGB", (2, 2), "blue")])
        np.testing.assert_allclose(features, [[1, 0, 0], [0, 0, 1]])
        self.assertEqual(encoder.model.calls, [("image", 1), ("image", 1)])

    def test_relative_label_probabilities(self):
        result = controlled_encoder().classify(Image.new("RGB", (2, 2), "green"), ["red square", "green square", "blue square"])
        self.assertEqual(result[0]["label"], "green square")
        self.assertAlmostEqual(sum(row["probability"] for row in result), 1, places=6)

    def test_rejects_invalid_input(self):
        encoder = controlled_encoder()
        for values in ([], [""], ["  "], [None]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                encoder.text(values)
        with self.assertRaises(ValueError):
            controlled_encoder(0)
        for labels in ([], [""], ["cat", "cat"], ["cat", " cat "]):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                encoder.classify(Image.new("RGB", (2, 2), "red"), labels)

    def test_rejects_invalid_feature_shape_and_logits(self):
        encoder = controlled_encoder()
        encoder.model.get_text_features = lambda **kwargs: torch.ones(5)
        with self.assertRaises(ValueError):
            encoder.text(["red"])
        class BadModel(ControlledModel):
            def __call__(self, **kwargs):
                return SimpleNamespace(logits_per_image=torch.tensor([[float("nan")]]))
        encoder = ClipEncoder(BadModel(), ControlledProcessor())
        with self.assertRaises(ValueError):
            encoder.classify(Image.new("RGB", (2, 2), "red"), ["red"])

    def test_real_transformers_tiny_clip_api_without_downloads(self):
        from transformers import CLIPConfig, CLIPModel, CLIPTextConfig, CLIPVisionConfig
        torch.manual_seed(7)
        config = CLIPConfig(text_config=CLIPTextConfig(vocab_size=8, hidden_size=16, intermediate_size=32,
                                num_hidden_layers=1, num_attention_heads=2, max_position_embeddings=8,
                                bos_token_id=0, eos_token_id=7, pad_token_id=7).to_dict(),
                            vision_config=CLIPVisionConfig(hidden_size=16, intermediate_size=32,
                                num_hidden_layers=1, num_attention_heads=2, image_size=8, patch_size=4).to_dict(),
                            projection_dim=8)
        encoder = ClipEncoder(CLIPModel(config), ControlledProcessor(), batch_size=1)
        self.assertEqual(encoder.text(["red", "blue"]).shape, (2, 8))
        self.assertEqual(encoder.images([Image.new("RGB", (8, 8), "red")]).shape, (1, 8))
        result = encoder.classify(Image.new("RGB", (8, 8), "red"), ["red", "blue"])
        self.assertAlmostEqual(sum(row["probability"] for row in result), 1, places=5)


if __name__ == "__main__":
    unittest.main()
