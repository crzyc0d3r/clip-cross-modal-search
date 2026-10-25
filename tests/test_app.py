from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import app
from gallery import dataset_gallery, local_gallery
from test_encoder import controlled_encoder


ROOT = Path(__file__).resolve().parents[1]


class AppTests(unittest.TestCase):
    def invoke(self, *args):
        output = io.StringIO()
        with redirect_stdout(output):
            app.main(list(args))
        return json.loads(output.getvalue())

    def test_local_gallery_real_fixtures(self):
        entries = local_gallery(ROOT / "fixtures/gallery.json")
        self.assertEqual([entry.id for entry in entries], ["red", "green", "blue"])
        self.assertEqual(entries[0].image.getpixel((0, 0)), (255, 0, 0))

    def test_dataset_contract_is_explicit(self):
        rows = [{"text": "red square", "image": Image.new("RGB", (2, 2), "red")}]
        with patch("datasets.load_dataset", return_value=rows) as loader:
            entries = dataset_gallery(limit=1, revision="dataset-sha")
            self.assertEqual(entries[0].caption, "red square")
            loader.assert_called_once_with("jamescalam/image-text-demo", split="train", revision="dataset-sha", trust_remote_code=False)
        with self.assertRaises(ValueError):
            dataset_gallery(limit=0)

    def test_dataset_missing_columns_rejected(self):
        with patch("datasets.load_dataset", return_value=[{"text": "x", "image": "url"}]), self.assertRaises(ValueError):
            dataset_gallery()

    def test_complete_cli_round_trip(self):
        with tempfile.TemporaryDirectory() as directory, patch("app.ClipEncoder.load", return_value=controlled_encoder()) as load:
            index = str(Path(directory) / "gallery.npz")
            built = self.invoke("index", "--gallery", str(ROOT / "fixtures/gallery.json"), "--output", index)
            self.assertEqual(built["indexed"], 3)
            self.assertEqual(self.invoke("search", index, "--text", "red", "--top-k", "1")[0]["id"], "red")
            self.assertEqual(load.call_args.kwargs["model_id"], "controlled-test-model")
            self.assertEqual(load.call_args.kwargs["revision"], "test")
            self.assertEqual(self.invoke("search", index, "--image", str(ROOT / "fixtures/blue.ppm"), "--target", "captions")[0]["id"], "blue")
            self.assertEqual(self.invoke("search", index, "--image", str(ROOT / "fixtures/green.ppm"))[0]["id"], "green")
            self.assertEqual(self.invoke("classify", str(ROOT / "fixtures/red.ppm"), "red", "green")[0]["label"], "red")
            calls_before_matrix = load.call_count
            self.assertEqual(self.invoke("matrix", index)["cosine_similarity"][0], [1.0, 0.0, 0.0])
            self.assertEqual(load.call_count, calls_before_matrix)


if __name__ == "__main__":
    unittest.main()
