import tempfile
from pathlib import Path
import unittest

import numpy as np

from clip_search import SearchIndex, normalize, rank


class SearchTests(unittest.TestCase):
    def index(self):
        return SearchIndex(["red", "green", "blue"], ["red square", "green square", "blue square"],
                           np.eye(3) * 4, np.eye(3) * 2, "tiny-test-model", "test-revision")

    def test_cosine_not_raw_magnitude(self):
        self.assertEqual(rank([[1, 1]], [[100, 0], [1, 1]])[0][0], 1)

    def test_ties_preserve_input_order_and_k_is_bounded(self):
        self.assertEqual(rank([[1, 0]], [[1, 0], [1, 0]], 20), [(0, 1.0), (1, 1.0)])

    def test_invalid_embeddings(self):
        for value in ([], [[0, 0]], [[np.nan, 0]], [[np.inf, 1]], [1, 2]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize(value)

    def test_invalid_query_dimensions_or_k(self):
        for query, vectors, k in (([[1]], [[1, 0]], 1), ([[1], [2]], [[1]], 1), ([[1]], [[1]], 0),
                                  ([[1]], [[1]], True), ([[1]], [[1]], 1.5)):
            with self.subTest(k=k), self.assertRaises(ValueError):
                rank(query, vectors, k)

    def test_round_trip_no_pickle_and_all_search_modes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index.npz"
            original = self.index()
            original.save(path)
            restored = SearchIndex.load(path)
            self.assertEqual(restored.model_id, "tiny-test-model")
            self.assertEqual(restored.revision, "test-revision")
            for target in ("images", "captions"):
                self.assertEqual(restored.search([[0, 0, 4]], target=target)[0]["id"], "blue")
            np.testing.assert_allclose(restored.similarity_matrix(), np.eye(3))
            with np.load(path, allow_pickle=False) as archive:
                self.assertEqual(archive["ids"].dtype.kind, "U")

    def test_malformed_index_metadata(self):
        for ids, captions, images, texts in ((["a", "a"], ["x", "y"], np.eye(2), np.eye(2)),
                                              (["a"], [""], [[1]], [[1]]),
                                              (["a"], ["x"], [[1, 0]], [[1]])):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                SearchIndex(ids, captions, images, texts, "m", "r")

    def test_invalid_target(self):
        with self.assertRaises(ValueError):
            self.index().search([[1, 0, 0]], target="wrong")

    def test_scalar_strings_and_numeric_model_identity_rejected(self):
        with self.assertRaises(ValueError):
            SearchIndex("a", "x", [[1]], [[1]], "m", "r")
        with self.assertRaises(ValueError):
            SearchIndex(["a"], ["x"], [[1]], [[1]], 123, "r")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "malformed.npz"
            for ids, model in ((np.array("a"), np.array("m")), (np.array(["a"]), np.array(123))):
                with path.open("wb") as stream:
                    np.savez(stream, ids=ids, captions=np.array(["x"]), image_features=[[1]], text_features=[[1]],
                             model_id=model, revision=np.array("r"))
                with self.assertRaises(ValueError):
                    SearchIndex.load(path)


if __name__ == "__main__":
    unittest.main()
