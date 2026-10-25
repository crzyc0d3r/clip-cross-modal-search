# CLIP cross-modal search

Index paired images and captions with CLIP, search images using text or an image, retrieve captions from an image, and classify a new image against candidate labels without training a classifier. Image and text encoders map both modalities into the same vector space; normalized dot products rank related examples.

The implementation uses the actual Transformers CLIP model. There is no alternate encoder when weights or services are unavailable. Tests inject controlled inputs and also exercise a tiny randomly initialized CLIP model without downloading pretrained weights.

## Code map

| File | Responsibility |
| --- | --- |
| `app.py` | CLI commands for indexing, retrieval, zero-shot classification, and the similarity matrix. |
| `clip_search.py` | Batched CLIP inference, normalization, stable cosine ranking, validated portable NPZ indexes, and label probabilities. |
| `gallery.py` | Reads local image/caption manifests and the public image-text dataset. |
| `fixtures/gallery.json` | Three synthetic color-image/caption pairs for a small local input. |
| `fixtures/red.ppm`, `fixtures/green.ppm`, `fixtures/blue.ppm` | Text-format sample images; no external image download required. |
| `tests/test_search.py` | Ranking, invalid vectors, index serialization and metadata validation. |
| `tests/test_encoder.py` | Batching/device/API behavior, label logits, and real tiny CLIP inference. |
| `tests/test_app.py` | Local and dataset loaders, full CLI indexing/search/classification/matrix round trip with an injected encoder. |
| `requirements.txt` | Pinned runtime packages; Python 3.12+ is required by the NumPy pin. |
| `.gitignore` | Excludes model weights, indexes, caches, environments and data artifacts. |

```mermaid
flowchart LR
    A[Local images and captions or public dataset] --> B[CLIP processor]
    B --> C[Image encoder]
    B --> D[Text encoder]
    C --> E[Normalized NPZ index]
    D --> E
    Q[Text or image query] --> F[Same CLIP encoders]
    F --> G[Cosine ranking]
    E --> G
    G --> H[Image IDs and captions]
    L[Image and candidate label prompts] --> I[CLIP scaled logits and softmax]
```

## Run

Create a Python 3.12+ virtual environment and install the pinned dependencies:

```sh
python -m venv .venv
python -m pip install -r requirements.txt
```

Activate the environment before the second command (`.venv\Scripts\Activate.ps1` in PowerShell, or `source .venv/bin/activate` on Linux/macOS). CPU is the explicit default. For CUDA, install the matching official PyTorch wheel for your platform and pass `--device cuda` before the subcommand.

The first model command downloads `openai/clip-vit-base-patch32` model/processor assets from Hugging Face. No API key is required. To use only cached assets, put `--local-files-only` before the subcommand. Network/model failures stop the command.

```sh
python app.py index --gallery fixtures/gallery.json --output colors.npz
python app.py search colors.npz --text "a red square" --top-k 2
python app.py search colors.npz --image fixtures/red.ppm --top-k 2
python app.py search colors.npz --image fixtures/red.ppm --target captions
python app.py classify fixtures/red.ppm "red square" "green square" "blue square"
python app.py matrix colors.npz
```

`matrix` prints an image-by-caption cosine matrix, suitable for a heatmap, without loading the model. Image-to-image search includes the query image if it is in the gallery. Cosine scores are similarities, not probabilities. Classification softmax scores are relative to the supplied labels and are not calibrated confidence.

Use the public image-text sample (21 paired rows) for more realistic retrieval:

```sh
python app.py index --dataset --limit 21 --output gallery.npz
python app.py search gallery.npz --text "Dog running on grass" --top-k 3
```

The dataset path explicitly downloads `jamescalam/image-text-demo`, requires its `image` and `text` columns, and disables remote dataset code. The local manifest is a JSON list of `id`, `caption`, and `image` fields; image paths resolve relative to the manifest. IDs must be unique. The index records the model ID and revision and retrieval reloads that identity automatically. Defaults pin model commit `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` and dataset commit `93edd1bca752c19f2cf64a5b24e2f3cf3a1e7fb1`, checked against official metadata. Override them with `index --revision COMMIT_SHA` and `--dataset-revision COMMIT_SHA` when deliberately updating assets. Text is truncated to the model's text context window.

## Verification and limits

```sh
python -B -m unittest discover -s tests -v
```

Tests use controlled embeddings to verify retrieval order, stable ties, batched inference, normalization, invalid inputs, persistence, and CLI flows. A separate real Transformers CLIP test creates tiny random text/vision models locally and checks both feature methods and joint classification. The synthetic color fixtures are plumbing inputs, not an accuracy benchmark. Pretrained weights, the public dataset download, live CUDA execution and semantic retrieval accuracy were not exercised. No fine-tuning, vector database or production server is included.

## Upstream projects

- [OpenAI CLIP](https://github.com/openai/CLIP)
- [Transformers](https://github.com/huggingface/transformers)
- [PyTorch](https://github.com/pytorch/pytorch)
- [Datasets](https://github.com/huggingface/datasets)
- [CLIP model assets](https://huggingface.co/openai/clip-vit-base-patch32)
- [Public image-text sample](https://huggingface.co/datasets/jamescalam/image-text-demo)

Package pins were checked against their PyPI release metadata. Model behavior follows the tensor feature API in Transformers 4.57.3; upgrading Transformers requires rechecking that API.
