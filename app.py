"""Command-line image indexing, text/image retrieval, and classification."""

import argparse
import json

from clip_search import ClipEncoder, MODEL_ID, MODEL_REVISION, SearchIndex
from gallery import DATASET_REVISION, dataset_gallery, local_gallery, open_image


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--device", default="cpu", help="Explicit torch device, e.g. cpu or cuda")
    result.add_argument("--batch-size", type=int, default=8)
    result.add_argument("--local-files-only", action="store_true", help="Do not download model assets")
    commands = result.add_subparsers(dest="command", required=True)
    build = commands.add_parser("index")
    source = build.add_mutually_exclusive_group(required=True)
    source.add_argument("--gallery", help="Local JSON manifest")
    source.add_argument("--dataset", action="store_true", help="Download the public 21-row image-text dataset")
    build.add_argument("--limit", type=int, default=21)
    build.add_argument("--dataset-revision", default=DATASET_REVISION)
    build.add_argument("--model", default=MODEL_ID)
    build.add_argument("--revision", default=MODEL_REVISION, help="Model commit SHA or revision")
    build.add_argument("--output", default="index.npz")
    search = commands.add_parser("search")
    search.add_argument("index")
    query = search.add_mutually_exclusive_group(required=True)
    query.add_argument("--text")
    query.add_argument("--image")
    search.add_argument("--target", choices=["images", "captions"], default="images")
    search.add_argument("--top-k", type=int, default=3)
    classify = commands.add_parser("classify")
    classify.add_argument("image")
    classify.add_argument("labels", nargs="+")
    classify.add_argument("--model", default=MODEL_ID)
    classify.add_argument("--revision", default=MODEL_REVISION)
    matrix = commands.add_parser("matrix", help="Print image/caption cosine matrix as JSON")
    matrix.add_argument("index")
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "matrix":
        index = SearchIndex.load(args.index)
        print(json.dumps({"image_rows": index.ids, "caption_columns": index.captions,
                          "cosine_similarity": index.similarity_matrix().tolist()}, indent=2))
        return
    index = SearchIndex.load(args.index) if args.command == "search" else None
    model_id, revision = (index.model_id, index.revision) if index else (args.model, args.revision)
    encoder = ClipEncoder.load(model_id=model_id, revision=revision, device=args.device,
                               batch_size=args.batch_size, local_files_only=args.local_files_only)
    if args.command == "index":
        entries = local_gallery(args.gallery) if args.gallery else dataset_gallery(limit=args.limit, revision=args.dataset_revision)
        index = SearchIndex.build(entries, encoder)
        index.save(args.output)
        output = {"indexed": len(index.ids), "dimensions": index.image_features.shape[1], "output": args.output,
                  "model": model_id, "revision": revision}
    elif args.command == "search":
        features = encoder.text([args.text]) if args.text is not None else encoder.images([open_image(args.image)])
        output = index.search(features, target=args.target, top_k=args.top_k)
    else:
        output = encoder.classify(open_image(args.image), args.labels)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
