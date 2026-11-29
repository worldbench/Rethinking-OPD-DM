"""Download released resources and prepare portable training inputs."""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

from src.data.public_hf import PublicRouteDataset, ROUTES, prepare_training_data

MODEL_REPO = "WeiChow/Rethink-Model"
MODEL_REVISION = "af3d86a311fc4ba9162d7cf082683c7d8243f50e"


def model_registry() -> dict[str, dict]:
    return json.loads((Path(__file__).parents[1] / "resources/model_registry.json").read_text())


def extract_models(archive: str | Path, output: str | Path) -> Path:
    output = Path(output).expanduser().resolve()
    with zipfile.ZipFile(archive) as handle:
        entries = handle.infolist()
        for entry in entries:
            path = Path(entry.filename)
            destination = (output / path).resolve()
            if path.is_absolute() or output not in destination.parents or (entry.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"Unsafe archive member: {entry.filename}")
            if destination.exists() and not entry.is_dir():
                raise FileExistsError(f"Refusing to overwrite an existing model file: {destination}")
        output.mkdir(parents=True, exist_ok=True)
        handle.extractall(output)
    return output


def download_models(
    output: str | Path,
    *,
    repo_id: str = MODEL_REPO,
    revision: str = MODEL_REVISION,
    models: tuple[str, ...] = (),
) -> Path:
    """Download all 78 checkpoint bundles or selected model aliases from Hugging Face."""
    from huggingface_hub import snapshot_download

    output_dir = Path(output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    allow_patterns: list[str] | None = None
    if models:
        registry = model_registry()
        unknown = [name for name in models if name not in registry]
        if unknown:
            raise ValueError(f"Unknown model aliases: {unknown}")
        allow_patterns = ["MODEL_INDEX.json", "README.md"]
        for name in models:
            rel_path = str(registry[name]["path"]).rstrip("/")
            allow_patterns.append(f"{rel_path}/**")
    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=output_dir,
        allow_patterns=allow_patterns,
    )
    return output_dir


def prepare_conditions(dataset_root: str | Path, output_root: str | Path, route: str) -> Path:
    from src.teacher.images import decode_release_image

    dataset = PublicRouteDataset(Path(dataset_root) / route.lower(), route)
    output_root = Path(output_root).expanduser().resolve()
    path = output_root / f"{route.lower()}.jsonl"
    if path.exists():
        raise FileExistsError(path)
    output_root.mkdir(parents=True, exist_ok=True)
    columns = ("sample_id", "route", "split", "input_mode", "prompt", "subtask", "source_image", "reference_images", "reference_roles")
    with path.open("x") as stream:
        for position, row in enumerate(dataset.records(columns=columns), 1):
            assets = output_root / "assets" / route.lower()
            assets.mkdir(parents=True, exist_ok=True)
            source = row.get("source_image")
            if source is not None:
                image = assets / f"{position:04d}_source.png"
                decode_release_image(source).save(image)
                row["source_image"] = str(image)
            references = []
            for index, value in enumerate(row.get("reference_images") or [], 1):
                image = assets / f"{position:04d}_reference_{index}.png"
                decode_release_image(value).save(image)
                references.append(str(image))
            row["reference_images"] = references
            row.update(
                schema_version=1,
                generation_seeds=[2026],
                attributes=[],
                preservation=[],
                target_image=None,
                source_identity=None,
                reference_identities=[],
                edit_scope="none" if route.startswith("T2I") else "global",
                metadata={},
            )
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    models = sub.add_parser("models", help="download checkpoint bundles from WeiChow/Rethink-Model (or extract a local ZIP)")
    models.add_argument("--output", required=True)
    models.add_argument("--repo-id", default=MODEL_REPO, help="Hugging Face model repository ID")
    models.add_argument("--revision", default=MODEL_REVISION, help="Pinned model repository commit SHA")
    models.add_argument("--model", action="append", default=[], help="Optional friendly alias to download selectively (repeatable)")
    models.add_argument("--archive", help="Optional local ZIP archive to extract instead of downloading from HF")
    data = sub.add_parser("train-data", help="prepare public Parquet route descriptors")
    data.add_argument("--output", required=True)
    data.add_argument("--source-dir", help="use local released Parquet files")
    data.add_argument("--route", action="append", choices=ROUTES)
    conditions = sub.add_parser("conditions", help="materialize input images for edit RL")
    conditions.add_argument("--dataset-root", required=True)
    conditions.add_argument("--output", required=True)
    conditions.add_argument("--route", required=True, choices=ROUTES)
    bases = sub.add_parser("bases", help="download both pinned original backbone snapshots")
    bases.add_argument("--output", required=True)
    sub.add_parser("list-models", help="list friendly checkpoint names")
    args = parser.parse_args()
    if args.command == "list-models":
        print("\n".join(model_registry()))
    elif args.command == "models":
        if args.archive is not None:
            print(extract_models(args.archive, args.output))
        else:
            print(
                download_models(
                    args.output,
                    repo_id=args.repo_id,
                    revision=args.revision,
                    models=tuple(args.model or ()),
                )
            )
    elif args.command == "bases":
        from huggingface_hub import snapshot_download

        root = Path(args.output).expanduser().resolve()
        backbones = {spec["backbone"]: spec["base_model"] for spec in model_registry().values()}
        for name, spec in backbones.items():
            print(snapshot_download(repo_id=spec["repo_id"], revision=spec["revision"], local_dir=root / name))
    elif args.command == "train-data":
        print(
            json.dumps(
                prepare_training_data(args.output, source_dir=args.source_dir, routes=tuple(args.route or ROUTES)),
                indent=2,
            )
        )
    else:
        print(prepare_conditions(args.dataset_root, args.output, args.route))


if __name__ == "__main__":
    main()
