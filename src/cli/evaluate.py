"""Validate, judge, and aggregate frozen visual-generation artifacts."""
from __future__ import annotations
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from eval.aggregate import aggregate_scores, compare_systems
from eval.artifacts import index_generation_inputs, load_generation_records, validate_generation_matrix
from eval.assets import AssetResolver
from eval.hf_dataset import DEFAULT_METADATA_REVISION, DEFAULT_REPO_ID, DEFAULT_REVISION, prepare_all_hf_judge_views
from eval.judgers.mock import MockJudge
from eval.judgers.openai_gpt import AzureOpenAIGPTJudge, OpenAIGPTJudge
from eval.qjudger_bridge import export_official_inputs, import_official_outputs
from eval.qjudger_official import official_command, run_official_qjudger
from eval.runner import run_judging
from src.data.manifest import file_sha256, load_records

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)
    validate = subparsers.add_parser('validate', help='Validate generation completeness and hashes')
    validate.add_argument('--manifest', required=True)
    validate.add_argument('--generations', required=True)
    validate.add_argument('--systems', nargs='+')
    validate.add_argument('--verify-images', action='store_true')
    index = subparsers.add_parser('index', help='Hash and freeze a generator image map')
    index.add_argument('--manifest', required=True)
    index.add_argument('--input', required=True, help='JSONL with sample/system/seed/image_path')
    index.add_argument('--output', required=True)
    index.add_argument('--checkpoint', action='append', default=[], metavar='SYSTEM=SHA256')
    index.add_argument('--config-hash', action='append', default=[], metavar='SYSTEM=SHA256')
    index.add_argument('--code-hash', action='append', default=[], metavar='SYSTEM=SHA256')
    judge = subparsers.add_parser('judge', help='Run resumable GPT or mock judging')
    judge.add_argument('--manifest', required=True)
    judge.add_argument('--generations', required=True)
    judge.add_argument('--output', required=True)
    judge.add_argument('--backend', choices=('azure-gpt', 'gpt', 'mock'), required=True)
    judge.add_argument('--model', help='exact judge model available to your endpoint')
    judge.add_argument('--azure-endpoint')
    judge.add_argument('--azure-api-version', default='2024-10-21')
    judge.add_argument('--asset-root', action='append', default=[])
    judge.add_argument('--allow-mock', action='store_true')
    judge.add_argument('--allow-backend-override', action='store_true')
    judge.add_argument('--max-retries', type=int, default=3)
    judge.add_argument('--workers', type=int, default=1)
    judge.add_argument('--timeout', type=float, default=180.0)
    judge.add_argument('--failure-log', help='O_EXCL JSONL audit of each failed judge attempt')
    judge.add_argument('--first-success-gate', action='store_true')
    export = subparsers.add_parser('export-qjudger', help='Export official Q-Judger input JSONL')
    export.add_argument('--manifest', required=True)
    export.add_argument('--generations', required=True)
    export.add_argument('--output', required=True)
    import_parser = subparsers.add_parser('import-qjudger', help='Import official judged JSONL')
    import_parser.add_argument('--input', required=True)
    import_parser.add_argument('--output', required=True)
    import_parser.add_argument('--manifest', required=True)
    qrun = subparsers.add_parser('run-qjudger', help='Run the pinned official Q-Judger')
    qrun.add_argument('--official-root', required=True)
    qrun.add_argument('--input', required=True)
    qrun.add_argument('--metadata', required=True)
    qrun.add_argument('--model', default='Qwen/Qwen-Image-Bench')
    qrun.add_argument('--python', default=None)
    qrun.add_argument('--max-batch-size', type=int, default=4)
    qrun.add_argument('--num-workers', type=int, default=0, help='Q-Judger workers; 0 means one process per visible GPU')
    qrun.add_argument('--dry-run', action='store_true')
    prepare = subparsers.add_parser('prepare-hf', help='Download Hub test data and build judge-ready manifests')
    prepare.add_argument('--repo-id', default=DEFAULT_REPO_ID)
    prepare.add_argument('--revision', default=DEFAULT_REVISION)
    prepare.add_argument('--metadata-revision', default=DEFAULT_METADATA_REVISION,
                         help='Hub commit containing the benchmark judging metadata')
    prepare.add_argument('--metadata-bundle', help='Optional local metadata override; skips the Hub metadata download')
    prepare.add_argument('--output-root', required=True)
    prepare.add_argument('--cache-dir')
    prepare.add_argument('--split', action='append', default=[])
    prepare.add_argument('--force', action='store_true')
    aggregate = subparsers.add_parser('aggregate', help='Macro aggregate accepted judge results')
    aggregate.add_argument('--results', nargs='+', required=True)
    aggregate.add_argument('--output', required=True)
    aggregate.add_argument('--bootstrap-seed', type=int, default=2026)
    aggregate.add_argument('--bootstrap-samples', type=int, default=10000)
    aggregate.add_argument('--compare', nargs=2, metavar=('LEFT', 'RIGHT'))
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    if args.command == 'index':
        indexed = index_generation_inputs(args.manifest, load_records(args.input), args.output, checkpoint_hashes=_key_values(args.checkpoint), config_hashes=_key_values(args.config_hash), code_hashes=_key_values(args.code_hash))
        print(f'Indexed {len(indexed)} generation artifacts to {args.output}')
        return
    if args.command == 'validate':
        report = validate_generation_matrix(load_records(args.manifest), load_generation_records(args.generations), systems=args.systems, verify_images=args.verify_images)
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        if report['status'] != 'pass':
            raise SystemExit(1)
        return
    if args.command == 'judge':
        if args.backend != 'mock' and (not args.model):
            raise ValueError('--model is required for a real judge')
        if args.timeout <= 0:
            raise ValueError('--timeout must be positive')
        if args.backend == 'mock':
            backend = MockJudge()
        elif args.backend == 'azure-gpt':
            backend = AzureOpenAIGPTJudge(model=args.model, azure_endpoint=args.azure_endpoint, api_version=args.azure_api_version, timeout=args.timeout)
        else:
            backend = OpenAIGPTJudge(model=args.model, timeout=args.timeout)
        report = run_judging(load_records(args.manifest), load_generation_records(args.generations), backend=backend, resolver=AssetResolver(tuple(args.asset_root)), output=args.output, max_retries=args.max_retries, allow_mock=args.allow_mock, allow_backend_override=args.allow_backend_override, workers=args.workers, failure_log=args.failure_log, first_success_gate=args.first_success_gate)
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        if report['failures']:
            raise SystemExit(1)
        return
    if args.command == 'export-qjudger':
        count = export_official_inputs(load_records(args.manifest), load_generation_records(args.generations), args.output)
        print(f'Exported {count} official Q-Judger requests to {args.output}')
        return
    if args.command == 'import-qjudger':
        count = import_official_outputs(args.input, args.output, load_records(args.manifest))
        print(f'Imported {count} Q-Judger results to {args.output}')
        return
    if args.command == 'run-qjudger':
        kwargs = {'official_root': args.official_root, 'input_path': args.input, 'metadata_path': args.metadata, 'model': args.model, 'max_batch_size': args.max_batch_size, 'num_workers': args.num_workers}
        if args.python:
            kwargs['python_executable'] = args.python
        command = official_command(**kwargs)
        print(json.dumps(command, ensure_ascii=False))
        if not args.dry_run:
            run_official_qjudger(**kwargs)
        return
    if args.command == 'prepare-hf':
        reports = prepare_all_hf_judge_views(metadata_bundle=args.metadata_bundle, output_root=args.output_root, splits=args.split, repo_id=args.repo_id, revision=args.revision, metadata_revision=args.metadata_revision, cache_dir=args.cache_dir, force=args.force)
        print(json.dumps(reports, ensure_ascii=False, indent=2, sort_keys=True))
        return
    results = [record for path in args.results for record in load_records(path)]
    report = aggregate_scores(results, bootstrap_seed=args.bootstrap_seed, bootstrap_samples=args.bootstrap_samples)
    report['generated_at_utc'] = datetime.now(timezone.utc).isoformat()
    report['source_results'] = [{'path': str(Path(path).resolve()), 'sha256': file_sha256(path), 'rows': len(load_records(path))} for path in args.results]
    if args.compare:
        report['comparison'] = compare_systems(results, args.compare[0], args.compare[1], bootstrap_seed=args.bootstrap_seed, bootstrap_samples=args.bootstrap_samples)
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(f'Wrote aggregate report to {args.output}')

def _key_values(values: list[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for value in values:
        if '=' not in value:
            raise ValueError(f'Expected SYSTEM=VALUE, received {value!r}')
        (key, item) = value.split('=', 1)
        if not key or not item:
            raise ValueError(f'Expected SYSTEM=VALUE, received {value!r}')
        parsed[key] = item
    return parsed
if __name__ == '__main__':
    main()
