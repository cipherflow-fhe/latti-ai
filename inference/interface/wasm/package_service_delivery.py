#!/usr/bin/env python3
"""Package only the live browser/client, raw task materials and offline FHE image."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parent


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _digest(stream)


def _digest(stream):
    sha = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1048576), b''):
        sha.update(chunk)
    return sha.hexdigest()


def provenance(repo):
    def run(*args):
        return subprocess.check_output(['git', '-C', str(repo), *args])

    untracked = run('ls-files', '--others', '--exclude-standard', '-z').decode().split('\0')
    changes = {name: digest(repo / name) for name in untracked if name and (repo / name).is_file()}
    delta = run('diff', 'HEAD', '--binary')
    return dict(
        branch=run('branch', '--show-current').decode().strip(),
        commit=run('rev-parse', 'HEAD').decode().strip(),
        dirty=bool(delta or changes),
        trackedDiffSHA256=hashlib.sha256(delta).hexdigest(),
        untrackedSHA256=changes,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--image-tag', required=True)
    parser.add_argument('--client-repo', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--name', default='retina-wasm-fhe-v2.1-20261201')
    parser.add_argument(
        '--raw', type=Path, default=Path('/LattiAI-Task-Resources/retina_degree8_02/task/client/demo_10/dataset')
    )
    parser.add_argument('--model', type=Path, default=ROOT.parents[2] / 'runs/retina/model/epoch041.onnx')
    args = parser.parse_args()
    if Path(args.name).name != args.name:
        raise ValueError('Invalid delivery name')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    base = output / args.name
    base.mkdir(exist_ok=False)
    runtime_manifest = json.loads((ROOT / 'dist/manifest.json').read_text())
    # The runtime is task-independent. Business scripts belong to the example.
    files = {
        name: spec
        for name, spec in runtime_manifest['files'].items()
        if name != 'example.html' and not name.startswith('tasks/')
    }
    runtime_manifest['files'] = files
    wasm = base / 'wasm/WASM-0.2.0.zip'
    wasm.parent.mkdir()
    with zipfile.ZipFile(wasm, 'x', zipfile.ZIP_DEFLATED, compresslevel=6) as zipped:
        for name, spec in files.items():
            source = ROOT / 'dist' / name
            if source.stat().st_size != int(spec['bytes']) or digest(source) != spec['sha256']:
                raise ValueError('WASM file hash mismatch: ' + name)
            zipped.write(source, 'latti-client-wasm-0.2.0/dist/' + name)
        zipped.writestr('latti-client-wasm-0.2.0/dist/manifest.json', json.dumps(runtime_manifest, indent=2) + '\n')
        zipped.write(ROOT.parents[2] / 'LICENSE', 'latti-client-wasm-0.2.0/LICENSE')

    def copy(source, relative):
        target = base / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    copy(args.image, 'image/fhe-service-v2.1.tar.gz')
    example = 'examples/retina/'
    copy(args.model, example + 'model-owner/model.onnx')
    for folder in ['images', 'disk', 'lesion']:
        for source in sorted((args.raw / folder).iterdir()):
            if source.is_file() and source.suffix.lower() in ('.png', '.jpg', '.jpeg'):
                copy(source, example + 'data-provider/dataset/' + folder + '/' + source.name)
    for name in ['risk_factor_5.xlsx', 'label.csv']:
        copy(args.raw / name, example + 'data-provider/dataset/' + name)
    copy(ROOT.parents[2] / 'training/config/storage_aware_config.json', example + 'model-owner/compile-config.json')
    for name in ['preprocess', 'postprocess']:
        copy(ROOT / 'src/tasks/retina' / ('raw-' + name + '.js'), example + 'model-owner/' + name + '.js')
    for name in ['index.html', 'workflow.mjs']:
        copy(ROOT / 'delivery/service' / name, example + name)
    copy(ROOT / 'delivery/service/serve.py', 'web/serve.py')
    copy(ROOT / 'delivery/batch-workflow.mjs', 'web/batch-workflow.mjs')
    copy(ROOT / 'delivery/service/start.sh', 'start.sh')
    (base / 'start.sh').chmod(0o755)
    copy(ROOT.parents[2] / 'LICENSE', 'LICENSE')
    image = json.loads(subprocess.check_output(['docker', 'image', 'inspect', args.image_tag]))[0]
    manifest = dict(
        schema='latti-ai.live-service-delivery.v1',
        version='2.1',
        imageTag=args.image_tag,
        imageId=image['Id'],
        wasmBuild=runtime_manifest['build'],
        ratio='0.9',
        count=10,
        inputMode='client_ciphertext',
        parameterLoadingMode='runtime_lazy',
        sources={'lattiAI': provenance(ROOT.parents[2]), 'lattiClient': provenance(args.client_repo.resolve())},
        repositories=runtime_manifest['repositories'],
    )
    (base / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    copy(ROOT / 'delivery/service/README.md', 'README.md')
    sources = sorted(p for p in base.rglob('*') if p.is_file())
    (base / 'SHA256SUMS').write_text(''.join(digest(p) + '  ' + p.relative_to(base).as_posix() + '\n' for p in sources))
    archive = output / (args.name + '.zip')
    with zipfile.ZipFile(archive, 'x', allowZip64=True) as zipped:
        for source in sorted(p for p in base.rglob('*') if p.is_file()):
            zipped.write(
                source,
                source.relative_to(output),
                compress_type=zipfile.ZIP_STORED if source.suffix in ('.zip', '.gz') else zipfile.ZIP_DEFLATED,
            )
    (output / (archive.name + '.sha256')).write_text(digest(archive) + '  ' + archive.name + '\n')
    print(archive)


if __name__ == '__main__':
    main()
