#!/usr/bin/env python3
"""Serve only delivery static assets. No upload or inference endpoint."""

import argparse
import hashlib
import json
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
import shutil
import zipfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()
    root, cache = args.root.resolve(), args.cache.resolve()
    archive = root / 'wasm/WASM-0.2.0.zip'
    cache.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zipped:
        manifest_path = next(n for n in zipped.namelist() if n.endswith('/dist/manifest.json'))
        prefix = manifest_path.removesuffix('manifest.json')
        manifest = json.loads(zipped.read(manifest_path))
        for name, metadata in manifest['files'].items():
            relative = Path(name)
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('Invalid WASM path')
            dest = cache / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with zipped.open(prefix + name) as source, dest.open('wb') as output:
                for data in iter(lambda: source.read(1048576), b''):
                    output.write(data)
                    digest.update(data)
            if dest.stat().st_size != int(metadata['bytes']) or digest.hexdigest() != metadata['sha256']:
                raise ValueError('WASM integrity mismatch: ' + name)
        (cache / 'manifest.json').write_text(json.dumps(manifest))

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(root), **kwargs)

        def translate_path(self, path):
            clean = path.split('?', 1)[0]
            if clean.startswith('/runtime/'):
                dest = (cache / clean.removeprefix('/runtime/')).resolve()
                return str(dest if dest.is_relative_to(cache) else root / '.missing')
            if clean == '/':
                return str(root / 'examples/retina/index.html')
            dest = Path(super().translate_path(path)).resolve()
            # Data and image archives are read only through explicit user file
            # handles; never expose keys or service mounts over this server.
            example = root / 'examples/retina'
            public = {
                root / 'web/batch-workflow.mjs',
                root / 'manifest.json',
                example / 'index.html',
                example / 'workflow.mjs',
                example / 'model-owner/preprocess.js',
                example / 'model-owner/postprocess.js',
            }
            if dest in public:
                return str(dest)
            return str(root / '.missing')

        def list_directory(self, path):
            self.send_error(404)
            return None

        def end_headers(self):
            self.send_header('Cache-Control', 'no-store')
            super().end_headers()

    print(f'Delivery page ready on :{args.port}', flush=True)
    ThreadingHTTPServer(('0.0.0.0', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
