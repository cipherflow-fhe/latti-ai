"""Inspect the real ZIP and serve it to verify role materials stay file-only."""

import hashlib
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from urllib.error import HTTPError, URLError
from urllib.request import urlopen
import zipfile


@unittest.skipUnless(os.environ.get('LATTI_SERVICE_DELIVERY_ZIP'), 'Set LATTI_SERVICE_DELIVERY_ZIP to a real candidate')
class ServiceDeliveryPackageTest(unittest.TestCase):
    def test_generic_runtime_and_role_materials(self):
        with zipfile.ZipFile(os.environ['LATTI_SERVICE_DELIVERY_ZIP']) as archive:
            names = archive.namelist()
            prefix = names[0].split('/')[0] + '/'
            files = {n.removeprefix(prefix) for n in names}
            required = {
                'wasm/WASM-0.2.0.zip',
                'image/fhe-service-v2.1.tar.gz',
                'examples/retina/model-owner/model.onnx',
                'examples/retina/model-owner/compile-config.json',
                'examples/retina/model-owner/preprocess.js',
                'examples/retina/model-owner/postprocess.js',
                'examples/retina/data-provider/dataset/risk_factor_5.xlsx',
                'examples/retina/data-provider/dataset/label.csv',
                'examples/retina/index.html',
                'examples/retina/workflow.mjs',
                'web/serve.py',
                'web/batch-workflow.mjs',
            }
            self.assertTrue(required <= files, required - files)
            self.assertFalse(any(n.startswith('retina/') or '/prepared/' in n or '/fixture/' in n for n in files))
            for folder in ['images', 'disk', 'lesion']:
                self.assertEqual(
                    sum(n.startswith('examples/retina/data-provider/dataset/' + folder + '/') for n in files), 10
                )
            with zipfile.ZipFile(io.BytesIO(archive.read(prefix + 'wasm/WASM-0.2.0.zip'))) as wasm:
                self.assertFalse(any('/tasks/' in n for n in wasm.namelist()))
                manifest_name = next(n for n in wasm.namelist() if n.endswith('/dist/manifest.json'))
                manifest = json.loads(wasm.read(manifest_name))
                runtime_prefix = manifest_name.removesuffix('manifest.json')
                for name, spec in manifest['files'].items():
                    data = wasm.read(runtime_prefix + name)
                    self.assertEqual(len(data), int(spec['bytes']))
                    self.assertEqual(hashlib.sha256(data).hexdigest(), spec['sha256'])
            for line in archive.read(prefix + 'SHA256SUMS').decode().splitlines():
                expected, name = line.split('  ', 1)
                self.assertEqual(hashlib.sha256(archive.read(prefix + name)).hexdigest(), expected, name)

    def test_example_scripts_are_served_but_model_and_samples_are_not(self):
        with tempfile.TemporaryDirectory(prefix='latti-delivery-routes-') as temporary:
            root = Path(temporary)
            with zipfile.ZipFile(os.environ['LATTI_SERVICE_DELIVERY_ZIP']) as archive:
                archive.extractall(root)
            package = next(root.iterdir())
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', 0))
                port = sock.getsockname()[1]
            process = subprocess.Popen(
                [
                    sys.executable,
                    str(package / 'web/serve.py'),
                    '--root',
                    str(package),
                    '--cache',
                    str(root / 'cache'),
                    '--port',
                    str(port),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            base = f'http://127.0.0.1:{port}'
            try:
                for _ in range(300):
                    try:
                        with urlopen(base, timeout=1) as response:
                            self.assertIn(b'Retina', response.read())
                        break
                    except URLError:
                        if process.poll() is not None:
                            self.fail('Delivery static server exited')
                        time.sleep(0.1)
                else:
                    self.fail('Delivery static server did not start')
                for path in [
                    '/examples/retina/workflow.mjs',
                    '/examples/retina/model-owner/preprocess.js',
                    '/examples/retina/model-owner/postprocess.js',
                    '/web/batch-workflow.mjs',
                    '/runtime/index.js',
                ]:
                    with urlopen(base + path) as response:
                        self.assertEqual(response.status, 200)
                for path in [
                    '/examples/retina/model-owner/model.onnx',
                    '/examples/retina/data-provider/dataset/risk_factor_5.xlsx',
                    '/examples/retina/data-provider/dataset/label.csv',
                    '/image/fhe-service-v2.1.tar.gz',
                    '/examples/retina/model-owner/',
                    '/data/keys/',
                ]:
                    with self.assertRaises(HTTPError) as error:
                        urlopen(base + path)
                    self.assertEqual(error.exception.code, 404, path)
            finally:
                process.terminate()
                process.wait(timeout=10)


if __name__ == '__main__':
    unittest.main()
