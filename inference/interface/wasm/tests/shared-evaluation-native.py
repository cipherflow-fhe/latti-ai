"""Reject unusable shared evaluation deployments before native FHE evaluation."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

parser = argparse.ArgumentParser()
parser.add_argument('--acceptance', type=Path, required=True)
parser.add_argument('--runner', type=Path, required=True)
parser.add_argument('--report', type=Path, required=True)
args = parser.parse_args()
reference = json.loads((args.acceptance / 'bundle/evaluation_context.json').read_text())
rejected = []
with tempfile.TemporaryDirectory(prefix='latti-evaluation-rejections-') as temporary:
    root = Path(temporary)
    output = root / 'must-not-exist.bin'
    command = [
        str(args.runner),
        '--mode',
        'server_provisioned_runner',
        '--task-dir',
        str(args.acceptance / 'bundle'),
        '--output',
        str(output),
        '--input',
        'unused=must-not-be-read.ct',
    ]

    def reject(name, expected, directory=None):
        result = subprocess.run(
            command + ([] if directory is None else ['--evaluation-directory', str(directory)]),
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode == 0 or expected not in result.stderr or output.exists():
            raise AssertionError((name, result.returncode, result.stdout, result.stderr))
        rejected.append(dict(name=name, error=result.stderr.strip()))

    reject('deployment directory is mandatory', 'requires a deployment directory')
    for field in ['profileId', 'keyIdentity', 'sha256']:
        wrong = dict(reference, **{field: '0' * 64})
        (root / 'manifest.json').write_text(json.dumps(wrong))
        reject('deployment ' + field + ' differs', 'deployment binding differs: ' + field, root)
    (root / 'manifest.json').write_text(json.dumps(reference))
    reject('missing deployed evaluation', 'size differs or file is missing', root)
    (root / 'eval_context.bin').write_bytes(b'0')
    reject('truncated deployed evaluation', 'size differs or file is missing', root)
    # Sparse, same-sized zeros exercise the actual full-file hash path without
    # copying accepted keys or allocating their size on disk.
    with (root / 'eval_context.bin').open('wb') as stream:
        stream.truncate(int(reference['bytes']))
    reject('same-sized corrupt evaluation', 'SHA-256 mismatch', root)
args.report.parent.mkdir(parents=True, exist_ok=True)
args.report.write_text(json.dumps(dict(status='passed', rejected=rejected), indent=2) + '\n')
print(json.dumps(dict(status='passed', rejected=len(rejected))))
