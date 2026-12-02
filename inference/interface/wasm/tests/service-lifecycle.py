"""Real service cancellation/failure/retry must release the task process and GPU.

Uses accepted public runner/ciphertexts solely as regression fixtures. The main
browser acceptance must separately generate and transmit its own materials.
"""

import argparse
import io
import json
import os
import pathlib
import shutil
import subprocess
import time
import urllib.request
import uuid
import zipfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--service-data', type=pathlib.Path, required=True)
parser.add_argument('--acceptance', type=pathlib.Path, required=True)
parser.add_argument('--api', default='http://127.0.0.1:58996')
parser.add_argument('--container', default='latti-fhe-v21')
args = parser.parse_args()
base, report, api = args.service_data, args.acceptance, args.api
accepted = json.loads((report / 'acceptance.json').read_text())
source = base / 'tasks' / accepted['taskId']


def request(path, body=None):
    req = urllib.request.Request(
        api + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers={'Content-Type': 'application/json'},
    )
    return json.load(urllib.request.urlopen(req, timeout=30))


def gpu():
    return int(
        subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'])
        .decode()
        .strip()
        .splitlines()[0]
    )


def wait(task, predicate, timeout=300):
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        value = request('/api/v1/tasks/' + task)
        if predicate(value):
            return value
        time.sleep(0.2)
    raise AssertionError(('timeout', task, value))


def idle_gpu(baseline):
    for i in range(100):
        current = gpu()
        if current <= baseline + 256:
            return current
        time.sleep(0.1)
    raise AssertionError(('GPU not released', baseline, current))


def settled_processes():
    for i in range(100):
        lines = (
            subprocess.check_output(['docker', 'top', args.container, '-eo', 'pid,comm,rss,args'])
            .decode()
            .splitlines()[1:]
        )
        if not any('spawn_main' in line for line in lines):
            processes = [
                dict(pid=int(v[0]), command=v[1], rssKiB=int(v[2]), args=v[3])
                for v in (line.split(None, 3) for line in lines)
            ]
            return dict(processes=processes, totalRSSMiB=sum(v['rssKiB'] for v in processes) / 1024)
        time.sleep(0.1)
    raise AssertionError('Task subprocess did not exit')


records = []
baseline = gpu()
process_baseline = settled_processes()
for mode in ['cancel', 'failure', 'rerun']:
    task = 'regression-' + mode + '-' + uuid.uuid4().hex
    target = base / 'tasks' / task
    target.mkdir()
    shutil.copytree(source / 'runner', target / 'runner', copy_function=os.link)
    with (
        zipfile.ZipFile(source / 'input.zip') as z,
        zipfile.ZipFile(target / 'input.zip', 'w', compression=zipfile.ZIP_STORED) as out,
    ):
        names = z.namelist()
        case = names[0].split('__')[0]
        for name in names:
            if name.split('__')[0] == case:
                out.writestr(name, b'bad-ciphertext' if mode == 'failure' else z.read(name))
    created = request(
        '/api/v1/tasks',
        {
            'task_id': task,
            'user_id': 'delivery',
            'model_id': 'retina-split09-regression',
            'deployment_mode': 'server_provisioned_runner',
            'cancel_on_disconnect': False,
        },
    )
    assert created['total_cases'] == 1, created
    start = time.monotonic()
    cancel_request = None
    if mode == 'cancel':
        running = wait(task, lambda t: any(c['status'] == 'running' and c['progress'] > 0 for c in t['cases']))
        cancel_request = request('/api/v1/tasks/' + task + '/cancel', {})
    done = wait(task, lambda t: t['status'] in ['completed', 'cancelled', 'failed'])
    expected = {'cancel': 'cancelled', 'failure': 'failed', 'rerun': 'completed'}[mode]
    assert done['status'] == expected, done
    if mode == 'rerun':
        wait_start = time.monotonic()
        while not request('/api/v1/tasks/' + task + '/results')['download_url']:
            assert time.monotonic() - wait_start < 10
            time.sleep(0.1)
        with urllib.request.urlopen(api + '/api/v1/tasks/' + task + '/results/download') as stream:
            payload = stream.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            assert archive.namelist() == [case + '.result.bin']
            assert (
                archive.read(archive.namelist()[0])
                == (base / 'results' / accepted['taskId'] / 'parts' / (case + '.result.bin')).read_bytes()
            ), 'Repeat ciphertext differs'
    cleaned = settled_processes()
    after = idle_gpu(baseline)
    assert cleaned['totalRSSMiB'] < process_baseline['totalRSSMiB'] + 512, (process_baseline, cleaned)
    records.append(
        dict(
            mode=mode,
            task_id=task,
            status=done['status'],
            cases=done['cases'],
            elapsedSeconds=time.monotonic() - start,
            gpuBaselineMiB=baseline,
            gpuAfterMiB=after,
            cancelRequest=cancel_request,
            processBaseline=process_baseline,
            afterCleanup=cleaned,
        )
    )
    (report / 'native-regression.json').write_text(json.dumps(dict(status='running', records=records), indent=2))
    print(mode, expected, after, flush=True)
(report / 'native-regression.json').write_text(json.dumps(dict(status='passed', records=records), indent=2))
subprocess.run(
    ['docker', 'logs', args.container],
    stdout=(report / 'container-with-regression.log').open('w'),
    stderr=subprocess.STDOUT,
    check=True,
)
