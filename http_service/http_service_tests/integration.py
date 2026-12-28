"""Exercise a running MyLight service using local maps and the SUMO Agent fixtures.

From Unicorn-main run
    .venv/bin/python http_service/http_service_tests/integration.py --replay --output /tmp/mylight.json
    .venv/bin/python http_service/http_service_tests/integration.py --cases grid_network_4_4 --algorithms unicorn --expect-incompatible

By default the 12-movement, 5-phase checkpoint runs on 5x5 and campus.
On the other maps the three rules run first, followed by a separate Unicorn
request that must fail with scene_incompatible. Passing --algorithms overrides
that matrix. No server-provided config is executed. Large result archives and
replay traces live in a temporary folder.
"""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from uuid import uuid4
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import requests


ROOT = Path(__file__).resolve().parents[2]
CASES = ['grid_network_4_4', 'grid_network_5_5', 'shenzhen_network_29', 'shenzhen_network_55', 'campus']
ALGORITHMS = ['fixed_time', 'max_pressure', 'greedy', 'unicorn']
INCOMPATIBLE = {'grid_network_4_4', 'shenzhen_network_29', 'shenzhen_network_55'}
SEEDS = [42]
NAMES = {'network': 'network.net.xml', 'routes': 'traffic.rou.xml', 'stops': 'stops.add.xml'}
MAX_BYTES = 1024 ** 3


def inputs(case, directory):
    if case == 'campus':
        # Same network and demand pair as SUMO-Agent/tests/campus_inputs.py.
        base = ROOT.parent / '项目联动/SUMO-Agent/tests/results/branch-matrix'
        return {'network': base / 'gen/ng-place_area-full.net.xml',
                'routes': base / 'campSeed/tg-random-full.rou.xml'}
    base = ROOT / 'maps' / case
    if case.startswith('shenzhen'):
        routes = base / (case + '.rou.xml')
        if case.endswith('55'):
            # The HTTP contract takes one demand file. Combine the four files
            # listed by the original .sumocfg on the test client only.
            source = ET.parse(base / (case + '.sumocfg')).find('input/route-files')
            root, demand = ET.Element('routes'), []
            for filename in source.get('value').split(','):
                for item in ET.parse(base / filename).getroot():
                    if item.tag in ('trip', 'vehicle', 'flow'):
                        demand.append(item)
                    else:
                        root.append(item)
            root.extend(sorted(demand, key=lambda el: float(el.get('depart', el.get('begin')))))
            routes = directory / (case + '.rou.xml')
            ET.ElementTree(root).write(routes, encoding='utf-8', xml_declaration=True)
        return {'network': base / 'osm.net.xml', 'routes': routes,
                'stops': base / 'osm_stops.add.xml'}
    return {'network': base / (case + '.net.xml'), 'routes': base / (case + '.rou.xml')}


def check(condition, detail):
    if not condition:
        raise AssertionError(detail)


def request(http, url, method='GET', **kwargs):
    with http.request(method, url, timeout=120, allow_redirects=False, **kwargs) as response:
        check(response.status_code == (202 if method == 'POST' else 200),
              f'{method} {url} returned HTTP {response.status_code}')
        return response.json()


def catalog(http, url, selected):
    algorithms = request(http, url + '/algorithms')['algorithms']
    ids = set()
    enabled = set()
    for item in algorithms:
        key = item['id']
        check(set(item) == {'id', 'name', 'kind', 'enabled'}, 'unexpected public algorithm fields')
        check(re.fullmatch(r'[a-z][a-z0-9_]{0,47}', key) and key not in ids | {'all', 'recommend'}, key)
        check(re.fullmatch(r'[\w .()+（）-]{1,60}', item['name']), item['name'])
        check(item['kind'] in ('rule', 'rl') and type(item['enabled']) is bool, key)
        ids.add(key)
        if item['enabled']:
            enabled.add(key)
    check(len(enabled) >= 2 and set(selected) <= enabled, f'Enabled algorithms: {sorted(enabled)}')


def wait(http, url, algorithms, expect_incompatible):
    counts = dict.fromkeys(algorithms, 0)
    cursor = 0
    previous = 'queued'
    deadline = time.monotonic() + 7200
    while time.monotonic() < deadline:
        status = request(http, url)
        state = status['status']
        check(state in ('queued', 'running', 'succeeded', 'failed')
              and not (previous == 'running' and state == 'queued'), status)
        previous = state
        batch = request(http, f'{url}/events?after={cursor}')
        for event in batch['events']:
            check(type(event['seq']) is int and event['seq'] > cursor, 'unordered events')
            cursor = event['seq']
            message = event['message']
            check(re.fullmatch(r'[\w ，。；、：%（）()·+.-]{1,140}', message)
                  and re.search(r'[\u4e00-\u9fff]', message)
                  and not re.search('token|password|secret|bearer|api_key|traceback', message, re.I),
                  f'unsafe public message at seq {cursor}')
            key = event.get('algorithm_id')
            check(key is None or key in counts, key)
            if event['kind'] == 'seed_completed':
                n = counts[key]
                check(n < len(SEEDS) and event['seed'] == SEEDS[n]
                      and type(event['completed']) is int and event['completed'] == n + 1
                      and event['total'] == len(SEEDS), event)
                counts[key] += 1
            elif 'completed' in event:
                check(event['completed'] == counts[key] and event['total'] == len(SEEDS), event)
        check(batch['next_seq'] == cursor, batch['next_seq'])
        if state in ('succeeded', 'failed'):
            empty = request(http, f'{url}/events?after={cursor}')
            check(empty['events'] == [] and empty['next_seq'] == cursor, 'unstable final cursor')
            if expect_incompatible:
                check(state == 'failed' and status.get('code') == 'scene_incompatible', status)
            else:
                check(state == 'succeeded' and set(counts.values()) == {len(SEEDS)}, (status, counts))
            return dict(status=state, code=status.get('code'), completed=counts, last_seq=cursor)
        time.sleep(1)
    raise TimeoutError(url)


def download(http, url, path):
    with http.get(url, stream=True, timeout=120, allow_redirects=False) as response, path.open('wb') as out:
        check(response.status_code == 200, response.status_code)
        check(response.headers['Content-Type'].split(';')[0] == 'application/zip', 'expected ZIP')
        for chunk in response.iter_content(1024 ** 2):
            check(out.tell() + len(chunk) <= MAX_BYTES, 'download exceeds 1 GiB')
            out.write(chunk)


def equal(actual, expected, label):
    if expected is None:
        check(actual is None, (label, actual, expected))
    else:
        check(type(actual) in (float, int) and math.isfinite(actual) and actual >= 0
              and math.isclose(actual, expected, abs_tol=1e-9), (label, actual, expected))


def read_csv(archive, filename):
    with archive.open(filename) as raw, io.TextIOWrapper(raw, encoding='utf-8-sig') as text:
        groups = [[] for _ in SEEDS]
        rows = csv.DictReader(text)
        check(rows.fieldnames and 'episode' in rows.fieldnames, filename)
        for row in rows:
            index = int(row['episode'])
            check(0 <= index < len(SEEDS), (filename, index))
            groups[index].append(row)
        return groups


def verify_metrics(archive, key, args):
    report = json.loads(archive.read(f'{key}/metrics.json'))
    episodes = report['episodes']
    check([e['seed'] for e in episodes] == SEEDS, f'{key}: wrong seed order')
    traffic = read_csv(archive, f'{key}/traffic.csv')
    trips = read_csv(archive, f'{key}/trip.csv')
    duration = args.end - args.begin
    for index, episode in enumerate(episodes):
        rows = traffic[index]
        finished = [r for r in trips[index] if float(r['arrival_sec']) >= 0]
        trips[index] = finished
        count = len(finished)
        check(type(episode['completed_vehicles']) is int and episode['completed_vehicles'] == count
              and len({r['id'] for r in finished}) == count, (key, index, count))
        check([float(r['time_sec']) for r in rows] == list(range(args.begin + 1, args.end + 1)),
              f'{key} episode {index}: incomplete traffic series')
        arrivals = Counter(float(r['arrival_sec']) for r in finished)
        check(sum(int(r['number_arrived_car']) for r in rows) == count
              and all(int(row['number_arrived_car']) == arrivals[t] for t, row in enumerate(rows)),
              f'{key} episode {index}: per-step arrivals disagree')
        queues = [float(row['AQL']) for row in rows if row.get('AQL')]
        expected = {
            'simulation_seconds': duration, 'Trip Completion Rate': count / duration,
            'ATT': statistics.fmean(float(r['duration_sec']) for r in finished) if count else 0,
            'AWT': statistics.fmean(float(r['wait_sec']) for r in finished) if count else None,
            'AQL': statistics.fmean(queues) if queues else None,
            'Speed': statistics.fmean(float(r['avg_speed_mps']) for r in rows),
            'Intersection Delay': statistics.fmean(float(r['avg_wait_sec']) for r in rows),
            'Trip Delay': statistics.fmean(float(r['time_loss_sec']) for r in finished) if count else None,
        }
        for field, value in expected.items():
            equal(episode[field], value, (key, index, field))
    for field in ('ATT', 'AWT', 'AQL', 'Trip Completion Rate'):
        valid = [e[field] for e in episodes if e[field] is not None
                 and (field not in ('ATT', 'AWT') or e['completed_vehicles'])]
        aggregate = report['aggregate'][field]
        check(aggregate['valid_episodes'] == len(valid), (key, field))
        equal(aggregate['mean'], statistics.fmean(valid) if valid else None, (key, field, 'mean'))
        equal(aggregate['std'], statistics.pstdev(valid) if valid else None, (key, field, 'std'))
    return episodes[0], traffic[0], trips[0]


def verify_tls(data, lights, args):
    root = ET.fromstring(data)
    check(root.tag == 'additional', root.tag)
    local = ET.Element('additional')
    states = {}
    for logic in root:
        key = logic.get('id')
        check(logic.tag == 'tlLogic' and key in lights and key not in states
              and logic.get('type') == 'static' and float(logic.attrib['offset']) == 0, key)
        width, programs = lights[key]
        program = 'mylight_replay'
        while program in programs:
            program += '_'
        clean = ET.SubElement(local, 'tlLogic', id=key, programID=program,
                              type='static', offset=str(args.begin))
        states[key] = []
        for phase in logic:
            duration = float(phase.attrib['duration'])
            state = phase.attrib['state']
            check(phase.tag == 'phase' and len(state) == width and re.fullmatch('[rRyYgGuosOw]+', state)
                  and duration.is_integer() and 0 < duration <= args.end - args.begin - len(states[key]),
                  (key, state, duration))
            states[key].extend([state] * int(duration))
            ET.SubElement(clean, 'phase', duration=str(duration), state=state)
        check(len(states[key]) == args.end - args.begin, f'incomplete TLS timeline for {key}')
    check(states and states.keys() == lights.keys(), 'missing TLS controllers')
    return local, states


def replay(work, files, local, states, traffic, trips, args, version):
    # Mirror SUMO Agent's config and clean program IDs. Record all active signals
    # at the end of each SUMO step, including the final step before shutdown.
    binary = os.getenv('SUMO_BINARY', 'sumo')
    actual = subprocess.check_output([binary, '--version'], text=True).splitlines()[0]
    check(actual.split()[-1] == version, (actual, version))
    ET.ElementTree(local).write(work / 'local.add.xml', encoding='utf-8')
    recorder = ET.Element('additional')
    ET.SubElement(recorder, 'timedEvent', type='SaveTLSStates', dest='states.xml')
    ET.ElementTree(recorder).write(work / 'record.add.xml', encoding='utf-8')
    cfg = ET.Element('configuration')
    source = ET.SubElement(cfg, 'input')
    ET.SubElement(source, 'net-file', value=files['network'].name)
    ET.SubElement(source, 'route-files', value=files['routes'].name)
    extras = [files['stops'].name] if 'stops' in files else []
    ET.SubElement(source, 'additional-files', value=','.join(extras + ['local.add.xml', 'record.add.xml']))
    window = ET.SubElement(cfg, 'time')
    ET.SubElement(window, 'begin', value=str(args.begin))
    ET.SubElement(window, 'end', value=str(args.end))
    ET.SubElement(ET.SubElement(cfg, 'random_number'), 'seed', value=str(SEEDS[0]))
    ET.ElementTree(cfg).write(work / 'local.sumocfg', encoding='utf-8')
    subprocess.run([binary, '-c', 'local.sumocfg', '--no-step-log', '--no-warnings',
                    '--tripinfo-output', 'trips.xml', '--summary-output', 'summary.xml'],
                   cwd=work, timeout=7200, check=True)
    seen = Counter()
    for _, element in ET.iterparse(work / 'states.xml'):
        if element.tag == 'tlsState':
            key = element.attrib['id']
            t = seen[key]
            check(float(element.attrib['time']) == args.begin + t
                  and element.attrib['state'] == states[key][t], (key, t, element.attrib))
            seen[key] += 1
        element.clear()
    check(seen == {key: len(values) for key, values in states.items()}, 'missing replay states')
    arrived = 0
    for t, (row, step) in enumerate(zip(traffic, ET.parse(work / 'summary.xml').findall('step'), strict=True)):
        arrived += int(row['number_arrived_car'])
        check(float(step.get('time')) == args.begin + t and int(step.get('arrived')) == arrived,
              f'arrival mismatch at {args.begin + t}')
    actual_trips = ET.parse(work / 'trips.xml').findall('tripinfo')
    by_id = {r['id']: r for r in trips}
    check(len(actual_trips) == len(by_id), 'completed vehicle count differs')
    for vehicle in actual_trips:
        row = by_id.pop(vehicle.get('id'))
        for source, field in [('arrival', 'arrival_sec'), ('duration', 'duration_sec'),
                              ('waitingTime', 'wait_sec'), ('timeLoss', 'time_loss_sec')]:
            value = float(vehicle.get(source)) - (args.begin if source == 'arrival' else 0)
            equal(value, float(row[field]), (row['id'], field))
    return {'states_checked': sum(seen.values()), 'trips_checked': len(actual_trips)}


def verify_zip(archive, work, paths, job, args):
    expected = {'manifest.json', *('scenario/' + NAMES[k] for k in paths)}
    for key in args.algorithms:
        expected.update(f'{key}/{name}' for name in ('metrics.json', 'trip.csv', 'traffic.csv'))
        expected.update(f'{key}/seed_{SEEDS[0]}/{key}.{ext}' for ext in ('tls.add.xml', 'sumocfg'))
    entries = archive.infolist()
    check(len(entries) == len(expected) and set(archive.namelist()) == expected, 'unexpected ZIP entries')
    check(sum(e.file_size for e in entries) <= MAX_BYTES and all(e.file_size > 0 for e in entries)
          and all(e.file_size <= 4 * 1024 ** 2 for e in entries if e.filename.endswith('.json')),
          'invalid ZIP file sizes')
    manifest = json.loads(archive.read('manifest.json'))
    for key, value in dict(job_id=job, algorithms=args.algorithms, begin=args.begin,
                           end=args.end, replay_seed=SEEDS[0]).items():
        check(manifest[key] == value and type(manifest[key]) is type(value), (key, manifest[key]))
    version = manifest['sumo_version']
    check(re.fullmatch(r'[\w .()+-]{1,80}', version), version)
    elapsed = manifest.get('elapsed_seconds', {})
    check(elapsed.keys() <= set(args.algorithms) and all(
        type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in elapsed.values()), elapsed)
    files = {}
    hashes = {}
    for role, path in paths.items():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        check(hashlib.sha256(archive.read('scenario/' + NAMES[role])).hexdigest() == digest, role)
        hashes[role] = digest
        files[role] = work / NAMES[role]
        if args.replay:
            shutil.copyfile(path, files[role])
    lights = {}
    for logic in ET.parse(paths['network']).findall('tlLogic'):
        width = len(logic.find('phase').attrib['state'])
        lights.setdefault(logic.get('id'), (width, set()))[1].add(logic.get('programID'))
    if args.replay:
        sys.path.insert(0, str(ROOT))
        from http_service.service_env import prepare_network
        files['network'] = prepare_network(files['network'], work / 'compatible.net.xml')
    results = {}
    for key in args.algorithms:
        first, traffic, trips = verify_metrics(archive, key, args)
        prefix = f'{key}/seed_{SEEDS[0]}/{key}'
        config = ET.fromstring(archive.read(prefix + '.sumocfg'))
        check(config.tag == 'configuration' and config.find('random_number/seed').get('value') == '42', prefix)
        local, states = verify_tls(archive.read(prefix + '.tls.add.xml'), lights, args)
        results[key] = {f'seed_{SEEDS[0]}': first, 'phases': sum(len(logic) for logic in local)}
        if args.replay:
            results[key]['replay'] = replay(work, files, local, states, traffic, trips, args, version)
    return dict(sumo_version=version, elapsed_seconds=elapsed, sha256=hashes,
                replay_network=files['network'].name if args.replay else None,
                lights=len(lights), algorithms=results)


def evaluate(http, url, args, case, result):
    with TemporaryDirectory(prefix='mylight-scene-') as folder:
        submit_scene(http, url, args, case, result, inputs(case, Path(folder)))


def submit_scene(http, url, args, case, result, paths):
    result['requested_algorithms'] = args.algorithms
    upload = {k: (NAMES[k], path.read_bytes(), 'application/xml') for k, path in paths.items()}
    spec = dict(scene_mode='external', algorithms=args.algorithms, seeds=SEEDS, begin=args.begin,
                end=args.end, replay_seed=SEEDS[0], export_tls=True)
    post = dict(files=upload, data={'parameters': json.dumps(spec)}, headers={'Idempotency-Key': uuid4().hex})
    receipt = request(http, url, 'POST', **post)
    job = receipt['job_id']
    check(re.fullmatch(r'[a-zA-Z0-9_-]{1,96}', job) and receipt['status'] == 'queued', receipt)
    result['job_id'] = job
    print(f'{case} {job}', file=sys.stderr, flush=True)
    path = f'{url}/{job}'
    try:
        check(request(http, url, 'POST', **post)['job_id'] == job, 'idempotency failure')
        result.update(wait(http, path, args.algorithms, args.expect_incompatible))
    except BaseException:
        http.delete(path, timeout=10, allow_redirects=False)
        raise
    if not args.expect_incompatible:
        with TemporaryDirectory(prefix='mylight-integration-') as folder:
            work = Path(folder)
            download(http, path + '/results', work / 'results.zip')
            with ZipFile(work / 'results.zip') as archive:
                result.update(verify_zip(archive, work, paths, job, args))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--url', default='http://127.0.0.1:8800')
    parser.add_argument('--cases', nargs='+', choices=CASES, default=CASES)
    parser.add_argument('--algorithms', nargs='+', help='Use these exact IDs for each selected case.')
    parser.add_argument('--begin', type=int, default=0)
    parser.add_argument('--end', type=int, default=160)
    parser.add_argument('--output', type=Path, help='Write JSON summary here instead of stdout.')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--replay', action='store_true')
    mode.add_argument('--expect-incompatible', action='store_true')
    args = parser.parse_args()
    if not 0 <= args.begin < args.end:
        parser.error('expected 0 <= begin < end')
    matrix = not args.algorithms and not args.expect_incompatible
    args.algorithms = args.algorithms or (['unicorn'] if args.expect_incompatible else ALGORITHMS)
    summary = {'begin': args.begin, 'end': args.end, 'algorithms': args.algorithms, 'cases': {}}
    with requests.Session() as http:
        http.trust_env = False
        if token := os.getenv('MYLIGHT_API_KEY'):
            http.headers['Authorization'] = 'Bearer ' + token
        url = args.url.rstrip('/') + '/v1'
        catalog(http, url, args.algorithms)
        for case in args.cases:
            result = summary['cases'][case] = {'verified': False}
            try:
                if matrix and case in INCOMPATIBLE:
                    rules = argparse.Namespace(**vars(args))
                    rules.algorithms = [key for key in ALGORITHMS if key != 'unicorn']
                    evaluate(http, url + '/evaluations', rules, case, result)
                    rejected = argparse.Namespace(**vars(args))
                    rejected.algorithms = ['unicorn']
                    rejected.expect_incompatible = True
                    rejected.replay = False
                    result['incompatible'] = {'verified': False}
                    evaluate(http, url + '/evaluations', rejected, case, result['incompatible'])
                    result['incompatible']['verified'] = True
                else:
                    evaluate(http, url + '/evaluations', args, case, result)
                result['verified'] = True
            finally:
                if args.output:
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    args.output.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    if not args.output:
        print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
