#!/usr/bin/env python3
"""Measure the debug app on a USB-connected Android phone: APK and cache size, start-up,
model load time, per-message latency and memory. Uses the app's debug-only benchmark mode
(see app/src/main/java/org/guardedllm/app/Benchmark.kt); fixed invented inputs only.

  python tools/device_benchmark.py --label fp32 --apk app/build/outputs/apk/debug/app-debug.apk
  python tools/quantize_toxic_bert.py --install int8 && ./gradlew assembleDebug
  python tools/device_benchmark.py --label int8 --apk app/build/outputs/apk/debug/app-debug.apk

Each run: (optionally) installs the APK, then performs --starts cold starts. The first start
after an install copies the model into the app cache; later starts should reuse it.
Writes reports/device-benchmark-<label>.json. Keep the phone unplugged from other load,
screen on, and note its battery level and temperature; USB charging affects timings.
"""
import argparse, json, re, shutil, statistics, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = 'org.guardedllm.app'
ACTIVITY = f'{PACKAGE}/.MainActivity'


def adb(*args, check=True):
    result = subprocess.run(['adb', *args], capture_output=True, text=True)
    if check and result.returncode != 0:
        sys.exit(f"adb {' '.join(args)} failed:\n{result.stderr or result.stdout}")
    return result.stdout


def device():
    lines = [l for l in adb('devices').splitlines()[1:] if l.strip().endswith('device')]
    if len(lines) != 1:
        sys.exit('Connect exactly one phone with USB debugging enabled (adb devices).')
    prop = lambda key: adb('shell', 'getprop', key).strip()
    return {'model': prop('ro.product.model'), 'manufacturer': prop('ro.product.manufacturer'),
            'android': prop('ro.build.version.release'), 'sdk': prop('ro.build.version.sdk'),
            'soc': prop('ro.soc.model') or prop('ro.board.platform')}


def bench_events(timeout):
    """Poll logcat until the benchmark reports done or error."""
    end = time.time() + timeout
    while time.time() < end:
        events = []
        for line in adb('logcat', '-d', '-v', 'raw', '-s', 'GLBENCH:*').splitlines():
            line = line.strip()
            if line.startswith('{'):
                try: events.append(json.loads(line))
                except json.JSONDecodeError: pass
        if any(e.get('event') in ('done', 'error') for e in events):
            return events
        time.sleep(2)
    sys.exit('Benchmark did not finish in time. Is this a debug build with the model assets included?')


def total_pss_kb():
    text = adb('shell', 'dumpsys', 'meminfo', PACKAGE, check=False)
    match = re.search(r'TOTAL PSS:\s+(\d+)', text) or re.search(r'^\s*TOTAL\s+(\d+)', text, re.M)
    return int(match.group(1)) if match else None


def sizes():
    apk_path = adb('shell', 'pm', 'path', PACKAGE).strip().splitlines()[0].removeprefix('package:')
    apk = int(adb('shell', 'stat', '-c', '%s', apk_path).strip())
    cache = adb('shell', 'run-as', PACKAGE, 'du', '-sk', 'cache', check=False).split()
    return {'installed_apk_bytes': apk, 'app_cache_kb': int(cache[0]) if cache and cache[0].isdigit() else None}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--label', required=True, help='e.g. fp32 or int8')
    p.add_argument('--apk', help='install this APK first (replaces the installed app)')
    p.add_argument('--starts', type=int, default=3, help='cold starts to measure')
    p.add_argument('--runs', type=int, default=50, help='timed analyses per input per start')
    p.add_argument('--timeout', type=int, default=600)
    args = p.parse_args()
    if not shutil.which('adb'):
        sys.exit('adb not found: add Android SDK platform-tools to PATH.')

    report = {'label': args.label, 'device': device(), 'starts': []}
    model_info = ROOT / 'app/src/main/assets/model/model-info.json'
    if model_info.exists():
        report['model_info'] = json.loads(model_info.read_text())
    if args.apk:
        report['apk_file_bytes'] = Path(args.apk).stat().st_size
        print('installing', args.apk, flush=True)
        adb('install', '-r', args.apk)

    for n in range(args.starts):
        adb('shell', 'am', 'force-stop', PACKAGE)
        adb('logcat', '-c')
        out = adb('shell', 'am', 'start', '-S', '-W', '-n', ACTIVITY, '--ei', 'benchmark_runs', str(args.runs))
        total = re.search(r'TotalTime:\s+(\d+)', out)
        events = bench_events(args.timeout)
        if any(e.get('event') == 'error' for e in events):
            sys.exit(f'Benchmark error: {events}')
        start = {'activity_start_ms': int(total.group(1)) if total else None,
                 'total_pss_kb_after': total_pss_kb(), 'events': events}
        load = next(e for e in events if e['event'] == 'load')
        print(f"start {n + 1}: load {load['load_ms']:.0f} ms (model copied: {load['model_copied']}), "
              + ', '.join(f"{e['input']} {e['median_ms']:.1f} ms" for e in events if e['event'] == 'latency'), flush=True)
        report['starts'].append(start)
    report['sizes'] = sizes()
    adb('shell', 'am', 'force-stop', PACKAGE)

    lat = {}
    for s in report['starts']:
        for e in s['events']:
            if e['event'] == 'latency':
                lat.setdefault(e['input'], []).append(e['median_ms'])
    loads = [next(e for e in s['events'] if e['event'] == 'load') for s in report['starts']]
    report['summary'] = {
        'first_load_ms': loads[0]['load_ms'], 'first_load_copied_model': loads[0]['model_copied'],
        'later_load_ms_median': statistics.median(l['load_ms'] for l in loads[1:]) if len(loads) > 1 else None,
        'latency_median_ms': {k: statistics.median(v) for k, v in lat.items()},
        'pss_after_load_mb_median': statistics.median(l['memory_after_load']['pss_kb'] for l in loads) / 1024,
        'total_pss_mb_after_median': statistics.median(s['total_pss_kb_after'] for s in report['starts'] if s['total_pss_kb_after']) / 1024
            if any(s['total_pss_kb_after'] for s in report['starts']) else None,
        'installed_apk_mb': report['sizes']['installed_apk_bytes'] / 1e6,
        'app_cache_mb': (report['sizes']['app_cache_kb'] or 0) / 1024,
    }
    out = ROOT / f'reports/device-benchmark-{args.label}.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['summary'], indent=2))
    print('report written to', out.relative_to(ROOT))


if __name__ == '__main__':
    main()
