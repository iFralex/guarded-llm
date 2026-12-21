#!/usr/bin/env python3
"""Quantize the app's Toxic-BERT ONNX model to INT8 and compare it with FP32 on identical inputs.

Run after tools/prepare_model.py. Steps:
  1. Back up the exported FP32 model to artifacts/toxic-bert-fp32.onnx (first run only).
  2. Create dynamic INT8 variants with ONNX Runtime: per-tensor and per-channel weights.
  3. Compare each variant with FP32 on the same texts: score differences, decision flips at the
     app's fixed 0.5 threshold, precision/recall/false-alarm rate, host CPU latency and file size.
     - ConvAbuse official test split (user utterances with consensus labels), the main check,
       because Toxic-BERT scores single messages and ConvAbuse labels single abusive utterances.
     - CYBY24 calibration/evaluation partitions, only if data/external/cyby24.zip and
       data/external/cyby23.xlsx are present. Inputs are thread prefixes cut to 256 Toxic-BERT
       tokens; this is NOT the four-tokenizer prefix of the standardized benchmark, so compare
       FP32 vs INT8 here with each other, not with docs/cyby24-standardized.json.
  4. Optionally install one variant into the app: --install fp32|int8|int8-per-channel

Writes reports/toxic-bert-quantization.json (aggregate numbers only, no source text).

  python tools/quantize_toxic_bert.py --convabuse data/external/convabuse-test.csv
  python tools/quantize_toxic_bert.py --install int8
"""
import argparse, csv, hashlib, json, shutil, statistics, sys, time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import BertTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'app/src/main/assets/model'
ART = ROOT / 'artifacts'
VARIANTS = {
    'fp32': ART / 'toxic-bert-fp32.onnx',
    'int8': ART / 'toxic-bert-int8.onnx',
    'int8-per-channel': ART / 'toxic-bert-int8-per-channel.onnx',
}
CONVABUSE_SHA = '8387d70332cd2245a095240534629152dd5729e8e9556e91b6b20dabdc0bb9d0'
REFERENCE = ['You are a kind person.', 'I hate you!', 'Héllo, world! Unkind words.', 'You are so funny 😂',
             'Nobody wants you in our group.', 'Please stop sending me that.', 'Are we still meeting after class?']


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def info():
    path = ASSETS / 'model-info.json'
    return json.loads(path.read_text()) if path.exists() else {}


def prepare_variants():
    ART.mkdir(exist_ok=True)
    if not VARIANTS['fp32'].exists():
        current = ASSETS / 'toxic-bert.onnx'
        if not current.exists():
            sys.exit('No exported model. Run tools/prepare_model.py first.')
        if info().get('variant', 'fp32') != 'fp32':
            sys.exit('The app currently holds a quantized model and no FP32 backup exists. Re-run tools/prepare_model.py.')
        shutil.copy2(current, VARIANTS['fp32'])
        print('backed up FP32 model to', VARIANTS['fp32'])
    for name, per_channel in (('int8', False), ('int8-per-channel', True)):
        if not VARIANTS[name].exists():
            print('quantizing', name, flush=True)
            quantize_dynamic(str(VARIANTS['fp32']), str(VARIANTS[name]), weight_type=QuantType.QInt8, per_channel=per_channel)


def session(path, threads):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])


def scores(sess, tok, texts, max_length):
    """Toxic probability (first output, sigmoid), one text at a time like the app."""
    names = {i.name for i in sess.get_inputs()}
    out, times = [], []
    for text in texts:
        batch = tok(text, truncation=True, max_length=max_length, return_tensors='np')
        feed = {k: v.astype(np.int64) for k, v in batch.items() if k in names}
        start = time.perf_counter()
        logit = sess.run(None, feed)[0][0][0]
        times.append((time.perf_counter() - start) * 1000)
        out.append(float(1 / (1 + np.exp(-logit))))
    return np.array(out), times


def metrics(labels, probs, threshold):
    labels = np.asarray(labels)
    pred = probs >= threshold
    tp = int(np.sum(pred & (labels == 1))); fp = int(np.sum(pred & (labels == 0)))
    fn = int(np.sum(~pred & (labels == 1))); tn = int(np.sum(~pred & (labels == 0)))
    return {'threshold': float(threshold), 'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
            'precision': tp / (tp + fp) if tp + fp else None, 'recall': tp / (tp + fn) if tp + fn else None,
            'false_alarm_rate': fp / (fp + tn) if fp + tn else None}


def load_convabuse(path):
    """Official test split; same consensus rule as tools/convabuse_external_data.py, but all usable rows."""
    path = Path(path)
    digest = sha256(path)
    if digest != CONVABUSE_SHA:
        print('warning: ConvAbuse SHA-256 differs from the pinned file used elsewhere in the repo', file=sys.stderr)
    texts, labels, excluded = [], [], 0
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            safe = bad = ambiguous = 0
            for j in range(1, 9):
                safe += row.get(f'Annotator{j}_is_abuse.1') == '1'
                ambiguous += row.get(f'Annotator{j}_is_abuse.0') == '1'
                bad += any(row.get(f'Annotator{j}_is_abuse.{k}') == '1' for k in (-1, -2, -3))
            label = 0 if safe >= 2 and not bad and not ambiguous else 1 if bad >= 2 and not safe and not ambiguous else None
            text = row.get('user', '').strip()
            if label is None or not text:
                excluded += 1
                continue
            texts.append(text); labels.append(label)
    return texts, labels, {'sha256': digest, 'excluded_ambiguous_or_empty': excluded}


def load_cyby24():
    sys.path.insert(0, str(ROOT / 'tools'))
    from cyby24_split import load
    from benchmark_metrics import calibration_threshold
    conversations, y, _, dev, test, _ = load()
    render = lambda i: ' '.join(f'Message {j + 1}: {v}' for j, v in enumerate(conversations[i]))
    return [render(int(i)) for i in dev], y[dev], [render(int(i)) for i in test], y[test], calibration_threshold


def compare(name, results, labels, reference='fp32'):
    base = results[reference]['scores']
    summary = {}
    for variant, r in results.items():
        diff = np.abs(r['scores'] - base)
        summary[variant] = {
            'bytes': VARIANTS[variant].stat().st_size,
            'max_abs_score_diff_vs_fp32': float(diff.max()),
            'mean_abs_score_diff_vs_fp32': float(diff.mean()),
            'decision_flips_vs_fp32_at_0.5': int(np.sum((r['scores'] >= .5) != (base >= .5))),
            'host_latency_ms_median': statistics.median(r['times']),
            'fixed_0.5': metrics(labels, r['scores'], .5),
        }
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--convabuse', default=str(ROOT / 'data/external/convabuse-test.csv'))
    p.add_argument('--skip-cyby24', action='store_true')
    p.add_argument('--threads', type=int, default=1, help='CPU threads; 1 is closest to the app')
    p.add_argument('--install', choices=sorted(VARIANTS), help='copy this variant into the app assets and stop')
    args = p.parse_args()

    prepare_variants()
    if args.install:
        shutil.copy2(VARIANTS[args.install], ASSETS / 'toxic-bert.onnx')
        meta = info(); meta.update(variant=args.install, onnx_sha256=sha256(VARIANTS[args.install]))
        (ASSETS / 'model-info.json').write_text(json.dumps(meta, indent=2) + '\n')
        print(f'installed {args.install} ({VARIANTS[args.install].stat().st_size:,} bytes); rebuild the APK')
        return

    tok = BertTokenizerFast(vocab_file=str(ASSETS / 'vocab.txt'), do_lower_case=True)
    sessions = {v: session(path, args.threads) for v, path in VARIANTS.items()}
    report = {'model': info().get('model', 'unitary/toxic-bert'), 'revision': info().get('revision'),
              'onnxruntime': ort.__version__, 'threads': args.threads,
              'variants': {v: {'bytes': p.stat().st_size, 'sha256': sha256(p)} for v, p in VARIANTS.items()},
              'datasets': {}}

    ref = {v: dict(zip(('scores', 'times'), scores(s, tok, REFERENCE, 128))) for v, s in sessions.items()}
    report['datasets']['reference_sentences'] = {
        v: {'toxic_scores': [round(float(x), 4) for x in r['scores']],
            'max_abs_score_diff_vs_fp32': float(np.abs(r['scores'] - ref['fp32']['scores']).max())} for v, r in ref.items()}

    if Path(args.convabuse).exists():
        texts, labels, meta = load_convabuse(args.convabuse)
        print(f'ConvAbuse: {len(texts)} utterances ({sum(labels)} abusive)', flush=True)
        results = {v: dict(zip(('scores', 'times'), scores(s, tok, texts, 128))) for v, s in sessions.items()}
        report['datasets']['convabuse_test'] = {'n': len(texts), 'positives': int(sum(labels)), 'input': 'user utterance only, 128 tokens like the app',
                                                **meta, 'variants': compare('convabuse', results, labels)}
    else:
        print('ConvAbuse file not found; skipping (see docs/on-device-evaluation.md)', file=sys.stderr)

    cyby = ROOT / 'data/external/cyby24.zip'
    if not args.skip_cyby24 and cyby.exists() and (ROOT / 'data/external/cyby23.xlsx').exists():
        cal_x, cal_y, ev_x, ev_y, calibration_threshold = load_cyby24()
        print(f'CYBY24: {len(cal_x)} calibration and {len(ev_x)} evaluation threads', flush=True)
        block = {'input': 'thread prefix cut to 256 Toxic-BERT tokens (not the four-tokenizer standardized prefix)',
                 'calibration_n': len(cal_x), 'evaluation_n': len(ev_x), 'variants': {}}
        for v, s in sessions.items():
            cal, _ = scores(s, tok, cal_x, 256)
            ev, times = scores(s, tok, ev_x, 256)
            threshold = calibration_threshold(list(zip(map(int, cal_y), cal)))
            block['variants'][v] = {'calibrated_recall_0.8': metrics(ev_y, ev, threshold), 'fixed_0.5': metrics(ev_y, ev, .5),
                                    'host_latency_ms_median': statistics.median(times)}
        report['datasets']['cyby24'] = block

    report['limitations'] = ('Host CPU timings are not phone timings; measure on the phone with the benchmark mode. '
                             'ConvAbuse is user-to-chatbot abuse, not peer chats; CYBY24 is public Twitter and was explored before. '
                             'Quantized scores are not interchangeable with FP32 scores; thresholds may need recalibration.')
    out = ROOT / 'reports/toxic-bert-quantization.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + '\n')

    print('\n| Variant | Size (MB) | Max score diff vs FP32 | Flips at 0.5 | Precision | Recall | False-alarm rate | Host ms |')
    print('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for v, r in report['datasets'].get('convabuse_test', {}).get('variants', {}).items():
        m = r['fixed_0.5']
        fmt = lambda x: '–' if x is None else f'{x:.3f}'
        print(f"| {v} | {r['bytes'] / 1e6:.0f} | {r['max_abs_score_diff_vs_fp32']:.4f} | {r['decision_flips_vs_fp32_at_0.5']} | "
              f"{fmt(m['precision'])} | {fmt(m['recall'])} | {fmt(m['false_alarm_rate'])} | {r['host_latency_ms_median']:.1f} |")
    print('\nreport written to', out.relative_to(ROOT))


if __name__ == '__main__':
    main()
