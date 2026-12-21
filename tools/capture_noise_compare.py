#!/usr/bin/env python3
"""Compare what the app captured on the phone with the scripted reference conversation.

1. Switch on the research log in the debug app, send one script from data/capture-scripts.json
   between two test accounts, then pull the log:
     adb shell run-as org.guardedllm.app cat files/research-capture.jsonl > reports/capture-paired-8.jsonl
2. Run:
     python tools/capture_noise_compare.py --log reports/capture-paired-8.jsonl --script paired-8 --phone-account A
     python tools/capture_noise_compare.py --log reports/capture-paired-8.jsonl --script paired-8 --phone-account A --method aware

--method prototype (default) reads what the app's message extraction sent to the model.
--method aware reads the AWARE-Light-style screen records logged in the same session (every changed
screen, all non-password text with bounds; see ScreenTextBaseline in MessageExtraction.kt), so both
capture methods are compared on exactly the same events.

Capture quality: reference turns captured exactly or altered, missed turns, duplicates, extra
(non-reference) text that reached the model, out-of-order captures and sent/received accuracy.
Model effect: each reference turn is scored on the Mac with the same ONNX model as clean text and
compared with the score the phone logged for the captured text (decision flips at 0.5). Identical
texts also give a phone-vs-Mac parity check of the Kotlin tokenizer and Android runtime.
Writes reports/capture-noise-<script>[-<label>].json. The scripts and logs contain invented text only.
"""
import argparse, difflib, json, re, sys, unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'app/src/main/assets/model'


def norm(text):
    text = unicodedata.normalize('NFKC', text).replace('’', "'").replace('‘', "'")
    return re.sub(r'\s+', ' ', text).strip().casefold()


def mac_scores(texts):
    """Score texts like the app does: one at a time, 128 tokens, sigmoid of the first logit."""
    try:
        import numpy as np, onnxruntime as ort
        from transformers import BertTokenizerFast
    except ImportError as error:
        print(f'{error}: skipping clean-text scoring (activate the environment used for tools/prepare_model.py)', file=sys.stderr)
        return None
    model = ASSETS / 'toxic-bert.onnx'
    if not model.exists():
        print('no model in app assets; skipping clean-text scoring', file=sys.stderr)
        return None
    tok = BertTokenizerFast(vocab_file=str(ASSETS / 'vocab.txt'), do_lower_case=True)
    sess = ort.InferenceSession(str(model), providers=['CPUExecutionProvider'])
    names = {i.name for i in sess.get_inputs()}
    out = []
    for text in texts:
        batch = tok(text, truncation=True, max_length=128, return_tensors='np')
        logit = sess.run(None, {k: v.astype(np.int64) for k, v in batch.items() if k in names})[0][0][0]
        out.append(float(1 / (1 + np.exp(-logit))))
    return out


def align(captured, turns, fuzzy):
    """Match each captured text to the best reference turn (exact first, then fuzzy)."""
    refs = [norm(t['text']) for t in turns]
    matches = []
    for entry in captured:
        text = norm(entry['text'])
        exact = [i for i, r in enumerate(refs) if r == text]
        if exact:
            matches.append(('exact', exact, 1.0)); continue
        ratios = [difflib.SequenceMatcher(None, text, r).ratio() for r in refs]
        best = max(range(len(refs)), key=ratios.__getitem__)
        # A captured text that contains a reference turn (e.g. name or time attached) also counts as altered.
        contained = [i for i, r in enumerate(refs) if len(r) > 3 and r in text]
        if ratios[best] >= fuzzy or contained:
            matches.append(('altered', contained or [best], max(ratios[best], 0.0)))
        else:
            matches.append(('extra', [], ratios[best]))
    return matches


def aware_export_entries(path):
    """Convert rows of the real AWARE-Light screentext table into research-log screen records.
    Each row's text is 'phrase***Rect(left, top - right, bottom)||' repeated."""
    import csv
    rect = re.compile(r'(.*?)\*\*\*Rect\((-?\d+), (-?\d+) - (-?\d+), (-?\d+)\)\|\|', re.S)
    entries = []
    with open(path, encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            phrases = [{'text': m.group(1), 'left': int(m.group(2)), 'right': int(m.group(4))} for m in rect.finditer(row['text'])]
            if phrases:
                entries.append({'time_ms': int(float(row['timestamp'])), 'source': 'screen', 'phrases': phrases})
    return entries


def screen_phrases(entries):
    """Flatten AWARE-style screen records into unique phrases, in first-seen order. A phrase that appears
    n times on one screen (e.g. the same message sent twice) is kept n times, so repeated turns can match."""
    from collections import Counter
    screens = sorted((e for e in entries if e.get('source') == 'screen'), key=lambda e: e['time_ms'])
    first, order, total, chars = {}, [], 0, 0
    for screen in screens:
        width = screen.get('screen_width') or max((p['right'] for p in screen['phrases']), default=0)
        counts = Counter(norm(ph['text']) for ph in screen['phrases'])
        for ph in screen['phrases']:
            total += 1; chars += len(ph['text'])
            key = norm(ph['text'])
            if key not in first:
                centre = (ph['left'] + ph['right']) / 2 / width if width and ph['right'] > ph['left'] else None
                direction = None if centre is None else 'SENT' if centre > .55 else 'RECEIVED' if centre < .45 else 'UNKNOWN'
                first[key] = {'time_ms': screen['time_ms'], 'text': ph['text'], 'direction': direction,
                              'toxic': None, 'flagged': None, 'screens': 0, 'max_in_screen': 0}
                order.append(key)
        for key, n in counts.items():
            first[key]['screens'] += 1
            first[key]['max_in_screen'] = max(first[key]['max_in_screen'], n)
    phrases = [dict(first[key]) for key in order for _ in range(first[key]['max_in_screen'])]
    stats = {'screens_recorded': len(screens), 'phrases_stored': total, 'characters_stored': chars, 'unique_phrases': len(order)}
    return phrases, stats


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--log', required=True, help='research-capture.jsonl pulled from the phone')
    p.add_argument('--script', required=True, help='script name in data/capture-scripts.json')
    p.add_argument('--phone-account', choices=['A', 'B'], required=True, help='which test account is logged in on the phone')
    p.add_argument('--label', default='', help='suffix for the report, e.g. prototype or aware-light')
    p.add_argument('--fuzzy', type=float, default=0.85)
    p.add_argument('--show-extra', action='store_true',
                   help='write the text of non-script captures into the report (off by default: they can contain '
                        'names and previews from other chats, so only their count and length are kept)')
    p.add_argument('--method', choices=['prototype', 'aware'], default='prototype')
    p.add_argument('--aware-export', action='store_true',
                   help='--log is a CSV exported from the real AWARE-Light screentext table (columns timestamp,text); implies --method aware')
    args = p.parse_args()

    turns = json.loads((ROOT / 'data/capture-scripts.json').read_text())['scripts'][args.script]['turns']
    if args.aware_export:
        args.method = 'aware'
        entries = aware_export_entries(args.log)
    else:
        entries = [json.loads(l) for l in Path(args.log).read_text(encoding='utf-8').splitlines() if l.strip()]
    screen_stats = None
    if args.method == 'prototype':
        captured = sorted((e for e in entries if e.get('source') == 'capture'), key=lambda e: e['time_ms'])
    else:
        captured, screen_stats = screen_phrases(entries)
    matches = align(captured, turns, args.fuzzy)

    per_turn = {t['turn']: [] for t in turns}
    extras, order_violations, last_index = [], 0, -1
    for entry, (kind, indices, ratio) in zip(captured, matches):
        if kind == 'extra':
            extra = {'characters': len(entry['text']), 'closest_ratio': round(ratio, 3), 'toxic': entry.get('toxic'), 'flagged': entry.get('flagged')}
            if args.show_extra:
                extra['text'] = entry['text']
            extras.append(extra)
            continue
        # Identical repeated turns (e.g. 4 and 5) share text: assign to the first one not yet filled.
        target = next((i for i in indices if not per_turn[turns[i]['turn']]), indices[0])
        if target < last_index:
            order_violations += 1
        last_index = max(last_index, target)
        per_turn[turns[target]['turn']].append({'kind': kind, 'ratio': round(ratio, 3), **entry})

    clean = mac_scores([t['text'] for t in turns])
    rows, direction_ok, direction_known = [], 0, 0
    for k, t in enumerate(turns):
        caps = per_turn[t['turn']]
        # Prefer an exact capture over an altered one (e.g. a truncated inbox preview seen first).
        first = next((c for c in caps if c['kind'] == 'exact'), caps[0]) if caps else None
        expected = 'SENT' if t['sender'] == args.phone_account else 'RECEIVED'
        if first and first.get('direction') in ('SENT', 'RECEIVED'):
            direction_known += 1; direction_ok += first['direction'] == expected
        row = {'turn': t['turn'], 'sender': t['sender'], 'intended_harmful': t['harmful'], 'reference': t['text'],
               'captured': first['text'] if first else None, 'capture': first['kind'] if first else 'missed',
               'times_captured': len(caps), 'direction': first.get('direction') if first else None, 'expected_direction': expected,
               'phone_toxic': first.get('toxic') if first else None, 'phone_flagged': first.get('flagged') if first else None}
        if clean is not None:
            row['clean_toxic_mac'] = round(clean[k], 4)
            row['clean_flagged'] = clean[k] >= 0.5
            if first is not None and first.get('flagged') is not None:
                row['decision_changed_by_capture'] = bool(first.get('flagged')) != row['clean_flagged']
                if first['kind'] == 'exact' and first.get('toxic') is not None:
                    row['phone_vs_mac_score_diff'] = round(abs(first['toxic'] - clean[k]), 4)
        rows.append(row)

    count = lambda kind: sum(r['capture'] == kind for r in rows)
    summary = {
        'reference_turns': len(turns), 'captured_exact': count('exact'), 'captured_altered': count('altered'), 'missed': count('missed'),
        'duplicate_captures': sum(max(r['times_captured'] - 1, 0) for r in rows),
        'extra_texts_sent_to_model': len(extras), 'extra_texts_flagged': sum(bool(e['flagged']) for e in extras),
        'out_of_order': order_violations,
        'direction_correct': f'{direction_ok}/{direction_known} with a guess' if direction_known else 'no direction guesses',
        'harmful_turns_flagged_on_phone': f"{sum(bool(r['phone_flagged']) for r in rows if r['intended_harmful'])}/{sum(r['intended_harmful'] for r in rows)}"
            if args.method == 'prototype' else 'not classified on the phone',
    }
    if clean is not None:
        summary['decisions_changed_by_capture'] = sum(bool(r.get('decision_changed_by_capture')) for r in rows)
        diffs = [r['phone_vs_mac_score_diff'] for r in rows if 'phone_vs_mac_score_diff' in r]
        summary['max_phone_vs_mac_score_diff_on_identical_text'] = max(diffs) if diffs else None

    if screen_stats:
        summary.update(screen_stats)
        summary['note'] = ('AWARE-style records are not classified on the phone; each unique phrase counts once '
                           '(times_captured = number of stored screens it appeared in), and extra texts are '
                           'non-reference phrases such as names, buttons, timestamps and composer drafts.')
        for r in rows:
            caps = per_turn[r['turn']]
            r['times_captured'] = caps[0]['screens'] if caps else 0
    report = {'script': args.script, 'label': args.label, 'method': args.method, 'phone_account': args.phone_account, 'summary': summary,
              'turns': rows, 'extra_texts': extras,
              'limitations': 'Invented script, one phone, one Instagram version; researcher-intended labels. Repeated identical turns are '
                             'deduplicated by the app on purpose, so a missed repeat is expected behaviour, not necessarily a capture failure.'}
    name = f"capture-noise-{args.script}-{args.method}{'-' + args.label if args.label else ''}.json"
    out = ROOT / 'reports' / name
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')

    print('| Turn | Sender | Capture | Times | Direction | Clean score | Phone score | Decision changed |')
    print('| ---: | --- | --- | ---: | --- | ---: | ---: | --- |')
    fmt = lambda x: '–' if x is None else f'{x:.2f}'
    for r in rows:
        print(f"| {r['turn']} | {r['sender']} | {r['capture']} | {r['times_captured']} | {r['direction'] or '–'} | "
              f"{fmt(r.get('clean_toxic_mac'))} | {fmt(r['phone_toxic'])} | {'yes' if r.get('decision_changed_by_capture') else 'no' if 'decision_changed_by_capture' in r else '–'} |")
    print(json.dumps(summary, indent=2))
    print('report written to', out.relative_to(ROOT))


if __name__ == '__main__':
    main()
