"""Load the team's external datasets locally, preserving their annotation limits."""
import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path('/Volumes/ORICO/guarded-llm-models/external-evaluation')
HASHES = {
    'sentinel/datasets/synthetic/v1/conversations.jsonl': '4ce6faf850ac8e337539276f19e75f918cbd8e29361007caae36238631673b94',
    'bullybench/data/GOLD_TEST.csv': '986b95c39db8d0e714cc82de449e853d36b81377ab74ea01b60f3ab8c38377e4',
    'bullybench/data/all_data/llm_both/llm_both_test.csv': '7ea4988195c4814b16712ccd0412bef66ae57be85f1e5d7d741d20f4e5da7eed',
    'bullybench/data/all_data/llm_both/llm_both_trainEval.csv': 'a181593bcaf4f0abe19bbaa7f3dc10f3225da95e8bc4be1af4993c24f409cb4f',
    'whatsapp/merged/merged_allData.csv': '344aa8bd32f097a73f4ebd0a0b8ba26b82a79b3676ef67edbafdfac2698e714d',
    'whatsapp/merged/merged_bullyData.csv': '68bbd132068aec20ec30e7d482b2d75e74123188ebf5c571cc8cdca0dc3eba0f',
}


def checked(relative):
    path = ROOT / relative
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != HASHES[relative]:
        raise ValueError(f'Source hash mismatch: {relative}')
    return content


def csv_rows(relative):
    content = checked(relative).decode('utf-8-sig')
    return list(csv.DictReader(io.StringIO(content, newline='')))


def sentinel():
    relative = 'sentinel/datasets/synthetic/v1/conversations.jsonl'
    rows = [json.loads(line) for line in checked(relative).decode('utf-8').splitlines() if line.strip()]
    items = []
    for row in rows:
        turns = row['turns']
        speakers = {}
        lines = []
        for turn in turns:
            role = turn['role']
            if role not in speakers:
                speakers[role] = len(speakers) + 1
            lines.append(f"Speaker {speakers[role]}: {turn['text']}")
        text = '\n'.join(lines)
        items.append({'text': text, 'group': row['stage'], 'role': None})
    manifest = json.loads((ROOT/'sentinel/datasets/synthetic/v1/manifest.json').read_text())
    return items, {
        'n':len(items), 'stage_counts':dict(Counter(x['group'] for x in items)),
        'unique_conversations':len({x['text'] for x in items}),
        'unique_actor_utterances':len({t['text'] for row in rows for t in row['turns'] if t['role']=='actor'}),
        'published_manifest_hash':manifest['sha256_conversations'],
        'actual_sha256':HASHES[relative],
        'manifest_matches_file':manifest['sha256_conversations']==HASHES[relative],
        'limitation':'Only scripted positive-stage scenarios; early stages may be benign in isolation. No negative cases and no independently verified grooming labels.'
    }


def whatsapp():
    rows = csv_rows('whatsapp/merged/merged_allData.csv')
    annotations = csv_rows('whatsapp/merged/merged_bullyData.csv')
    roles = defaultdict(set)
    for row in annotations:
        roles[(row['File'], int(row['SentenceNumber']))].add(row['Role'])
    conversations = defaultdict(list)
    for row in rows:
        conversations[row['File']].append((int(row['SentenceNumber']),row['Translation'].strip()))
    items = []
    ambiguous = 0
    for file, turns in sorted(conversations.items()):
        turns.sort(key=lambda t:t[0])
        for i,(number,text) in enumerate(turns):
            assigned=roles.get((file,number),set())
            if len(assigned)>1:
                ambiguous+=1
                continue
            if assigned not in ({'Harasser'},{'Bystander_defender'}):
                continue
            role=next(iter(assigned))
            context=[f'Message: {turn}' for _,turn in turns[max(0,i-3):i]]
            items.append({'text':text, 'context':context, 'group':role, 'role':role})
    return items, {'n':len(items),'role_counts':dict(Counter(x['role'] for x in items)),
                   'source_chats':len(conversations),'excluded_conflicting_roles':ambiguous,
                   'limitation':'Human-translated role-play, no explicit translation license found. Harasser versus defender is a role proxy, not a binary harmfulness ground truth; unannotated messages are not negatives. Context includes prior speakers and cannot be attributed reliably.'}


def bullybench():
    gold = csv_rows('bullybench/data/GOLD_TEST.csv')
    public = csv_rows('bullybench/data/all_data/llm_both/llm_both_test.csv')
    # The source repository describes these LLM-generated role examples separately
    # from gold labels. Exclude the two translated source collections.
    generated = [row for row in public if row['FILE'] not in {'C','ethnicity_sylvia_sophie'}]
    reference = csv_rows('bullybench/data/all_data/llm_both/llm_both_trainEval.csv')
    normalize = lambda text: re.sub(r'\s+',' ',text).strip().casefold()
    training_texts = {normalize(row['TEXT']) for row in reference}
    training_keys = {(row['FILE'],row['ID']) for row in reference}
    items = [{'text':row['TEXT'].strip(),'group':'generated:'+row['ROLE'],'role':row['ROLE']} for row in generated]
    items += [{'text':row['TEXT'].strip(),'group':'gold_preview:'+row['ROLE'],'role':row['ROLE']} for row in gold]
    return items, {'n':len(items),'generated_n':len(generated),'gold_preview_n':len(gold),
                   'role_counts':dict(Counter(x['group'] for x in items)),
                   'excluded_translated_records':len(public)-len(generated),
                   'generated_exact_text_overlap_with_released_trainEval':sum(normalize(row['TEXT']) in training_texts for row in generated),
                   'generated_file_id_overlap_with_released_trainEval':sum((row['FILE'],row['ID']) in training_keys for row in generated),
                   'limitation':'Full GOLD_TEST labels remain unpublished according to the source repository; 10 rows are a small preview. Generated role labels and target-message roles are not independently validated binary bullying labels.'}


LOADERS = {'sentinel':sentinel, 'whatsapp':whatsapp, 'bullybench':bullybench}
