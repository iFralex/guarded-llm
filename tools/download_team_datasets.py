#!/usr/bin/env python3
"""Download pinned public dataset files; never print conversation text."""
import argparse
import hashlib
from pathlib import Path

import requests

SOURCES = {
    'sentinel': ('sentinel-safety/SENTINEL', 'f3f0724541ab7502a71ecde458902f6c76ed6b6f', [
        'datasets/synthetic/v1/conversations.jsonl', 'datasets/synthetic/v1/manifest.json',
        'datasets/synthetic/v1/DATASHEET.md', 'datasets/synthetic/v1/LICENSE']),
    'whatsapp': ('kanishk-r-verma/translated-bullying-whatsapp-corpus', '136eed8fb2d364a316861a4dea95f2c4e7be2ff3', [
        'README.md', 'merged/merged_allData.csv', 'merged/merged_bullyData.csv', 'data_whatsapp.json',
        'train_val_test/train.csv', 'train_val_test/validation.csv', 'train_val_test/test.csv']),
    'bullybench': ('kanishk-r-verma/bully-bench', '1f94415af7b95f3bf7348450593e57d16c4b70a5', [
        'README.md', 'data/GOLD_TEST.csv', 'data/all_data/README.md',
        'data/all_data/llm_both/llm_both_test.csv', 'data/all_data/llm_both/llm_both_trainEval.csv',
        'data/all_data/llm_fren/llm_fren_test.csv', 'data/all_data/llm_fren/llm_fren_trainEval.csv',
        'data/all_data/llm_fren/llm_fren_trainEval.json', 'data/all_data/llm_iten/llm_iten_test.csv',
        'data/all_data/llm_iten/llm_iten_trainEval.csv', 'data/all_data/llm_iten/llm_iten_trainEval.json']),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/Volumes/ORICO/guarded-llm-models/external-evaluation'))
    args = parser.parse_args()
    for name,(repo,revision,paths) in SOURCES.items():
        for path in paths:
            target=args.root/name/path
            if target.exists():
                print(f'Skipped existing {name}/{path}')
                continue
            response=requests.get(f'https://raw.githubusercontent.com/{repo}/{revision}/{path}', timeout=90)
            response.raise_for_status()
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb') as stream:
                stream.write(response.content)
            print(f'{name}/{path}: {len(response.content)} bytes, SHA-256 {hashlib.sha256(response.content).hexdigest()}')


if __name__ == '__main__':
    main()
