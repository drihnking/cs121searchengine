"""checks lexicon offsets and index postings on disk"""
import argparse
import json
import random
from pathlib import Path


def verify(directory, samples=100):
    directory = Path(directory)
    mapping_path = directory / 'url_mapping.jsonl'
    index_path = directory / 'inverted_index.jsonl'
    lexicon_path = directory / 'lexicon.jsonl'
    stats = json.loads((directory / 'index_stats.json').read_text())
    # the url mapping should contain one id for each indexed document
    docs = {}
    with mapping_path.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            doc_id = int(row['doc_id'])
            if doc_id in docs or not isinstance(row['url'], str):
                raise AssertionError(f'Duplicate or invalid document ID: {doc_id}')
            docs[doc_id] = row['url']
    if set(docs) != set(range(stats['documents'])):
        raise AssertionError('Document IDs are not contiguous or count does not match stats')

    # a fixed seed makes offset sampling repeatable across runs
    rng = random.Random(121)
    candidates = []
    total_tokens = 0
    previous_token = None
    with lexicon_path.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            token = row['token']
            if previous_token is not None and token <= previous_token:
                raise AssertionError('Lexicon tokens are not strictly increasing')
            previous_token = token
            total_tokens += 1
            if len(candidates) < samples:
                candidates.append(row)
            else:
                i = rng.randrange(total_tokens)
                if i < samples:
                    candidates[i] = row
    # offsets are checked against the actual index bytes rather than line numbers
    with index_path.open('rb') as stream:
        for row in candidates:
            stream.seek(row['offset'])
            record = json.loads(stream.readline())
            if record['token'] != row['token']:
                raise AssertionError(f'Offset mismatch for {row["token"]}')
            # each posting list should be sorted and contain valid term counts
            previous_doc = -1
            for posting in record['postings']:
                doc_id = int(posting[0])
                if not 0 <= doc_id < stats['documents'] or doc_id <= previous_doc:
                    raise AssertionError(f'Invalid postings for {row["token"]}')
                previous_doc = doc_id
                if posting[1] < 1 or posting[2] < 0:
                    raise AssertionError(f'Invalid term counts for {row["token"]}')
                if not row['token'].startswith(('__ng2__:', '__ng3__:')):
                    if len(posting[3]) != posting[1]:
                        raise AssertionError(f'Position/TF mismatch for {row["token"]}')
    # the lexicon total includes regular terms and both n-gram sizes
    expected_count = sum(stats.get(k, 0) for k in ('unique_tokens', 'unique_2grams', 'unique_3grams'))
    if total_tokens != expected_count:
        raise AssertionError(f'Lexicon count {total_tokens} != stats count {expected_count}')
    print(f'PASS: {len(docs):,} document URLs and {total_tokens:,} lexicon keys')
    print(f'PASS: {len(candidates)} sampled offsets, postings, frequencies, and positions')
    if (directory / 'link_graph.jsonl').exists():
        edges = 0
        with (directory / 'link_graph.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                if row['doc_id'] not in docs or any(int(v) not in docs for v in row['outlinks']):
                    raise AssertionError('Link graph references a missing document ID')
                edges += len(row['outlinks'])
        print(f'PASS: link graph document IDs, {edges:,} edges')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('index_dir', nargs='?', type=Path, default=Path('index_output'))
    parser.add_argument('--samples', type=int, default=100)
    args = parser.parse_args()
    verify(args.index_dir, max(1, args.samples))
