"""
Correctness tests for search.py using a tiny synthetic index.

Run with:  python -m unittest test_search -v
"""

import json
import tempfile
import unittest
from pathlib import Path

import search
from main import tokenize_and_stem


def build_test_index(index_dir: Path, docs: dict[int, str]):
    """
    Build a miniature index on disk in the SAME format main.py produces:
    - inverted_index.jsonl  (one token per line, written in binary for exact offsets)
    - lexicon.jsonl         (token -> byte offset)
    - url_mapping.jsonl
    - index_stats.json
    docs maps doc_id -> raw text.
    """
    # token -> {doc_id: [tf, important_tf, positions]}
    postings = {}

    for doc_id, text in docs.items():
        tokens = tokenize_and_stem(text)   # same pipeline as the indexer
        positions = {} # token -> list of positions in this doc
        for pos, tok in enumerate(tokens):
            positions.setdefault(tok, []).append(pos)
        for tok, pos_list in positions.items():
            postings.setdefault(tok, {})[doc_id] = [len(pos_list), 0, pos_list]

    index_path = index_dir / 'inverted_index.jsonl'
    lexicon_path = index_dir / 'lexicon.jsonl'

    # binary mode so tell() gives exact byte offsets, just like merge_partials()
    with index_path.open('wb') as index_file, \
         lexicon_path.open('w', encoding='utf-8') as lexicon_file:

        for token in sorted(postings):
            offset = index_file.tell() # current byte offset for this token's record
            record = {
                'token': token,
                'postings': [
                    [doc_id, tf, imp, pos]
                    for doc_id, (tf, imp, pos) in sorted(postings[token].items())
                ]
            }
            index_file.write((json.dumps(record) + '\n').encode('utf-8'))
            lexicon_file.write(json.dumps({'token': token, 'offset': offset}) + '\n')

    with (index_dir / 'url_mapping.jsonl').open('w', encoding='utf-8') as f:
        for doc_id in docs:
            f.write(json.dumps({
                'doc_id': doc_id,
                'url': f'https://example.com/doc{doc_id}'
            }) + '\n')

    with (index_dir / 'index_stats.json').open('w', encoding='utf-8') as f:
        json.dump({'documents': len(docs)}, f)

