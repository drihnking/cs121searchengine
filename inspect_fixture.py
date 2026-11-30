"""
Will delete the temporary directory after running this script, so you can run it multiple times to see the same output.
Test fixture to inspect the contents of the lexicon and inverted index files.
Run this script to see the contents of the lexicon and inverted index files, and verify that
"""
import json
import tempfile
from pathlib import Path
from test_search import build_test_index

tmp = tempfile.TemporaryDirectory()
d = Path(tmp.name)

build_test_index(d, {
    0: "apple banana cherry",
    1: "apple banana",
    3: "apple apple apple",
})

print("--- lexicon.jsonl ---")
print((d / 'lexicon.jsonl').read_text(encoding='utf-8'))

print("--- inverted_index.jsonl ---")
print((d / 'inverted_index.jsonl').read_text(encoding='utf-8'))

print("--- offset check ---")
with (d / 'inverted_index.jsonl').open('rb') as idx:
    for line in (d / 'lexicon.jsonl').read_text(encoding='utf-8').splitlines():
        entry = json.loads(line)
        idx.seek(entry['offset'])
        record = json.loads(idx.readline())
        status = "OK " if record['token'] == entry['token'] else "BAD"
        print(f"{status} offset {entry['offset']:4d} -> {entry['token']}")

tmp.cleanup()