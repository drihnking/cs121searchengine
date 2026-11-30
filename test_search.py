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

# --- Boolean retrieval tests ---
class BooleanRetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        # Sample documents for testing
        cls.docs = {
            0: "apple banana cherry",
            1: "apple banana",
            2: "banana cherry",
            3: "apple apple apple",
        }

        build_test_index(cls.dir, cls.docs)
        cls.index = search.load_index(cls.dir)

    def tearDownClass(cls):
        cls.tmp.cleanup()

    def search_ids(self, query: str):
        """
        Helper method to run a query and return the list of matching doc_ids."""
        return search.boolean_and_search(search.process_query(query), self.index)

    def test_single_term(self):
        self.assertEqual(self.search_ids("apple"), [0, 1, 3])

    def test_two_terms_and(self):
        self.assertEqual(self.search_ids("banana cherry"), [0, 2])

    def test_three_terms_and(self):
        self.assertEqual(self.search_ids("apple banana cherry"), [0])

    def test_missing_term(self):
        self.assertEqual(self.search_ids("apple notindexed"), [])

    def test_repeated_terms(self):
        self.assertEqual(self.search_ids("apple apple banana"), 
                         self.search_ids("apple banana"))

    def test_empty_query(self):
        self.assertEqual(self.search_ids(""), [])

    def test_whitespace_query(self):
        self.assertEqual(self.search_ids("   "), [])

    def test_punctuation_query(self):
        self.assertEqual(self.search_ids("apple, banana!!"), 
                         self.search_ids("apple banana"))

    # --- Tokenization / stemming consistency with main.py ---
    def test_tokenization_consistency(self):
        """
        Ensure that the tokenization and stemming in search.py 
        is consistent with main.py.
        """
        self.assertEqual(search.process_query("Running APPLES!"),
                         tokenize_and_stem("Running APPLES!"))

    # --- Lexicon offsets and postings retrieval ---
    def test_postings_via_lexicon_offsets(self):
        """
        Verify that the offsets in lexicon.jsonl 
        correctly point to the postings in inverted_index.jsonl.
        """
        token = search.process_query("apple")[0]
        postings = search.get_postings(token, self.index)
        self.assertEqual([p[0] for p in postings], [0, 1, 3])  # doc_ids for "apple"

        tf_by_doc = {p[0]: p[1] for p in postings}
        self.assertEqual(tf_by_doc[0], 1)  # doc 0 has 1 occurrence of "apple"

    def test_unknown_token(self):
        """
        Ensure that searching for a token not in the lexicon returns an empty list.
        """
        self.assertEqual(self.get_postings(self.index, "notinthedict"), [])

    def test_positions_retrieval(self):
        """
        Verify that the positions of tokens in documents 
        are correctly stored and retrieved.
        """
        token = search.process_query("cherry")[0]
        postings = search.get_postings(token, self.index)
        positions_by_doc = {p[0]: p[3] for p in postings}
        # "apple banana cherry" -> "cherry" is at position 2 in doc 0
        self.assertEqual(positions_by_doc[0], [2])  

if __name__ == "__main__":
    unittest.main(verbosity=2)