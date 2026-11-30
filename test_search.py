"""
Correctness tests for search.py using a tiny synthetic index.

Run with:  python -m unittest test_search -v
"""

import json
import tempfile
import unittest
import math
from pathlib import Path
from collections import Counter

import search
from main import tokenize_and_stem, get_ngrams, make_ngram_key


def build_test_index(index_dir: Path, docs: dict[int, str], important: dict[int, str] = None):
    """
    Build a miniature index on disk in the SAME format main.py produces:
    - inverted_index.jsonl  (one token per line, written in binary for exact offsets)
    - lexicon.jsonl         (token -> byte offset)
    - url_mapping.jsonl
    - index_stats.json
    docs maps doc_id -> raw text.
    """
    important = important or {}
    postings = {} # token -> {doc_id: [tf, important_count, positions]}

    for doc_id, text in docs.items():
        tokens = tokenize_and_stem(text)
        important_counts = Counter(tokenize_and_stem(important.get(doc_id, '')))

        positions = {}
        for pos, tok in enumerate(tokens):
            positions.setdefault(tok, []).append(pos)

        for tok, pos_list in positions.items():
            postings.setdefault(tok, {})[doc_id] = [
                len(pos_list), important_counts.get(tok, 0), pos_list
            ]

        # index 2-grams and 3-grams exactly like main.py's build_index
        for ngram, freq in get_ngrams(tokens).items():
            postings.setdefault(ngram, {})[doc_id] = [freq, 0, []]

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

    @ classmethod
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
        postings = search.get_postings(self.index, token)
        self.assertEqual([p[0] for p in postings], [0, 1, 3])  # doc_ids for "apple"

        tf_by_doc = {p[0]: p[1] for p in postings}
        self.assertEqual(tf_by_doc[0], 1)  # doc 0 has 1 occurrence of "apple"

    def test_unknown_token(self):
        """
        Ensure that searching for a token not in the lexicon returns an empty list.
        """
        self.assertEqual(search.get_postings(self.index, "notinthedict"), [])

    def test_positions_retrieval(self):
        """
        Verify that the positions of tokens in documents 
        are correctly stored and retrieved.
        """
        token = search.process_query("cherry")[0]
        postings = search.get_postings(self.index, token)
        positions_by_doc = {p[0]: p[3] for p in postings}
        # "apple banana cherry" -> "cherry" is at position 2 in doc 0
        self.assertEqual(positions_by_doc[0], [2])  

class TfidfTests(unittest.TestCase):
    """Check calculate_tfidf against hand-computed examples."""

    def test_manual_example(self):
        # tf=4, important_tf=1, df=2, total_docs=10
        # weighted_tf = min(4,20) + 2*min(1,5) = 6
        # tf_weight   = 1 + log10(6)
        # idf         = 1 + log10((10+1)/(2+1))
        expected = (1 + math.log10(6)) * (1 + math.log10(11 / 3))
        self.assertAlmostEqual(search.calculate_tfidf(4, 1, 2, 10), expected)

    def test_tf_saturation_cap(self):
        # tf capped at 20: a 1000-occurrence spam page scores like tf=20
        self.assertEqual(
            search.calculate_tfidf(1000, 0, 2, 10),
            search.calculate_tfidf(20, 0, 2, 10)
        )

    def test_important_tf_cap(self):
        self.assertEqual(
            search.calculate_tfidf(5, 999, 2, 10),
            search.calculate_tfidf(5, 5, 2, 10)
        )

    def test_zero_tf_or_df_scores_zero(self):
        self.assertEqual(search.calculate_tfidf(0, 0, 2, 10), 0.0)
        self.assertEqual(search.calculate_tfidf(3, 0, 0, 10), 0.0)

    def test_rare_terms_outweigh_common(self):
        # same tf, rarer term (lower df) must score higher
        self.assertGreater(
            search.calculate_tfidf(1, 0, 1, 100),
            search.calculate_tfidf(1, 0, 90, 100)
        )


class PhraseDetectionTests(unittest.TestCase):
    """count_exact_phrases on hand-built position maps."""

    def test_adjacent_in_order(self):
        positions = {'a': [0, 10], 'b': [1, 20]}
        self.assertEqual(search.count_exact_phrases(['a', 'b'], positions), 1)

    def test_reordered_words_do_not_count(self):
        # document contains "b a", query is "a b"
        positions = {'a': [1], 'b': [0]}
        self.assertEqual(search.count_exact_phrases(['a', 'b'], positions), 0)

    def test_repeated_word_in_query(self):
        # doc tokens: a a x a  -> only positions 0,1 are "a a"
        positions = {'a': [0, 1, 3]}
        self.assertEqual(search.count_exact_phrases(['a', 'a'], positions), 1)

    def test_multiple_occurrences_counted(self):
        # "a b ... a b"
        positions = {'a': [0, 5], 'b': [1, 6]}
        self.assertEqual(search.count_exact_phrases(['a', 'b'], positions), 2)

    def test_single_token_query_is_zero(self):
        self.assertEqual(search.count_exact_phrases(['a'], {'a': [0]}), 0)


class RankingTests(unittest.TestCase):
    """End-to-end ranking behavior on the synthetic index."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.docs = {
            0: "red fox jumps",            # exact phrase "red fox"
            1: "fox saw red paint red",    # both words, never adjacent
            2: "zebra stripes zebra",      # identical text to doc 3...
            3: "zebra stripes zebra",      # ...but doc 2 has zebra in a title
        }
        cls.important = {2: "zebra"}
        build_test_index(cls.dir, cls.docs, cls.important)
        cls.index = search.load_index(cls.dir)
        cls.url_mapping = search.load_url_mapping(cls.dir / 'url_mapping.jsonl')

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def rank(self, query):
        tokens = search.process_query(query)
        ids = search.boolean_and_search(tokens, self.index)
        return search.rank_results(
            tokens, ids, self.index, len(self.docs), self.url_mapping
        )

    def test_ngrams_are_in_fixture(self):
        key = make_ngram_key(search.process_query("red fox"))
        postings = search.get_postings(self.index, key)
        self.assertEqual([p[0] for p in postings], [0])

    def test_exact_phrase_beats_scattered_terms(self):
        ranked = self.rank("red fox")
        self.assertEqual(ranked[0][0], 0)   # phrase doc first
        self.assertEqual(ranked[1][0], 1)

    def test_important_tag_breaks_tie(self):
        # docs 2 and 3 are word-for-word identical; only the tag differs
        ranked = self.rank("zebra")
        ids = [doc_id for doc_id, score in ranked]
        self.assertLess(ids.index(2), ids.index(3))

    def test_scores_sorted_descending(self):
        ranked = self.rank("red fox")
        scores = [score for _, score in ranked]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_no_token_fetched_from_disk_twice(self):
        calls = []
        original = search.get_postings

        def counting_get_postings(index, token):
            calls.append(token)
            return original(index, token)

        search.get_postings = counting_get_postings
        try:
            search.execute_query(
                "red fox", self.index, self.url_mapping, len(self.docs), None
            )
        finally:
            search.get_postings = original   # always restore, even on failure

        self.assertEqual(len(calls), len(set(calls)),
                         f"duplicate disk reads: {calls}")

if __name__ == "__main__":
    unittest.main(verbosity=2)