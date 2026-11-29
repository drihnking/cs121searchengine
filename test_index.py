"""
REQUIRED DEVELOPMENT AND TESTING:

- [ ] Verify document IDs are consistent with url_mapping.jsonl.
- [ ] Verify lexicon offsets correctly locate postings in inverted_index.jsonl.

- [ ] Verify at least 3 partial indexes are written to disk during indexing.
- [ ] Verify partial-index merging preserves all postings and term frequencies.
- [ ] Confirm the complete inverted index is never held in memory.
- [ ] Record indexing runtime and peak memory consumption.

- [ ] Fix any indexing or memory problems discovered during testing.

REMAINING EXTRA CREDIT:

- [ ] [EC +1] Implement exact content-duplicate detection using SHA-256.
- [ ] Add a set of previously seen content hashes in find_files().
- [ ] Skip documents with identical content, even when their URLs differ.
- [ ] Track exact_duplicates_skipped separately from near_duplicates_skipped.
- [ ] Test identical content with different URLs.
- [ ] Test that different content is not incorrectly removed.
- [ ] Rebuild the final index after changing duplicate filtering.
"""

import unittest
import json

from io import StringIO
from pathlib import Path

from main import (
    tokenize_and_stem,
    parse_file,

    compute_simhash,
    hamming_distance,

    build_index,
    find_files,
    merge_partials
)

class TestIndex(unittest.TestCase):
    #------------------- PARSING -------------------#
    def test_tokenize_and_stem(self):
        tokens = tokenize_and_stem("coding, .code CODES")
        self.assertEqual(tokens, ["code", "code", "code"])

    def test_parse_file_for_valid_file(self):
        page = {
            "url": "https://cs.ics.uci.edu/#3",
            "content": """
                <html>
                    <title>Computer Science</title>
                    <body>
                        <p>We love computer science.</p>
                    </body>
                </html>
            """
        }
        document = parse_file(StringIO(json.dumps(page)))
        self.assertEqual(document["url"], "https://cs.ics.uci.edu/")
        self.assertEqual(document["tokens"], ["comput", "scienc", "we", "love", "comput", "scienc"])
        self.assertEqual(document["important_tokens"], ["comput", "scienc"])

    def test_parse_file_rejects_invalid_file(self):
        page = [
            {
                "url": "https://cs.ics.uci.edu/#3",
                "content": "<title>Computer</title>"
            }
        ]
        with self.assertRaises(ValueError):
            parse_file(StringIO(json.dumps(page)))

    def test_parse_file_rejects_invalid_content(self):
        page = {
                "url": "https://cs.ics.uci.edu/#3",
                "content": 1029387849
            }
        with self.assertRaises(ValueError):
            parse_file(StringIO(json.dumps(page)))

    def test_parse_file_handles_malformed_html(self):
        page = {
            "url": "https://cs.ics.uci.edu/",
            "content": """
                <html>
                    <body>
                        <h1>Computer Science</h1>
                        <p>We love <strong>computer science.
                    </body>
                </html>
            """
        }
        document = parse_file(StringIO(json.dumps(page)))
        self.assertEqual(document["tokens"], ["comput", "scienc", "we", "love", "comput", "scienc"])
        self.assertEqual(document["important_tokens"], ["comput", "scienc", "comput", "scienc"])

    def test_parse_file_handles_large_files(self):
        page = {
            "url": "https://cs.ics.uci.edu/",
            "content": """
                <h1>Computer Science</h1>
                <p>We love computer science.</p>
            """ * 100000
        }
        document = parse_file(StringIO(json.dumps(page)))
        self.assertEqual(document["tokens"], ["comput", "scienc", "we", "love", "comput", "scienc"] * 100000)
        self.assertEqual(document["important_tokens"], ["comput", "scienc"] * 100000)

    def test_parse_file_does_not_index_scripts_and_styles(self):
        page = {
            "url": "https://cs.ics.uci.edu/#3",
            "content": """
                <h1>Computer Science</h1>
                <script>javascript</script>
                <style>background</style>
            """
        }
        document = parse_file(StringIO(json.dumps(page)))
        self.assertEqual(document["tokens"], ["comput", "scienc"])

    def test_parse_file_stores_important_tags(self):
        page = {
            "url": "https://cs.ics.uci.edu/#3",
            "content": """
                <title>Computer</title>
                <h1>Computer Science</h1>
                <p>We love computer science.</p>
                <b>Science</b>
            """
        }
        document = parse_file(StringIO(json.dumps(page)))
        self.assertEqual(document["tokens"], ["comput", "comput", "scienc", "we", "love", "comput", "scienc", "scienc"])
        self.assertEqual(document["important_tokens"], ["comput", "comput", "scienc", "scienc"])

    def test_parse_file_does_not_recount_nested_important_tags(self):
        page = {
            "url": "https://cs.ics.uci.edu/#3",
            "content": """
                <h1>Computer <b>Science</b></h1>
                <p>Computer Science</p>
            """
        }
        document = parse_file(StringIO(json.dumps(page)))
        self.assertEqual(document["tokens"], ["comput", "scienc", "comput", "scienc"])
        self.assertEqual(document["important_tokens"], ["comput", "scienc"])

    #------------------- DUPLICATE CHECKING -------------------#
    def test_compute_simhash_requires_at_least_three_tokens(self):
        tokens = ["computer", "science"]
        self.assertIsNone(compute_simhash(tokens))

    def test_compute_simhash_returns_64_bit_int(self):
        tokens = ["we", "love", "computer", "science"]
        self.assertEqual(compute_simhash(tokens), 136_9800_8263_7511_1168)

    def test_identical_documents_have_same_simhashes(self):
        tokens1 = ["we", "love", "computer", "science"]
        tokens2 = ["we", "love", "computer", "science"]
        self.assertEqual(hamming_distance(compute_simhash(tokens1), compute_simhash(tokens2)), 0)


if __name__ == "__main__":
    unittest.main()