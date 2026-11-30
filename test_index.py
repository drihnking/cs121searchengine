import unittest
import json

from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from main import (
    tokenize_and_stem,
    parse_file,

    compute_simhash,
    hamming_distance,
    compute_sha_256_hash,
    find_files,
    compute_sha_256_hash,
    find_files,

    save_partial,
    build_index,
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

    #------------------- DUPLICATE DETECTION -------------------#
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

    def test_compute_sha_256_hash_returns_hash(self):
        tokens = ["comput", "scienc"]
        self.assertEqual(compute_sha_256_hash(tokens), "16c8c84090a7aed6e2936f73832d0fab257d6fd301fb78ec606459c45fe29b7f")

    def test_find_file_rejects_repeat_urls(self):
        stats = {
            'files_seen': 0,
            'documents': 0,
            'duplicate_urls_skipped': 0,
            'near_duplicates_skipped': 0,
            'exact_duplicates_skipped': 0,
            'invalid_files': 0
        }
        pages = [
            {
                "url": "https://cs.ics.uci.edu/0",
                "content": "<h1>Computer Science</h1>"
            },
            {
                "url": "https://cs.ics.uci.edu/0",
                "content": "<h1>Computer Engineering</h1>"
            }
        ]

        with TemporaryDirectory() as temp_dir:
            for i, page in enumerate(pages):
                path = Path(temp_dir) / f"{i}.json"
                path.write_text(json.dumps(page), encoding="utf-8")
            documents = list(find_files(Path(temp_dir), stats))

            self.assertEqual(len(documents), 1)
            self.assertEqual(stats['duplicate_urls_skipped'], 1)
            self.assertEqual(stats['exact_duplicates_skipped'], 0)
            self.assertEqual(stats['near_duplicates_skipped'], 0)

    def test_find_file_rejects_near_duplicates(self):
        stats = {
            'files_seen': 0,
            'documents': 0,
            'duplicate_urls_skipped': 0,
            'near_duplicates_skipped': 0,
            'exact_duplicates_skipped': 0,
            'invalid_files': 0
        }
        pages = [
            {
                "url": "https://cs.ics.uci.edu/0",
                "content": "Computer science and software engineering. " * 20
            },
            {
                "url": "https://cs.ics.uci.edu/1",
                "content": "Computer science and software engineering. " * 20 + "Programming."
            }
        ]

        with TemporaryDirectory() as temp_dir:
            for i, page in enumerate(pages):
                path = Path(temp_dir) / f"{i}.json"
                path.write_text(json.dumps(page), encoding="utf-8")
            documents = list(find_files(Path(temp_dir), stats))

            self.assertEqual(len(documents), 1)
            self.assertEqual(stats['duplicate_urls_skipped'], 0)
            self.assertEqual(stats['exact_duplicates_skipped'], 0)
            self.assertEqual(stats['near_duplicates_skipped'], 1)

    def test_find_file_rejects_exact_duplicates(self):
        stats = {
            'files_seen': 0,
            'documents': 0,
            'duplicate_urls_skipped': 0,
            'near_duplicates_skipped': 0,
            'exact_duplicates_skipped': 0,
            'invalid_files': 0
        }
        pages = [
            {
                "url": "https://cs.ics.uci.edu/0",
                "content": "<h1>Computer Science</h1>"
            },
            {
                "url": "https://cs.ics.uci.edu/1",
                "content": "<h1>Computer Science</h1>"
            }
        ]
        
        with TemporaryDirectory() as temp_dir:
            for i, page in enumerate(pages):
                path = Path(temp_dir) / f"{i}.json"
                path.write_text(json.dumps(page), encoding="utf-8")
            documents = list(find_files(Path(temp_dir), stats))

            self.assertEqual(len(documents), 1)
            self.assertEqual(documents[0]['url'], "https://cs.ics.uci.edu/0")
            self.assertEqual(stats['duplicate_urls_skipped'], 0)
            self.assertEqual(stats['near_duplicates_skipped'], 0)
            self.assertEqual(stats['exact_duplicates_skipped'], 1)

    def test_different_content_not_removed(self):
        stats = {
            'files_seen': 0,
            'documents': 0,
            'duplicate_urls_skipped': 0,
            'near_duplicates_skipped': 0,
            'exact_duplicates_skipped': 0,
            'invalid_files': 0
        }
        pages = [
            {
                "url": "https://cs.ics.uci.edu/0",
                "content": "<h1>Computer Science</h1>"
            },
            {
                "url": "https://cs.ics.uci.edu/1",
                "content": "<h1>Computer Engineering</h1>"
            }
        ]

        with TemporaryDirectory() as temp_dir:
            for i, page in enumerate(pages):
                path = Path(temp_dir) / f"{i}.json"
                path.write_text(json.dumps(page), encoding="utf-8")
            documents = list(find_files(Path(temp_dir), stats))

            self.assertEqual(len(documents), 2)
            self.assertEqual(stats['exact_duplicates_skipped'], 0)
    def test_compute_sha_256_hash_returns_hash(self):
        tokens = ["comput", "scienc"]
        self.assertEqual(compute_sha_256_hash(tokens), "16c8c84090a7aed6e2936f73832d0fab257d6fd301fb78ec606459c45fe29b7f")

    def test_find_file_rejects_repeat_urls(self):
        stats = {
            'files_seen': 0,
            'documents': 0,
            'duplicate_urls_skipped': 0,
            'near_duplicates_skipped': 0,
            'exact_duplicates_skipped': 0,
            'invalid_files': 0
        }
        pages = [
            {
                "url": "https://cs.ics.uci.edu/0",
                "content": "<h1>Computer Science</h1>"
            },
            {
                "url": "https://cs.ics.uci.edu/0",
                "content": "<h1>Computer Engineering</h1>"
            }
        ]

        with TemporaryDirectory() as temp_dir:
            for i, page in enumerate(pages):
                path = Path(temp_dir) / f"{i}.json"
                path.write_text(json.dumps(page), encoding="utf-8")
            documents = list(find_files(Path(temp_dir), stats))

            self.assertEqual(len(documents), 1)
            self.assertEqual(stats['duplicate_urls_skipped'], 1)
            self.assertEqual(stats['exact_duplicates_skipped'], 0)
            self.assertEqual(stats['near_duplicates_skipped'], 0)

    def test_find_file_rejects_near_duplicates(self):
        stats = {
            'files_seen': 0,
            'documents': 0,
            'duplicate_urls_skipped': 0,
            'near_duplicates_skipped': 0,
            'exact_duplicates_skipped': 0,
            'invalid_files': 0
        }
        pages = [
            {
                "url": "https://cs.ics.uci.edu/0",
                "content": "Computer science and software engineering. " * 20
            },
            {
                "url": "https://cs.ics.uci.edu/1",
                "content": "Computer science and software engineering. " * 20 + "Programming."
            }
        ]

        with TemporaryDirectory() as temp_dir:
            for i, page in enumerate(pages):
                path = Path(temp_dir) / f"{i}.json"
                path.write_text(json.dumps(page), encoding="utf-8")
            documents = list(find_files(Path(temp_dir), stats))

            self.assertEqual(len(documents), 1)
            self.assertEqual(stats['duplicate_urls_skipped'], 0)
            self.assertEqual(stats['exact_duplicates_skipped'], 0)
            self.assertEqual(stats['near_duplicates_skipped'], 1)

    def test_find_file_rejects_exact_duplicates(self):
        stats = {
            'files_seen': 0,
            'documents': 0,
            'duplicate_urls_skipped': 0,
            'near_duplicates_skipped': 0,
            'exact_duplicates_skipped': 0,
            'invalid_files': 0
        }
        pages = [
            {
                "url": "https://cs.ics.uci.edu/0",
                "content": "<h1>Computer Science</h1>"
            },
            {
                "url": "https://cs.ics.uci.edu/1",
                "content": "<h1>Computer Science</h1>"
            }
        ]
        
        with TemporaryDirectory() as temp_dir:
            for i, page in enumerate(pages):
                path = Path(temp_dir) / f"{i}.json"
                path.write_text(json.dumps(page), encoding="utf-8")
            documents = list(find_files(Path(temp_dir), stats))

            self.assertEqual(len(documents), 1)
            self.assertEqual(documents[0]['url'], "https://cs.ics.uci.edu/0")
            self.assertEqual(stats['duplicate_urls_skipped'], 0)
            self.assertEqual(stats['near_duplicates_skipped'], 0)
            self.assertEqual(stats['exact_duplicates_skipped'], 1)

    def test_different_content_not_removed(self):
        stats = {
            'files_seen': 0,
            'documents': 0,
            'duplicate_urls_skipped': 0,
            'near_duplicates_skipped': 0,
            'exact_duplicates_skipped': 0,
            'invalid_files': 0
        }
        pages = [
            {
                "url": "https://cs.ics.uci.edu/0",
                "content": "<h1>Computer Science</h1>"
            },
            {
                "url": "https://cs.ics.uci.edu/1",
                "content": "<h1>Computer Engineering</h1>"
            }
        ]

        with TemporaryDirectory() as temp_dir:
            for i, page in enumerate(pages):
                path = Path(temp_dir) / f"{i}.json"
                path.write_text(json.dumps(page), encoding="utf-8")
            documents = list(find_files(Path(temp_dir), stats))

            self.assertEqual(len(documents), 2)
            self.assertEqual(stats['exact_duplicates_skipped'], 0)

    #------------------- INDEX CONSTRUCTION -------------------#
    def test_build_index_creates_partial_indexes(self):
        documents = [
            {
                "url": f"https://cs.ics.uci.edu/{i}",
                "tokens": ["comput", "scienc"],
                "important_tokens": ["comput"]
            }
            for i in range(5)
        ]
        stats = {}

        with TemporaryDirectory() as temp_dir:
            build_index(documents, temp_dir, stats, chunk_docs=2)
            self.assertEqual(stats["partial_indexes_written"], 3)

    def test_merge_partials_preserves_postings_and_tf(self):
        documents = [
            {
                "url": "https://cs.ics.uci.edu/0",
                "tokens": ["comput", "scienc", "comput"],
                "important_tokens": ["comput"]
            },
            {
                "url": "https://cs.ics.uci.edu/1",
                "tokens": ["comput", "code"],
                "important_tokens": ["code"]
            },
            {
                "url": "https://cs.ics.uci.edu/2",
                "tokens": ["scienc", "comput", "scienc"],
                "important_tokens": ["scienc"]
            }
        ]
        stats = {}

        with TemporaryDirectory() as temp_dir:
            build_index(documents, temp_dir, stats, chunk_docs=1)
            self.assertEqual(stats["partial_indexes_written"], 3)

            path = Path(temp_dir) / "inverted_index.jsonl"

            with path.open("r", encoding="utf-8") as file:
                inverted_index = {}
                for line in file:
                    record = json.loads(line)
                    inverted_index[record["token"]] = record["postings"]

            self.assertEqual(inverted_index, {
                "code": [[1, 1, 1, [1]]],
                "comput": [
                    [0, 2, 1, [0, 2]],
                    [1, 1, 0, [0]],
                    [2, 1, 0, [1]]
                ],
                "scienc": [
                    [0, 1, 0, [1]],
                    [2, 2, 1, [0, 2]]
                ],
                "__ng2__:comput|scienc": [
                    [0, 1, 0, []],
                    [2, 1, 0, []]
                ],
                "__ng2__:scienc|comput": [
                    [0, 1, 0, []],
                    [2, 1, 0, []]
                ],
                "__ng2__:comput|code": [[1, 1, 0, []]],
                "__ng3__:comput|scienc|comput": [[0, 1, 0, []]],
                "__ng3__:scienc|comput|scienc": [[2, 1, 0, []]]
            })

    def test_build_index_inverted_index_never_held_in_memory(self):
        documents = [
            {
                "url": f"https://cs.ics.uci.edu/{i}",
                "tokens": ["comput"],
                "important_tokens": []
            }
            for i in range(6)
        ]
        stats = {}

        def check_partial(inverted_index, path):
            """Check if only the MOST RECENT chunk has been indexed"""
            self.assertEqual(len(inverted_index["comput"]), 2)
            save_partial(inverted_index, path)

        with TemporaryDirectory() as temp_dir:
            with patch("main.save_partial", side_effect=check_partial):
                build_index(documents, temp_dir, stats, chunk_docs=2)

    def test_document_ids_match_url_mapping(self):
        documents = [
            {
                "url": "https://cs.ics.uci.edu/0",
                "tokens": ["comput"],
                "important_tokens": []
            },
            {
                "url": "https://cs.ics.uci.edu/1",
                "tokens": ["scienc"],
                "important_tokens": []
            },
            {
                "url": "https://cs.ics.uci.edu/2",
                "tokens": ["comput"],
                "important_tokens": []
            }
        ]
        stats = {}

        with TemporaryDirectory() as temp_dir:
            build_index(documents, temp_dir, stats, chunk_docs=1)

            url_path = Path(temp_dir) / "url_mapping.jsonl"
            url_mapping = {}
            with url_path.open("r", encoding="utf-8") as file:
                for line in file:
                    record = json.loads(line)
                    url_mapping[record["doc_id"]] = record["url"]
            self.assertEqual(url_mapping, {
                0: "https://cs.ics.uci.edu/0",
                1: "https://cs.ics.uci.edu/1",
                2: "https://cs.ics.uci.edu/2"
            })

            index_path = Path(temp_dir) / "inverted_index.jsonl"
            token_urls = {}
            with index_path.open("r", encoding="utf-8") as file:
                for line in file:
                    record = json.loads(line)
                    token_urls[record["token"]] = [
                        url_mapping[posting[0]]
                        for posting in record["postings"]
                    ]
            self.assertEqual(token_urls, {
                "comput": [
                    "https://cs.ics.uci.edu/0",
                    "https://cs.ics.uci.edu/2"
                ],
                "scienc": [
                    "https://cs.ics.uci.edu/1"
                ]
            })
            
    def test_lexicon_offsets_locate_correct_postings_in_inverted_index(self):
        documents = [
            {
                "url": "https://cs.ics.uci.edu/0",
                "tokens": ["comput", "comput"],
                "important_tokens": []
            },
            {
                "url": "https://cs.ics.uci.edu/1",
                "tokens": ["scienc"],
                "important_tokens": []
            }
        ]
        stats = {}

        with TemporaryDirectory() as temp_dir:
            build_index(documents, temp_dir, stats, chunk_docs=1)

            lexicon_path = Path(temp_dir) / "lexicon.jsonl"
            index_path = Path(temp_dir) / "inverted_index.jsonl"

            postings = {}

            with lexicon_path.open("r", encoding="utf-8") as lexicon_file:
                with index_path.open("rb") as index_file:
                    for line in lexicon_file:
                        entry = json.loads(line)
                        index_file.seek(entry["offset"])
                        record = json.loads(index_file.readline())

                        self.assertEqual(record["token"], entry["token"])
                        postings[entry["token"]] = record["postings"]

            self.assertEqual(postings, {
                "comput": [[0, 2, 0, [0, 1]]],
                "scienc": [[1, 1, 0, [0]]],
                "__ng2__:comput|comput": [[0, 1, 0, []]]
            })


if __name__ == "__main__":
    unittest.main()