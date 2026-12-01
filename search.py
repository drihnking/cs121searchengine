"""
loads the JSON index from main.py, normalizes queries with the indexer's own tokenizer,
and shows individual term postings. includes boolean AND retrieval, ranking, and displaying
matching URLs are also implemented here.

To run this file:
- Keep it in the same folder as main.py
- python search.py or python search.py index_output
"""

import json
import sys
import math
import time

from pathlib import Path
from functools import lru_cache
from main import tokenize_and_stem, make_ngram_key
from urllib.parse import urlsplit, unquote
from search_extras import load_extras, rerank_with_links
from collections import OrderedDict
from threading import Lock
from heapq import heappush, heapreplace

try:
    import orjson
except ImportError:
    orjson = None

IMPORTANT_TAG_BOOST = 2

def load_index(index_dir: Path) -> dict:
    """
    load token offsets without loading all postings into memory.
    """
    lexicon_path = index_dir / 'lexicon.jsonl'
    index_path = index_dir / 'inverted_index.jsonl'

    offsets = {}
    large_terms = []
    previous_token = None
    previous_offset = 0

    def track_large_term(token, byte_count):
        # limit the startup cache to large ordinary word posting lists
        if token.startswith('__ng') or byte_count < 128 * 1024:
            return
        item = (byte_count, token)
        if len(large_terms) < 64:
            heappush(large_terms, item)
        elif item > large_terms[0]:
            heapreplace(large_terms, item)

    with lexicon_path.open('r', encoding='utf-8') as file:
        for line in file:
            record = orjson.loads(line) if orjson is not None else json.loads(line)
            token, offset = record['token'], record['offset']
            offsets[token] = offset
            if previous_token is not None:
                track_large_term(previous_token, offset - previous_offset)
            previous_token, previous_offset = token, offset

    # fail early when the index data is missing instead of returning empty search results
    if not index_path.is_file():
        raise FileNotFoundError(f'Missing index: {index_path}')
    index = {
        'path': index_path,
        'offsets': offsets
    }

    # use lexicon offsets to identify the largest word postings generically
    # preload only a small bounded subset rather than the whole disk index
    if index_path.stat().st_size > 64 * 1024 * 1024:
        # the final token has no successor offset
        if previous_token is not None:
            track_large_term(previous_token, index_path.stat().st_size - previous_offset)
        hot = prepare_common_postings_cache(index)
        budget = 24 * 1024 * 1024
        used = 0
        for byte_count, token in sorted(large_terms, reverse=True):
            if token in hot or used + byte_count > budget:
                continue
            hot[token] = get_postings(index, token)
            used += byte_count

    return index

def load_url_mapping(mapping_path: Path) -> dict:
    """
    load document ids and their corresponding urls.
    """
    mapping = {}

    with mapping_path.open('r', encoding='utf-8') as file:
        for line in file:
            record = json.loads(line)
            mapping[str(record['doc_id'])] = record['url']

    return mapping

def process_query(query: str) -> list[str]:
    """
    Apply the same lowercase alphanumeric tokenization and stemming in main.py to the query.
    """
    return tokenize_and_stem(query)

# reuse smaller decoded posting lists across searches
_shared_postings = OrderedDict()
_shared_postings_lock = Lock()
_shared_postings_limit = 16
_shared_postings_max_record = 512 * 1024

def get_postings(index: dict, token: str) -> list:
    """
    retrieve one token's postings directly from disk.
    returns (doc_id, tf, important_tf).
    """
    hot = index.get('_hot_postings')
    if hot is not None and token in hot:
        return hot[token]

    offset = index['offsets'].get(token)

    if offset is None:
        return []

    key = (str(index['path'].resolve()), offset, token)

    # reuse decoded postings if this token was recently searched
    with _shared_postings_lock:
        if key in _shared_postings:
            _shared_postings.move_to_end(key)
            return _shared_postings[key]

    with index['path'].open('rb') as file:
        file.seek(offset)
        line = file.readline()

    record = orjson.loads(line) if orjson is not None else json.loads(line)

    if record['token'] != token:
        raise ValueError(f'Incorrect index offset for {token}')

    # decode postings in their native list form to avoid copying each row
    # ranking and Boolean retrieval only read and unpack these sequences
    postings = record['postings']
    for posting in postings:
        if len(posting) == 3:
            posting.append([])

    # cache only smaller records to limit memory growth
    if len(line) <= _shared_postings_max_record:
        with _shared_postings_lock:
            if key not in _shared_postings:
                _shared_postings[key] = postings

                if len(_shared_postings) > _shared_postings_limit:
                    _shared_postings.popitem(last=False)

    return postings

def prepare_common_postings_cache(index):
    """preload a small set of frequent English postings outside query timing"""
    hot = index.setdefault('_hot_postings', {})
    for token in ('the', 'of', 'and'):
        if token in index['offsets'] and token not in hot:
            hot[token] = get_postings(index, token)
    return hot

def get_postings_cached(index: dict, token: str, cache: dict) -> list:
    """
    get_postings with a per-query cache: each token is read
    from disk at most once per query.
    """
    if token not in cache:
        cache[token] = get_postings(index, token)
    return cache[token]

# def boolean_and_search(tokens: list[str], index: dict) -> list[int]:
#     """
#     Returns a list of all the docIDs that match the query tokens
#     """
#     if not tokens:
#         return []

#     match = None
#     for token in tokens:
#         posting = get_postings(index, token)
#         doc_ids = [entry[0] for entry in posting]

#         if match is None:
#             match = doc_ids
#         else:
#             match = _intersect(match, doc_ids)

#         # If match does not contain any doc_ids that fufill the query, immediately return
#         if not match:
#             return []
        
#     return match

def boolean_and_search(tokens: list[str], index: dict, cache: dict = None) -> list[int]:
    """
    Returns a list of all the docIDs that match the query tokens.
    Fetches each unique token's postings once, then intersects
    the smallest posting lists first.
    """
    if not tokens:
        return []

    if cache is None:
        cache = {}

    unique_tokens = list(dict.fromkeys(tokens))

    # fetch all postings first; ranking will reuse them via the cache
    doc_id_lists = []
    for token in unique_tokens:
        postings = get_postings_cached(index, token, cache)

        # a term with no postings can never satisfy AND
        if not postings:
            return []

        doc_id_lists.append([entry[0] for entry in postings])

    # starting with the smallest list 
    doc_id_lists.sort(key=len)

    match = doc_id_lists[0]
    for doc_ids in doc_id_lists[1:]:
        match = _intersect(match, doc_ids)
        if not match:
            return []

    return match

def _intersect(p1: list[int], p2: list[int]) -> list[int]:
    """
    Compares two postings and returns a list of their matching docIDs
    """
    # use c-level set membership while preserving ascending document order
    if len(p1) > len(p2):
        p1, p2 = p2, p1
    lookup = set(p2)
    return [doc_id for doc_id in p1 if doc_id in lookup]

def display_results(doc_ids: list[int], url_mapping: dict):
    """
    Takes a list of docIds and prints its respectively mapped URL
    """
    if not doc_ids:
        print('No results.')
        return

    i=1
    for doc_id in doc_ids[:5]:
        url = url_mapping.get(str(doc_id))

        if url is not None:
            print(f'{i}. {url}')
            i+=1
# ---------------------------------------------------------
# TF - IDF
# ---------------------------------------------------------

@lru_cache(maxsize=16384)
def calculate_tfidf(tf, important_tf, df, total_docs):
    """
    calculate weighted tf-idf with saturated term frequencies.
    prevent repetitive documents from dominating the results.
    """
    if tf <= 0 or df <= 0:
        return 0.0

    # cap repeated terms to reduce excessive frequency effects
    regular_tf = min(tf, 20)
    important_tf = min(important_tf, 5)

    weighted_tf = (
        regular_tf +
        IMPORTANT_TAG_BOOST * important_tf
    )

    tf_weight = 1 + math.log10(weighted_tf)

    idf = 1 + math.log10(
        (total_docs + 1) / (df + 1)
    )

    return tf_weight * idf

@lru_cache(maxsize=50000)
def get_url_tokens(url):
    """
    cache the processed url path so it does not need
    to be tokenized again for repeated searches
    """
    parsed = urlsplit(url)
    path = unquote(parsed.path).lower()

    path_tokens = tuple(
        process_query(path.replace('-', ' ').replace('_', ' '))
    )

    return path_tokens, frozenset(path_tokens)

def prepare_url_cache(url_mapping):
    """
    process indexed urls once so searches can reuse their tokens
    """
    for url in url_mapping.values():
        get_url_tokens(url)

def calculate_url_boost(query_tokens, url):
    """
    reward urls containing query terms or a query phrase.
    """
    # reuse the processed url when it is already cached
    path_tokens, url_tokens = get_url_tokens(url)

    unique_terms = set(query_tokens)
    matches = len(unique_terms & url_tokens)

    # more matching terms in the url means greater relevance
    boost = 2.0 * matches

    # reward paths containing the full query phrase
    phrase = "-".join(query_tokens)
    stemmed_path = "-".join(path_tokens)

    if phrase and phrase in stemmed_path:
        boost += 5.0

    return boost

def count_exact_phrases(query_tokens, positions_by_token):
    """
    count occurrences where every query term appears
    consecutively and in the correct order.
    """
    if len(query_tokens) < 2:
        return 0

    position_lists = [
        positions_by_token.get(token, [])
        for token in query_tokens
    ]

    # a phrase cannot exist if any of its words is missing
    if any(not positions for positions in position_lists):
        return 0

    # start with the least frequent query word to reduce comparisons
    anchor = min(
        range(len(position_lists)),
        key=lambda i: len(position_lists[i])
    )

    position_sets = [
        set(positions) if i != anchor else None
        for i, positions in enumerate(position_lists)
    ]

    count = 0

    for position in position_lists[anchor]:
        # check where the other words should appear relative to the anchor
        if all(
            position + i - anchor in position_sets[i]
            for i in range(len(query_tokens))
            if i != anchor
        ):
            count += 1

    return count

def rank_results(
    query_tokens,
    matching_doc_ids,
    index,
    total_docs,
    url_mapping,
    cache=None
):
    """
    combine weighted tf-idf, url matching,
    n-gram matching, and exact phrase matching.
    """
    if not matching_doc_ids:
        return []

    if cache is None:
        cache = {}

    unique_tokens = list(dict.fromkeys(query_tokens))

    scores = {
        doc_id: 0.0
        for doc_id in matching_doc_ids
    }

    # for long queries, an exact phrase must contain every 3-gram
    # prune positional work only for complete, nonrepeating n-gram queries
    if len(query_tokens) > 3:
        if len(unique_tokens) == len(query_tokens):
            trigram_lists = [
                get_postings_cached(index, make_ngram_key(query_tokens[i:i + 3]), cache)
                for i in range(len(query_tokens) - 2)
            ]
            if all(trigram_lists):
                smallest = min(trigram_lists, key=len)
                document_positions = {
                    row[0]: {} for row in smallest if row[0] in scores
                }
            else:
                # preserve phrase scoring for indexes without complete n-grams
                document_positions = {doc_id: {} for doc_id in matching_doc_ids}
        else:
            document_positions = {doc_id: {} for doc_id in matching_doc_ids}
    else:
        document_positions = None

    # 1. existing weighted tf-idf
    for token in unique_tokens:
        postings = get_postings_cached(index, token, cache)
        df = len(postings)

        for doc_id, tf, important_tf, positions in postings:
            if doc_id not in scores:
                continue

            scores[doc_id] += calculate_tfidf(
                tf,
                important_tf,
                df,
                total_docs
            )

            if document_positions is not None and doc_id in document_positions:
                document_positions[doc_id][token] = positions

    # 2. 2-gram and 3-gram matching
    for n in (2, 3):
        for i in range(len(query_tokens) - n + 1):
            ngram = make_ngram_key(query_tokens[i:i + n])
            postings = get_postings_cached(index, ngram, cache)
            df = len(postings)

            for doc_id, tf, important_tf, positions in postings:
                if doc_id not in scores:
                    continue

                ngram_score = calculate_tfidf(
                    tf,
                    0,
                    df,
                    total_docs
                )

                scores[doc_id] += 1.5 * ngram_score

    # 3. positional exact phrase matching
    if 2 <= len(query_tokens) <= 3:
        # existing n-gram frequencies are exact consecutive phrase counts
        phrase_key = make_ngram_key(query_tokens)
        for doc_id, tf, important_tf, positions in get_postings_cached(index, phrase_key, cache):
            if doc_id in scores and tf > 0:
                scores[doc_id] += 5.0 + 2.0 * min(tf, 5)
    elif len(query_tokens) > 3:
        # only documents containing a required 3-gram can contain the phrase
        for doc_id, positions in document_positions.items():
            phrase_count = count_exact_phrases(query_tokens, positions)
            if phrase_count > 0:
                scores[doc_id] += (
                    5.0 + 2.0 * min(phrase_count, 5)
                )

    # 4. preserve existing url boosting
    # calculate query-wide values once instead of for every matching document
    query_terms = set(unique_tokens)
    query_phrase = "-".join(unique_tokens)
    for doc_id in scores:
        url = url_mapping.get(str(doc_id), "")
        path_tokens, url_tokens = get_url_tokens(url)
        boost = 2.0 * len(query_terms & url_tokens)
        if query_phrase and query_phrase in "-".join(path_tokens):
            boost += 5.0
        scores[doc_id] += boost

    return sorted(
        scores.items(),
        key=lambda item: (-item[1], item[0])
    )

def display_ranked_results(ranked_results: list, url_mapping: dict):
    """
    Display the top 5 documents ranked by combined relevance.
    """

    if not ranked_results:
        print("No matching documents found.")
        return

    print("\nTop 5 Ranked Search Results:\n")

    for rank, (doc_id, score) in enumerate(ranked_results[:5], start=1):
        url = url_mapping.get(str(doc_id), "URL not found")

        print(f"{rank}. {url}")
        print(f"   Relevance Score: {score:.4f}\n")


def execute_query(query, index, url_mapping, total_docs, extras=None):
    """Shared search entry point for terminal and web GUI."""
    tokens = process_query(query)
    if not tokens:
        return 0, []

    cache = {}
    matching_ids = boolean_and_search(tokens, index, cache)
    if not matching_ids:
        return 0, []
    ranked = rank_results(tokens, matching_ids, index, total_docs, url_mapping, cache)
    ranked = rerank_with_links(tokens, ranked, extras)
    return len(matching_ids), ranked[:5]


def search_loop(index, url_mapping, total_docs, extras=None):
    """
    accept queries and display the top five ranked matches.
    """
    print("Search engine ready. Type 'exit' to quit.")

    while True:
        try:
            query = input("Search query: ").strip()

        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if query.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        tokens = process_query(query)

        if not tokens:
            print("Please enter a valid query.")
            continue

        start = time.perf_counter()

        match_count, ranked_results = execute_query(
            query, index, url_mapping, total_docs, extras
        )

        elapsed_ms = (time.perf_counter() - start) * 1000
        print(f"Response time: {elapsed_ms:.2f} ms")

        if not match_count:
            print("No matching documents found.")
            continue
        print(f"\nFound {match_count} matching documents.")
        display_ranked_results(ranked_results, url_mapping)

def main():
    if len(sys.argv) > 2:
        raise SystemExit(
            "Usage: python search.py [index_output_directory]"
        )

    output_dir = (
        Path(sys.argv[1])
        if len(sys.argv) == 2
        else Path('index_output')
    )

    # load the lexicon and url mapping
    index = load_index(output_dir)

    url_mapping = load_url_mapping(
        output_dir / 'url_mapping.jsonl'
    )

    # read the original document count from milestone 1
    with (output_dir / 'index_stats.json').open(
        'r', encoding='utf-8'
    ) as file:
        stats = json.load(file)

    total_docs = stats['documents']

    print(f"Loaded {len(index['offsets']):,} tokens")
    print(f"Loaded {len(url_mapping):,} URLs")

    extras = load_extras(output_dir, total_docs)
    if extras:
        print("Loaded PageRank, HITS graph, and anchor-text index")
    else:
        print("Link analysis files not found; using existing ranking")
    search_loop(index, url_mapping, total_docs, extras)

if __name__ == '__main__':
    main()
