import json
import re
import sys
import hashlib
import argparse
import heapq
import os 
import tempfile
import time
try:
    import resource
except ImportError:
    resource = None

from pathlib import Path
from bs4 import BeautifulSoup
from nltk.stem import PorterStemmer
from collections import defaultdict, Counter
from itertools import groupby
from functools import lru_cache

STEMMER = PorterStemmer()
TOKEN_PATTERN = re.compile(r'[a-zA-Z0-9]+')
IMPORTANT_TAGS = ('title', 'h1', 'h2', 'h3', 'b', 'strong')

# implement near & exact duplicate w/ simhash 64-bit
SIMHASH_BITS = 64
SIMHASH_THRESHOLD = 3
SIMHASH_BANDS = 4
MIN_NEAR_DUP_TOKENS = 50

def compute_simhash(tokens):
    """
    calculate a 64-bit simhash using sampled 3-word shingles.
    sampling limits the work required for very large pages.
    """
    if len(tokens) < 3:
        return None

    max_shingles = 2000

    # sample shingles across the entire document
    possible_shingles = len(tokens) - 2
    step = max(
        1,
        (possible_shingles + max_shingles - 1) // max_shingles
    )

    shingles = Counter(
        (tokens[i], tokens[i + 1], tokens[i + 2])
        for i in range(0, possible_shingles, step)
    )

    weights = [0] * SIMHASH_BITS

    for shingle, frequency in shingles.items():
        text = " ".join(shingle).encode("utf-8")

        digest = hashlib.blake2b(
            text, digest_size=8
        ).digest()

        value = int.from_bytes(digest, "big")

        for bit in range(SIMHASH_BITS):
            if value & (1 << bit):
                weights[bit] += frequency
            else:
                weights[bit] -= frequency

    fingerprint = 0

    for bit, weight in enumerate(weights):
        if weight > 0:
            fingerprint |= (1 << bit)

    return fingerprint


def hamming_distance(hash1, hash2):
    """
    count the number of different bits.
    """
    return (hash1 ^ hash2).bit_count()

def compute_sha_256_hash(tokens):
    """
    computes the 256-bit hash using SHA-256.
    """
    # whitespace is normalized before hashing so spacing differences do not count as different content
    if isinstance(tokens, str):
        content = ' '.join(tokens.split())
    else:
        content = ' '.join(tokens)
    return hashlib.sha256(content.encode('utf-8')).hexdigest()

def find_files(p: Path, stats):
    """
    read documents one at a time and skip duplicate pages.
    yield accepted documents without storing all their tokens.
    """
    # track total parsing work separately from the rest of the indexing run
    parsing_time = 0 # tracks the time taken to parse every document

    seen_urls = set()
    seen_content_hashes = set()
    fingerprints = []
    bands = defaultdict(set)

    mask = (1 << 16) - 1

    for root, directories, filenames in os.walk(p):
        # make document processing order reproducible
        directories.sort()

        for filename in sorted(filenames):
            if not filename.lower().endswith('.json'):
                continue

            path = Path(root) / filename
            stats['files_seen'] += 1

            try:
                start = time.perf_counter() # timer

                document = read_file(path)

                parsing_time += time.perf_counter() - start

                url = document['url']

                if not url:
                    stats['invalid_files'] += 1
                    continue

                # reject repeated urls
                if url in seen_urls:
                    stats['duplicate_urls_skipped'] += 1
                    continue

                tokens = document['tokens']

                # exact duplicate content check
                # the hash checks for identical page text even if the urls differ
                content_hash = document.get('content_hash') or compute_sha_256_hash(tokens)
                if content_hash in seen_content_hashes:
                    stats['exact_duplicates_skipped'] += 1
                    seen_urls.add(url)
                    continue
                # only unique content moves on to the simhash comparison
                seen_content_hashes.add(content_hash)

                # similar content check
                fingerprint = None
                match_id = None
                if len(tokens) >= MIN_NEAR_DUP_TOKENS:
                    fingerprint = compute_simhash(tokens)

                    candidates = set()

                    # find previously accepted documents
                    # with at least one matching hash band
                    for band_id in range(SIMHASH_BANDS):
                        value = (
                            fingerprint >> (band_id * 16)
                        ) & mask

                        candidates.update(
                            bands.get((band_id, value), set())
                        )

                    # verify candidates using full hamming distance
                    for candidate_id in sorted(candidates):
                        if hamming_distance(
                            fingerprint,
                            fingerprints[candidate_id]
                        ) <= SIMHASH_THRESHOLD:
                            match_id = candidate_id
                            break

                if match_id is not None:
                    stats['near_duplicates_skipped'] += 1
                    seen_urls.add(url)
                    continue

                # assign the next accepted document id
                doc_id = len(fingerprints)

                seen_urls.add(url)
                fingerprints.append(fingerprint)

                # register the fingerprint in the band lookup
                if fingerprint is not None:
                    for band_id in range(SIMHASH_BANDS):
                        value = (
                            fingerprint >> (band_id * 16)
                        ) & mask

                        bands[(band_id, value)].add(doc_id)

                stats['documents'] += 1

                yield document

            except (OSError, ValueError, TypeError, UnicodeError) as exc:
                stats['invalid_files'] += 1
                print(f"Skipping {path}: {exc}", file=sys.stderr)
    
    print(f"Time taken to parse all documents: {parsing_time * 1000:.2f} ms\n")

def read_file(p: Path):
    """
    Opens and reads file, then parses HTML content.
    """
    with p.open('r', encoding = 'utf-8-sig') as file:
        return parse_file(file)

def parse_file(file):
    """
    Extract page data and deal with missing or malformed HTML
    """
    page = json.load(file)
    if not isinstance(page, dict):
        raise ValueError('Expected a JSON object containing page fields')

    url = page.get('url', '')
    html = page.get('content') or ''
    if not isinstance(html, str):
        raise ValueError('Page content must be a string')

    # use the lxml html parser
    soup = BeautifulSoup(html, 'lxml')

    # Scripts and styles are not visible page text; should not be indexed
    for tag in soup(['script', 'style', 'noscript', 'template']):
        tag.decompose()

    text = soup.get_text(separator = ' ', strip = True)
    tokens = tokenize_and_stem(text)

    # Keep important tokens separately
    important_tokens = []
    for tag in soup.find_all(IMPORTANT_TAGS):

        # avoid counting a child tag twice when its
        # parent is already an important tag
        if tag.find_parent(IMPORTANT_TAGS):
            continue

        important_tokens.extend(tokenize_and_stem(tag.get_text(' ', strip=True)))

    return {
        #'url_id': document_id, # To do: replace with stable numeric ID if necessary
        'url': url.split('#', 1)[0] if isinstance(url, str) else '',
        'tokens': tokens,
        'important_tokens': important_tokens,
        'content_hash': compute_sha_256_hash(text)
    }

@lru_cache(maxsize=100000)
def stem_token(token):
    """
    cache stemming results to avoid repeated calculations.
    """
    return STEMMER.stem(token)


def tokenize_and_stem(text: str) -> list[str]:
    """
    downcase, tokenize and stem all alphanumeric words.
    """
    tokens = TOKEN_PATTERN.findall(text.lower())
    return [stem_token(token) for token in tokens]

def make_ngram_key(tokens):
    """
    create a separate index key for a 2-gram or 3-gram.
    """
    return f"__ng{len(tokens)}__:" + "|".join(tokens)


def get_ngrams(tokens):
    """
    count consecutive 2-word and 3-word sequences.
    """
    grams = Counter()

    for n in (2, 3):
        for i in range(len(tokens) - n + 1):
            key = make_ngram_key(tokens[i:i + n])
            grams[key] += 1

    return grams


def save_partial(inverted_index, path):
    """
    save a partial inverted index to disk.

    each line contains a sorted token and its postings.
    """
    with path.open('w', encoding='utf-8') as file:
        for token in sorted(inverted_index):

            postings = inverted_index[token]

            record = {
                'token': token,
                'postings': [
                    [
                    doc_id, 
                    values['tf'],
                    values['important_tf'],
                    values['positions']
                    ]
                for doc_id, values in sorted(postings.items())
                ]
            }

            file.write(json.dumps(record) + '\n')



def build_index(documents, output_dir, stats, chunk_docs=500):
    """
    build the inverted index incrementally

    flush the index to disk after every chunk_docs pages,
    then merge all partial indexes into a final index
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    index_path = output_dir / 'inverted_index.jsonl'
    lexicon_path = output_dir / 'lexicon.jsonl'
    urls_path = output_dir / 'url_mapping.jsonl'
    stats_path = output_dir / 'index_stats.json'

    # temporary partial indexes are deleted after merging
    with tempfile.TemporaryDirectory(
        prefix='partials_',
        dir=output_dir
    ) as temp_dir:

        temp_dir = Path(temp_dir)
        partial_paths = []

        inverted_index = defaultdict(dict)
        chunk_count = 0
        doc_id = 0

        with urls_path.open('w', encoding='utf-8') as url_file:

            for document in documents:

                # save each document id and url immediately
                url_file.write(json.dumps({
                    'doc_id': doc_id,
                    'url': document['url']
                }) + '\n')

                tokens = document['tokens']
                term_frequencies = Counter(tokens)
                important_frequencies = Counter(document['important_tokens'])

                # record taken positions
                token_positions = defaultdict(list)

                for position, token in enumerate(tokens):
                    token_positions[token].append(position)

                # index normal tokens
                for token, frequency in term_frequencies.items():
                    inverted_index[token][doc_id] = {
                        'tf': frequency,
                        'important_tf': important_frequencies.get(token, 0),
                        'positions': token_positions[token]
                    }
                
                # index consecutive 2-grams and 3-grams
                ngram_frequencies = get_ngrams(tokens)

                for ngram, frequency in ngram_frequencies.items():
                    inverted_index[ngram][doc_id] = {
                        'tf': frequency,
                        'important_tf': 0,
                        'positions': []
                    }

                doc_id += 1
                chunk_count += 1

                # write partial index and free its memory
                if chunk_count >= chunk_docs:
                    partial_path = temp_dir / (
                        f'partial_{len(partial_paths):05d}.jsonl'
                    )

                    save_partial(inverted_index, partial_path)
                    partial_paths.append(partial_path)

                    print(
                        f"Indexed {doc_id} documents, "
                        f"flushed partial index {len(partial_paths)}",
                        flush=True
                    )

                    inverted_index.clear()
                    chunk_count = 0

            # flush remaining documents
            if chunk_count > 0:
                partial_path = temp_dir / (
                    f'partial_{len(partial_paths):05d}.jsonl'
                )

                save_partial(inverted_index, partial_path)
                partial_paths.append(partial_path)
                inverted_index.clear()

        stats['partial_indexes_written'] = len(partial_paths)

        # merge the partial indexes while they still exist
        (
            stats['unique_tokens'],
            stats['unique_2grams'],
            stats['unique_3grams']
        ) = merge_partials(
            partial_paths,
            index_path,
            lexicon_path
        )

    stats['index_size_bytes'] = sum(
        path.stat().st_size
        for path in (index_path, lexicon_path, urls_path)
    )

    stats['index_size_kb'] = round(
        stats['index_size_bytes'] / 1024, 2
    )

    with stats_path.open('w', encoding='utf-8') as file:
        json.dump(stats, file, indent=2)

    return stats



def merge_partials(partial_paths, index_path, lexicon_path):
    """
    merge sorted partial indexes into one final index

    also create a lexicon containing the byte offset
    of each token's postings in the final index
    """

    def read_records(path):
        with path.open('r', encoding='utf-8') as file:
            for line in file:
                yield json.loads(line)

    # heapq.merge combines sorted iterators incrementally
    streams = [
        read_records(path)
        for path in partial_paths
    ]

    merged = heapq.merge(
        *streams,
        key=lambda record: record['token']
    )

    unique_tokens = 0
    unique_2grams = 0
    unique_3grams = 0

    # binary output makes byte offsets exact
    with index_path.open('wb') as index_file, \
         lexicon_path.open('w', encoding='utf-8') as lexicon_file:

        # group all records for the same token
        for token, group in groupby(
            merged,
            key=lambda record: record['token']
        ):
            postings = []

            for record in group:
                postings.extend(record['postings'])

            postings.sort(key=lambda posting: posting[0])

            offset = index_file.tell()

            record = {
                'token': token,
                'postings': postings
            }

            line = (
                json.dumps(record) + '\n'
            ).encode('utf-8')

            index_file.write(line)

            # save the location of this token
            lexicon_file.write(json.dumps({
                'token': token,
                'offset': offset
            }) + '\n')

            if token.startswith('__ng2__:'):
                unique_2grams += 1
            elif token.startswith('__ng3__:'):
                unique_3grams += 1
            else:
                unique_tokens += 1

    return unique_tokens, unique_2grams, unique_3grams


# Main function to run when gathering data.
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Build an optimized inverted index'
    )

    parser.add_argument(
        'corpus',
        help='Directory containing JSON documents'
    )

    parser.add_argument(
        'output',
        nargs='?',
        default='index_output',
        help='Directory for saved index files'
    )

    parser.add_argument(
        '--chunk-docs',
        type=int,
        default=500,
        help='Documents per partial index'
    )

    args = parser.parse_args()

    corpus_path = Path(args.corpus)

    if not corpus_path.is_dir():
        parser.error(f'Invalid corpus directory: {corpus_path}')

    if args.chunk_docs < 1:
        parser.error('--chunk-docs must be positive')

    # counters from this run are saved with the final index
    stats = {
        'files_seen': 0,
        'documents': 0,
        'duplicate_urls_skipped': 0,
        'near_duplicates_skipped': 0,
        'exact_duplicates_skipped': 0,
        'invalid_files': 0
    }

    # find_files now yields one document at a time
    started = time.perf_counter()
    documents = find_files(corpus_path, stats)

    # build, flush, merge, and serialize the index
    stats = build_index(
        documents,
        args.output,
        stats,
        args.chunk_docs
    )

    stats['indexing_elapsed_seconds'] = round(time.perf_counter() - started, 3)
    if resource is not None:
        stats['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with (Path(args.output) / 'index_stats.json').open('w', encoding='utf-8') as stream:
        json.dump(stats, stream, indent=2)

    print('\nMilestone 1 Results')
    print('-------------------')
    print(f"Documents indexed: {stats['documents']}")
    print(f"Unique tokens: {stats['unique_tokens']}")
    print(f"Index size (KB): {stats['index_size_kb']}")
    print(f"Partial indexes: {stats['partial_indexes_written']}")
    print(f"Duplicate URLs: {stats['duplicate_urls_skipped']}")
    print(f"Near-duplicates: {stats['near_duplicates_skipped']}")
    print(f"Exact duplicates: {stats['exact_duplicates_skipped']}")
    print(f"Index saved to: {args.output}")

