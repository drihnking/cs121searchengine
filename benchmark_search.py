"""
Benchmark query latency and show top results for relevance judging.

Run with:
  python benchmark_search.py                   (timings only)
  python benchmark_search.py --show            (timings + top 5 URLs per query)
  python benchmark_search.py my_index --show   (custom index directory)
"""

import json
import statistics
import sys
import time
from pathlib import Path

import search
from search_extras import load_extras

# (category, query, why it was chosen)
# Categories: GOOD = expected to perform well, POOR-EFF = expected slow,
#             POOR-RANK = expected bad ranking
QUERIES = [
    # --- expected GOOD: rare/distinctive, small postings ---
    ("GOOD", "cristina lopes",                  "faculty name: rare + distinctive pair"),
    ("GOOD", "eppstein",                        "rare single term (faculty surname)"),
    ("GOOD", "master of software engineering",  "verbatim program title phrase"),
    ("GOOD", "donald bren school",              "phrase appearing in titles"),
    ("GOOD", "undergraduate research opportunities", "title-like phrase"),
    ("GOOD", "wics",                            "distinctive club acronym"),
    ("GOOD", "capstone project",                "specific pair, modest postings"),
    ("GOOD", "iris dataset",                    "rare pair (ML repository pages)"),
    ("GOOD", "graduate admissions",             "specific pair with clear best pages"),
    ("GOOD", "informatics major",               "specific pair, clear intent"),

    # --- expected POOR: efficiency ---
    ("POOR-EFF", "the of and",                  "stopwords: matches ~every doc, worst case"),
    ("POOR-EFF", "computer",                    "very common single term, huge postings"),
    ("POOR-EFF", "computer science",            "common+common: two huge lists to intersect"),
    ("POOR-EFF", "software",                    "very common single term"),
    ("POOR-EFF", "research students computer science university california irvine",
                                                "long query: many disk reads + ngrams"),

    # --- expected POOR: ranking ---
    ("POOR-RANK", "machine learning",           "common topic: are top pages the real ML pages?"),
    ("POOR-RANK", "learning machine",           "reordered phrase: should rank differently than above"),
    ("POOR-RANK", "acm",                        "ambiguous acronym appearing in many contexts"),
    ("POOR-RANK", "uci",                        "appears on ~every page (nav/footers): tf-dominated"),
    ("POOR-RANK", "office hours",               "generic pair on many course pages: hard to pick winners"),
]

RUNS_PER_QUERY = 6
LIMIT_MS = 300


def load_everything(output_dir: Path):
    index = search.load_index(output_dir)
    url_mapping = search.load_url_mapping(output_dir / 'url_mapping.jsonl')
    # cache url tokens before measuring search performance
    search.prepare_url_cache(url_mapping)
    with (output_dir / 'index_stats.json').open('r', encoding='utf-8') as f:
        total_docs = json.load(f)['documents']
    extras = load_extras(output_dir, total_docs)
    return index, url_mapping, total_docs, extras


def time_query(query, index, url_mapping, total_docs, extras):
    timings = []
    match_count, ranked = 0, []
    for _ in range(RUNS_PER_QUERY):
        start = time.perf_counter()
        match_count, ranked = search.execute_query(
            query, index, url_mapping, total_docs, extras
        )
        timings.append((time.perf_counter() - start) * 1000)
    return timings, match_count, ranked


def main():
    args = [a for a in sys.argv[1:] if a != '--show']
    show_results = '--show' in sys.argv
    output_dir = Path(args[0]) if args else Path('index_output')

    index, url_mapping, total_docs, extras = load_everything(output_dir)
    print(f"Index: {len(index['offsets']):,} tokens, {total_docs:,} documents")
    print(f"Link analysis: {'loaded' if extras else 'not found'}\n")

    header = (f"{'cat':<10}{'query':<34}{'matches':>9}"
              f"{'cold ms':>10}{'warm med':>10}{'warm max':>10}  status")
    print(header)
    print('-' * len(header))

    all_warm, over_limit = [], []

    for category, query, reason in QUERIES:
        timings, match_count, ranked = time_query(
            query, index, url_mapping, total_docs, extras
        )
        cold, warm = timings[0], timings[1:]
        warm_median = statistics.median(warm)
        all_warm.extend(warm)

        status = 'OK'
        if warm_median > LIMIT_MS or cold > LIMIT_MS:
            status = f'OVER {LIMIT_MS}ms'
            over_limit.append(query)

        print(f"{category:<10}{query[:32]:<34}{match_count:>9,}"
              f"{cold:>10.1f}{warm_median:>10.1f}{max(warm):>10.1f}  {status}")

        if show_results:
            print(f"           chosen because: {reason}")
            for rank, (doc_id, score) in enumerate(ranked, start=1):
                url = url_mapping.get(str(doc_id), '?')
                print(f"           {rank}. [{score:8.2f}] {url}")
            print()

    print('\nSummary')
    print(f"  warm median: {statistics.median(all_warm):.1f} ms")
    print(f"  warm p95:    {statistics.quantiles(all_warm, n=20)[-1]:.1f} ms")
    print(f"  queries over {LIMIT_MS} ms: {len(over_limit)}")
    for query in over_limit:
        print(f"    - {query}")


if __name__ == '__main__':
    main()