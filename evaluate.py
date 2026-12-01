"""query evaluation with csv output for relevance and timing comparisons"""
import argparse
import csv
import json
import statistics
import time
from pathlib import Path

from benchmark_search import QUERIES
from search import execute_query, load_index, load_url_mapping
from search_extras import load_extras


def evaluate(directory, output, repetitions=3):
    index = load_index(directory)
    urls = load_url_mapping(directory / 'url_mapping.jsonl')
    stats = json.loads((directory / 'index_stats.json').read_text())
    extras = load_extras(directory, stats['documents'])
    rows = []
    for category, query, reason in QUERIES:
        timings = []
        count = 0
        ranked = []
        for _ in range(repetitions):
            t = time.perf_counter()
            count, ranked = execute_query(query, index, urls, stats['documents'], extras)
            timings.append((time.perf_counter() - t) * 1000)
        median_ms = statistics.median(timings)
        for rank in range(1, 6):
            if rank <= len(ranked):
                doc_id, score = ranked[rank - 1]
                url = urls.get(str(doc_id), '')
            else:
                doc_id, score, url = '', '', ''
            rows.append({
                'category': category, 'query': query, 'reason': reason,
                'match_count': count, 'query_median_ms': round(median_ms, 3),
                'query_max_ms': round(max(timings), 3), 'rank': rank,
                'doc_id': doc_id, 'url': url, 'score': score,
                'relevance_0_1_2': '', 'review_notes': ''
            })
        print(f'{query:<52} {count:>6} matches  {median_ms:>8.1f} ms')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(f'Wrote {len(rows)} rows to {output}')
    print('Fill relevance_0_1_2 after reviewing the actual URLs; categories are hypotheses, not judgments')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('index_dir', nargs='?', type=Path, default=Path('index_output'))
    p.add_argument('--output', type=Path, default=Path('evaluation_baseline.csv'))
    p.add_argument('--runs', type=int, default=3)
    args = p.parse_args()
    evaluate(args.index_dir, args.output, max(1, args.runs))
