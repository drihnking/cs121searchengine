"""tests the link graph and anchor index"""
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from anchor_storage import read_anchor_postings
from link_analysis import (build_link_data, build_reverse_graph, canonical_url,
                           compute_hits, compute_pagerank, load_graph, url_keys)
from search_extras import load_extras, rerank_with_links
from main import tokenize_and_stem


class LinkAnalysisTests(unittest.TestCase):
    # url variants should resolve to the same indexed destination
    def test_urls(self):
        self.assertEqual(canonical_url('HTTPS://EXAMPLE.COM/a#heading'), 'https://example.com/a')
        self.assertIn('https://example.com/a/', url_keys('https://example.com/a'))
        self.assertEqual(canonical_url('javascript:alert(1)'), '')

    # a small graph makes it easier to check score normalization and link direction
    def test_pagerank_and_hits(self):
        graph = {0: [1], 1: [2], 2: [1], 3: []}
        scores = compute_pagerank(graph)
        self.assertAlmostEqual(sum(scores.values()), 1.0, places=7)
        self.assertTrue(all(0 < x < 1 for x in scores.values()))
        self.assertGreater(scores[1], scores[0])
        rev = build_reverse_graph(graph)
        self.assertIn(0, rev[1])
        hits = compute_hits(graph, [0, 1, 2], reverse_graph=rev)
        self.assertGreaterEqual(hits[1], hits[0])
        self.assertTrue(all(math.isfinite(x) and 0 <= x <= 1 for x in hits.values()))

    # incoming anchor text should boost the page being linked to
    def test_anchor_points_to_target_and_reranks(self):
        with TemporaryDirectory() as t:
            root = Path(t)
            corpus, output = root / 'docs', root / 'index'
            corpus.mkdir(); output.mkdir()
            pages = [
                ('https://example.edu/a', '<a href="/b#x">Machine learning research</a>'),
                ('https://example.edu/b', '<h1>Research</h1>'),
                ('https://example.edu/c', '<a href="https://example.edu/b">Learning</a>'),
            ]
            with (output / 'url_mapping.jsonl').open('w') as stream:
                for i, (url, html) in enumerate(pages):
                    stream.write(json.dumps({'doc_id': i, 'url': url}) + '\n')
                    (corpus / f'{i}.json').write_text(json.dumps({'url': url, 'content': html}))
            stats = build_link_data(corpus, output, flush_pages=1)
            self.assertEqual(stats['pages_scanned'], 3)
            self.assertEqual(stats['edges'], 2)
            graph = load_graph(output / 'link_graph.jsonl', 3)
            self.assertEqual(graph[0], [1])
            self.assertEqual(graph[1], [])
            lexicon = json.loads((output / 'anchor_lexicon.json').read_text())
            anchor = read_anchor_postings(output / 'anchor_index.jsonl', lexicon, 'machin')
            self.assertEqual(anchor, [(1, 1)])
            pagerank = compute_pagerank(graph)
            (output / 'pagerank.json').write_text(json.dumps(pagerank))
            extras = load_extras(output, 3)
            self.assertIsNotNone(extras)
            ranked = rerank_with_links(tokenize_and_stem('machine learning'),
                                       [(0, 3.0), (1, 3.0), (2, 3.0)], extras)
            self.assertEqual(ranked[0][0], 1)
            self.assertFalse((output / 'anchor_index.sqlite3').exists())


if __name__ == '__main__':
    unittest.main()
