import json
import math
from threading import Lock
from pathlib import Path
from anchor_storage import read_anchor_postings
from link_analysis import load_graph, compute_hits, build_reverse_graph


def load_extras(index_dir, document_count):
    directory = Path(index_dir)
    paths = {name: directory / name for name in (
        'link_graph.jsonl', 'pagerank.json', 'anchor_index.jsonl', 'anchor_lexicon.json')}
    if not all(path.is_file() for path in paths.values()):
        return None
    # the link graph and pagerank scores refer to the same document ids as the text index
    graph = load_graph(paths['link_graph.jsonl'], document_count)
    pagerank = {int(k): float(v) for k, v in json.loads(paths['pagerank.json'].read_text(encoding='utf-8')).items()}
    lexicon = json.loads(paths['anchor_lexicon.json'].read_text(encoding='utf-8'))
    # incoming links are built once so hits does not have to reverse the graph on every search
    return {'graph': graph, 'reverse_graph': build_reverse_graph(graph),
            'pagerank': pagerank, 'anchor_path': paths['anchor_index.jsonl'],
            'anchor_lexicon': lexicon, 'n': document_count,
            'hits_cache': {}, 'hits_cache_lock': Lock()}

def rerank_with_links(query_tokens, ranked_results, extras):
    if not ranked_results or extras is None:
        return ranked_results
    candidates = {doc_id for doc_id, _ in ranked_results}
    # hits starts from the highest ranked text matches and expands to nearby linked pages
    seeds = tuple(doc for doc, _ in ranked_results[:200])
    lock = extras.get('hits_cache_lock')
    cache = extras.get('hits_cache')
    # repeated searches can reuse authority scores for the same starting documents
    with lock:
        hits = cache.get(seeds)
    if hits is None:
        hits = compute_hits(extras['graph'], seeds,
                            reverse_graph=extras['reverse_graph'])
        with lock:
            if len(cache) >= 32:
                cache.pop(next(iter(cache)))
            cache[seeds] = hits
    # anchor words belong to the linked destination rather than the source page
    anchor = {}
    for token in dict.fromkeys(query_tokens):
        for doc_id, tf in read_anchor_postings(extras['anchor_path'], extras['anchor_lexicon'], token):
            if doc_id in candidates:
                anchor[doc_id] = anchor.get(doc_id, 0.0) + min(3.0, math.log1p(tf))
    # link scores adjust the existing text score instead of replacing it
    scores = []
    for doc_id, content_score in ranked_results:
        rank = extras['pagerank'].get(doc_id, 0.0)
        pr_boost = 1.5 * math.log1p(rank * extras['n'])
        authority_boost = 2.0 * hits.get(doc_id, 0.0)
        anchor_boost = 1.5 * anchor.get(doc_id, 0.0)
        scores.append((doc_id, content_score + pr_boost + authority_boost + anchor_boost))
    return sorted(scores, key=lambda item: (-item[1], item[0]))
