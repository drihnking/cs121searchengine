
"""simple browser search page using python's built-in http server

run: python app.py index_output --host 127.0.0.1 --port 8080
open http://127.0.0.1:8080/ or use openlab port forwarding
"""

import argparse
import html
import json
import time

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

from search import load_index, load_url_mapping, execute_query, prepare_url_cache
from search_extras import load_extras
from ai_summaries import configured as summaries_configured, load_snippets, summarize


# small layout adjustments outside the bootstrap theme
CSS = '''
body {
    min-height: 100vh;
    background: #faf9f6;
}

main {
    max-width: 900px;
    margin: 70px auto;
    padding: 0 24px;
}

.search-header {
    margin-bottom: 30px;
}

.search-header h1 {
    font-size: 2.5rem;
    margin-bottom: 12px;
}

.search-form {
    margin: 25px 0;
}

.search-form input {
    min-width: 0;
}

.result-card {
    margin-bottom: 18px;
    overflow-wrap: anywhere;
}

.result-link {
    font-size: 1.1rem;
    text-decoration: none;
}

.result-link:hover {
    text-decoration: underline;
}

.result-url {
    font-size: .85rem;
    color: #487455;
    margin-top: 6px;
}

.meta {
    font-size: .85rem;
    color: #6c757d;
    margin-top: 8px;
}

.summary-text {
    margin-top: 12px;
    padding: 12px;
    background: #f8f9fa;
    border-radius: 5px;
    font-size: .9rem;
}

footer {
    margin-top: 40px;
    padding-top: 18px;
    border-top: 1px solid #ddd;
    color: #6c757d;
    font-size: .85rem;
}

@media (max-width: 540px) {
    main {
        margin: 35px auto;
    }

    .search-header h1 {
        font-size: 2rem;
    }

    .search-form {
        flex-direction: column;
    }
}
'''


# builds the search page and result cards
def render(
    query,
    results,
    match_count,
    latency_ms,
    extras_loaded,
    summaries_enabled=False,
    summary=None
):
    q = html.escape(query, quote=True)
    cards = ''

    for i, result in enumerate(results, 1):
        if len(result) == 3:
            doc_id, url, score = result
        else:
            doc_id, (url, score) = None, result

        safe_url = html.escape(url, quote=True)
        extra = ''

        if summaries_enabled and doc_id is not None:
            # relative links keep requests inside the jupyter proxy
            link = '?q=' + quote(query) + '&summary=' + str(doc_id)

            extra = (
                '<div class="mt-3">'
                f'<a class="btn btn-outline-secondary btn-sm" '
                f'href="{html.escape(link, quote=True)}">'
                'Generate AI summary'
                '</a></div>'
            )

        if summary is not None and summary.get('doc_id') == doc_id:
            summary_text = html.escape(summary['text'])

            extra += (
                '<div class="summary-text">'
                f'<strong>AI summary</strong><p class="mb-0 mt-2">{summary_text}</p>'
                '</div>'
            )

        cards += f'''
        <article class="card result-card">
            <div class="card-body">
                <div class="meta mb-2">Result {i}</div>

                <a class="result-link"
                   href="{safe_url}"
                   target="_blank"
                   rel="noopener noreferrer">
                    {safe_url}
                </a>

                <div class="meta">
                    Relevance score: {score:.4f}
                </div>

                {extra}
            </div>
        </article>
        '''

    if query and not results:
        cards = '''
        <div class="alert alert-light border" role="status">
            No matching documents found
        </div>
        '''

    if query:
        info = f'{match_count:,} matches · {latency_ms:.1f} ms'
    else:
        info = 'Enter a search query to get started'

    if extras_loaded:
        features = (
            'TF-IDF · exact phrases · n-grams · '
            'PageRank · HITS · anchor text'
        )
    else:
        features = 'TF-IDF · exact phrases · n-grams'

    return f'''<!doctype html>
<html lang="en">

<head>
    <meta charset="utf-8">

    <meta name="viewport"
          content="width=device-width, initial-scale=1">

    <title>Crawling's Search Engine</title>

    <link rel="stylesheet" href="static/bootstrap.min.css">

    <style>{CSS}</style>
</head>

<body>
    <main class="container">

        <header class="search-header">
            <h1>Crawling's Search Engine</h1>

            <p class="text-muted">
                Explore more of UCI. Start here.
            </p>
        </header>

        <form class="search-form d-flex gap-2"
              action=""
              method="get">

            <input
                class="form-control form-control-lg"
                type="search"
                name="q"
                aria-label="Search query"
                placeholder="Search UCI..."
                value="{q}"
                autofocus
                required
            >

            <button
                class="btn btn-primary btn-lg"
                type="submit">
                Search
            </button>
        </form>

        <section class="mb-4">
            <div class="meta">
                {html.escape(info)}
            </div>
        </section>

        <section class="results">
            {cards}
        </section>

        <footer>
            <div>CS 121 — Information Retrieval</div>
            <div class="mt-2">
                {html.escape(features)}
            </div>
        </footer>

    </main>
</body>
</html>'''


# loads the search data and starts the web server
def create_server(index_dir, host, port):
    directory = Path(index_dir)

    print(
        'Loading searchable index (large lexicon; startup can take time)...',
        flush=True
    )

    index = load_index(directory)
    urls = load_url_mapping(directory / 'url_mapping.jsonl')

    # prepare url tokens before accepting search requests
    prepare_url_cache(urls)

    stats = json.loads(
        (directory / 'index_stats.json').read_text()
    )

    total_docs = stats['documents']

    # load link-based ranking data when available
    extras = load_extras(directory, total_docs)

    # summaries are optional and loaded separately
    summaries_enabled = summaries_configured()

    snippets = (
        load_snippets(directory / 'page_snippets.jsonl')
        if summaries_enabled else {}
    )

    summaries_enabled = summaries_enabled and bool(snippets)

    print(
        f"Ready: {len(urls):,} URLs; "
        f"link ranking: {'enabled' if extras else 'not built'}",
        flush=True
    )

    class Handler(BaseHTTPRequestHandler):

        def do_GET(self):
            parts = urlsplit(self.path)

            # serve the local sketchy stylesheet
            if parts.path == '/static/bootstrap.min.css':
                css_path = (
                    Path(__file__).resolve().parent
                    / 'static'
                    / 'bootstrap.min.css'
                )

                if not css_path.is_file():
                    self.send_error(404, 'Stylesheet not found')
                    return

                css_data = css_path.read_bytes()

                self.send_response(200)
                self.send_header(
                    'Content-Type',
                    'text/css; charset=utf-8'
                )
                self.send_header(
                    'Content-Length',
                    str(len(css_data))
                )
                self.send_header(
                    'X-Content-Type-Options',
                    'nosniff'
                )
                self.end_headers()
                self.wfile.write(css_data)
                return

            # only the search page is available
            if parts.path not in ('/', '/search'):
                self.send_error(404)
                return

            params = parse_qs(parts.query)

            query = params.get('q', [''])[0][:200].strip()

            results = []
            matches = 0
            ms = 0.0
            summary = None

            if query:
                start = time.perf_counter()

                try:
                    matches, ranked = execute_query(
                        query,
                        index,
                        urls,
                        total_docs,
                        extras
                    )

                except (
                    OSError,
                    ValueError,
                    KeyError,
                    json.JSONDecodeError
                ) as exc:
                    self.send_error(
                        503,
                        'Search index unavailable or corrupted'
                    )

                    print(
                        f'Search error: {exc}',
                        flush=True
                    )
                    return

                results = [
                    (
                        doc_id,
                        urls.get(str(doc_id), 'URL unavailable'),
                        score
                    )
                    for doc_id, score in ranked
                ]

                # measure search time before generating summaries
                ms = (time.perf_counter() - start) * 1000

                requested = params.get('summary', [''])[0]

                if summaries_enabled and requested.isdecimal():
                    doc_id = int(requested)

                    if doc_id in [row[0] for row in results]:
                        try:
                            text, cached = summarize(
                                doc_id,
                                urls[str(doc_id)],
                                snippets.get(doc_id, ''),
                                directory / 'summary_cache'
                            )

                            summary = {
                                'doc_id': doc_id,
                                'text': text
                            }

                        except (
                            OSError,
                            ValueError,
                            RuntimeError,
                            TimeoutError
                        ) as exc:
                            summary = {
                                'doc_id': doc_id,
                                'text': f'Summary unavailable: {exc}'
                            }

            body = render(
                query,
                results,
                matches,
                ms,
                extras is not None,
                summaries_enabled,
                summary
            ).encode('utf-8')

            self.send_response(200)

            self.send_header(
                'Content-Type',
                'text/html; charset=utf-8'
            )

            self.send_header(
                'Content-Length',
                str(len(body))
            )

            self.send_header(
                'X-Content-Type-Options',
                'nosniff'
            )

            self.end_headers()
            self.wfile.write(body)

    return ThreadingHTTPServer((host, port), Handler)


def run_server(index_dir, host, port):
    server = create_server(index_dir, host, port)

    print(
        f'Open http://{host}:{server.server_port}/',
        flush=True
    )

    try:
        server.serve_forever()

    except KeyboardInterrupt:
        pass

    finally:
        server.server_close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument(
        'index_dir',
        nargs='?',
        default='index_output'
    )

    parser.add_argument(
        '--host',
        default='127.0.0.1'
    )

    parser.add_argument(
        '--port',
        type=int,
        default=8080
    )

    args = parser.parse_args()

    run_server(
        args.index_dir,
        args.host,
        args.port
    )