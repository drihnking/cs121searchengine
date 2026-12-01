"""tests the web interface with a small index"""
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import urlopen

from app import create_server
from test_search import build_test_index


class WebTests(unittest.TestCase):
    # a temporary index lets the web tests run without the full developer dataset
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        folder = Path(cls.temp.name)
        build_test_index(folder, {0: 'alpha beta', 1: 'alpha gamma', 2: 'beta gamma'})
        cls.server = create_server(folder, '127.0.0.1', 0)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f'http://127.0.0.1:{cls.server.server_port}'

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=3)
        cls.temp.cleanup()

    def get(self, path):
        with urlopen(self.base + path, timeout=5) as response:
            return response.status, response.read().decode('utf-8')

    def test_front_page(self):
        code, body = self.get('/')
        self.assertEqual(code, 200)
        self.assertIn("Crawling's Search Engine", body)

    # the browser route should return the same and matches as the search code
    def test_results_match_and_search(self):
        _, body = self.get('/?q=alpha+beta')
        self.assertIn('1 matches', body)
        self.assertIn('https://example.com/doc0', body)
        self.assertNotIn('https://example.com/doc1', body)

    def test_empty_and_unknown(self):
        _, empty = self.get('/?q=')
        self.assertIn('Enter a search query', empty)
        _, missing = self.get('/?q=unfindableword')
        self.assertIn('No matching documents found', missing)

    def test_bad_route(self):
        with self.assertRaises(HTTPError) as ctx:
            self.get('/missing')
        self.assertEqual(ctx.exception.code, 404)

    # simultaneous requests should all return a usable response
    def test_concurrent_gets(self):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=4) as pool:
            codes = list(pool.map(lambda _: self.get('/?q=alpha')[0], range(8)))
        self.assertEqual(codes, [200] * 8)


if __name__ == '__main__':
    unittest.main()
