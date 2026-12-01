"""tests for summary caching without external api calls"""
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import ai_summaries


class SummaryTests(unittest.TestCase):
    # no api settings means the summary option stays disabled
    def test_disabled_without_configuration(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(ai_summaries.configured())

    # a fake model checks caching without sending a real api request
    def test_cache_prevents_second_model_call(self):
        calls = []
        class FakeResponses:
            def create(self, **kwargs):
                calls.append(kwargs)
                return types.SimpleNamespace(output_text='This page discusses a university program.')
        fake_client = types.SimpleNamespace(responses=FakeResponses())
        fake_module = types.SimpleNamespace(OpenAI=lambda **kwargs: fake_client)
        with tempfile.TemporaryDirectory() as temp:
            with patch.dict(os.environ, {'OPENAI_API_KEY': 'test-placeholder',
                                         'OPENAI_SUMMARY_MODEL': 'mock-model'}), \
                 patch.dict('sys.modules', {'openai': fake_module}):
                a, from_cache1 = ai_summaries.summarize(1, 'https://example.edu/a', 'Some body', temp)
                b, from_cache2 = ai_summaries.summarize(1, 'https://example.edu/a', 'Some body', temp)
            self.assertEqual(a, b)
            self.assertFalse(from_cache1)
            self.assertTrue(from_cache2)
            self.assertEqual(len(calls), 1)
            self.assertEqual(len(list(Path(temp).glob('*.txt'))), 1)


if __name__ == '__main__':
    unittest.main()
