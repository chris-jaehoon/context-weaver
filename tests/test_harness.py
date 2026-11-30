import tempfile
import unittest
from pathlib import Path
from context_weaver.core import Agent, Chunk, Harness, load_chunks, select_agents, retrieve
from context_weaver.providers import Mock, Reply


A = Agent('arch', 'Review design', ('impact',), ('design/',), 64)
B = Agent('test', 'Review tests', ('impact', 'test'), ('test/',), 64)


class Spy(Mock):
    def __init__(self):
        self.prompts = []

    def complete(self, system, prompt, max_tokens):
        self.prompts.append(prompt)
        return Reply('Evidence report')


class HarnessTests(unittest.TestCase):
    def test_route_and_fallback(self):
        self.assertEqual(select_agents('impact', [A, B]), [A, B])
        self.assertEqual(select_agents('unmatched', [A, B]), [A])

    def test_scope_and_rank(self):
        chunks = [Chunk('design/b:1', 'other'), Chunk('test/a:1', 'impact'), Chunk('design/a:1', 'impact')]
        self.assertEqual([c.source for c in retrieve('impact', A, chunks)], ['design/a:1', 'design/b:1'])

    def test_isolation_and_synthesis(self):
        spy = Spy()
        r = Harness(spy, [A, B], 5000, 64).run('impact', [Chunk('design/a:1', 'alpha'), Chunk('test/b:1', 'beta')])
        self.assertIn('alpha', spy.prompts[0])
        self.assertNotIn('beta', spy.prompts[0])
        self.assertIn('beta', spy.prompts[1])
        self.assertNotIn('alpha', spy.prompts[1])
        self.assertIn('[arch]', spy.prompts[2])
        self.assertLessEqual(r['charged'], 5000)
        self.assertEqual(len(r['calls']), 3)

    def test_budget_and_baseline(self):
        h = Harness(Mock(), [A, B], 10000, 64)
        chunks = [Chunk('design/a:1', 'alpha'), Chunk('test/b:1', 'beta'), Chunk('other/a:1', 'noise ' * 50)]
        scoped = h.run('impact', chunks)
        full = h.run('impact', chunks, baseline=True)
        self.assertLess(scoped['charged'], full['charged'])
        self.assertLessEqual(full['charged'], 10000)

    def test_too_small(self):
        with self.assertRaises(ValueError):
            Harness(Mock(), [A], 5, 64).run('impact', [])

    def test_skip_when_budget_is_small(self):
        r = Harness(Mock(), [A, B], 420, 64).run('impact', [])
        self.assertTrue(r['skipped_agents'])
        self.assertFalse(r['over_budget'])

    def test_load_filters(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'ok.md').write_text('hello')
            (root / '.env').write_text('secret')
            (root / 'secret.txt').write_text('secret')
            (root / 'binary.exe').write_text('binary')
            (root / 'alias.md').symlink_to(root / 'ok.md')
            self.assertEqual(load_chunks(root), [Chunk('ok.md:1', 'hello')])

    def test_provider_usage_overrun_is_reported(self):
        class Over(Mock):
            def complete(self, *args):
                return Reply('unexpected usage', 100000, 1)
        r = Harness(Over(), [A], 5000, 64).run('impact', [])
        self.assertTrue(r['over_budget'])
        self.assertIsNone(r['answer'])


if __name__ == '__main__':
    unittest.main()
