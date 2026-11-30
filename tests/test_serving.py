import os
import threading
import unittest
from unittest.mock import patch
from context_weaver.core import Agent, Chunk, Harness
from context_weaver.providers import Mock, Reply, Anthropic, OpenAICompatible, anthropic_reply

A = Agent('a', 'Analyze architecture', ('impact',), ('docs/',), 64)
B = Agent('b', 'Review architecture', ('impact',), ('docs/',), 64)


class Remote(Mock):
    remote_count = True
    count_mode = 'fake_remote'
    def __init__(self):
        self.requests = 0
    def count(self, system, prompt):
        self.requests += 1
        return super().count(system, prompt)


class ServingTests(unittest.TestCase):
    def test_remote_calls_scale_with_agents_not_chunks(self):
        p = Remote()
        docs = [Chunk(f'docs/{i:03}:1', 'impact ' + 'x'*30) for i in range(100)]
        r = Harness(p, [A,B], 40000, 128).run('impact', docs)
        self.assertEqual(p.requests, 4)
        self.assertEqual(r['count_calls'], 4)
        self.assertEqual(len(r['calls']), 3)

    def test_final_count_can_shrink(self):
        class Inflated(Remote):
            def count(self, system, prompt):
                return super().count(system,prompt) * 2
        r = Harness(Inflated(), [A], 10000, 64, max_context=600).run('impact', [Chunk(f'docs/{i}:1', 'x'*100) for i in range(5)])
        self.assertTrue(all(c['admitted_input'] + c['output_reservation'] <= 600 for c in r['calls']))

    def test_parallel_and_inflight(self):
        barrier = threading.Barrier(2, timeout=2)
        class Parallel(Mock):
            def complete(self, system, prompt, max_tokens):
                if system.startswith(('Analyze', 'Review')):
                    barrier.wait()
                return Reply('report', 100, 10, 40, 0)
        r = Harness(Parallel(), [A,B], 10000, 64, max_parallel=2, max_inflight_tokens=1000).run('impact', [])
        self.assertEqual(r['max_agent_wave'], 2)
        self.assertLessEqual(r['peak_admitted_inflight_units'], 1000)
        self.assertEqual(r['cached_input_total'], 120)
        self.assertEqual(r['uncached_input_total'], 180)
        self.assertAlmostEqual(r['cache_hit_fraction'], .4)

    def test_inflight_limit_serializes(self):
        r = Harness(Mock(), [A,B], 10000, 64, max_parallel=2, max_inflight_tokens=450).run('impact', [])
        self.assertEqual(r['max_agent_wave'], 1)
        self.assertLessEqual(r['peak_admitted_inflight_units'], 450)
        self.assertEqual(len(r['calls']), 3)

    def test_prefix_stable_across_tasks(self):
        class Capture(Mock):
            def __init__(self): self.prompts = []
            def complete(self, system, prompt, max_tokens):
                self.prompts.append(prompt)
                return Reply('report')
        p = Capture(); h = Harness(p,[A],10000,64,prefix_first=True)
        docs = [Chunk('docs/b:1','one'), Chunk('docs/a:1','two')]
        h.run('impact one',docs); h.run('impact two',docs)
        self.assertEqual(p.prompts[0].split('\nTask: ')[0], p.prompts[2].split('\nTask: ')[0])
        self.assertIn('[docs/a:1]',p.prompts[0])

    def test_anthropic_usage(self):
        r = anthropic_reply('x', {'input_tokens':10,'cache_read_input_tokens':100,'cache_creation_input_tokens':20,'output_tokens':5})
        self.assertEqual((r.input_tokens,r.cached_input_tokens,r.cache_write_tokens),(130,100,20))

    def test_anthropic_count_and_completion_same_cache_shape(self):
        with patch.dict(os.environ, {'ANTHROPIC_API_KEY':'dummy'}), patch('context_weaver.providers.post') as post:
            post.side_effect = [{'input_tokens':200}, {'content':[{'type':'text','text':'ok'}], 'usage':{'input_tokens':1}}]
            p = Anthropic('test',cache=True); p.count('system','prompt'); p.complete('system','prompt',64)
            self.assertEqual(post.call_args_list[0].args[2]['system'],post.call_args_list[1].args[2]['system'])
            self.assertEqual(post.call_args_list[0].args[2]['system'][0]['cache_control']['type'],'ephemeral')

    def test_vllm_tokenize_url_and_cache_usage(self):
        with patch('context_weaver.providers.post') as post:
            post.side_effect = [{'count':12}, {'choices':[{'message':{'content':'ok'}}], 'usage':{'prompt_tokens':12,'completion_tokens':2,'prompt_tokens_details':{'cached_tokens':8}}}]
            p = OpenAICompatible('test','http://localhost:8000/v1','',tokenize=True)
            self.assertEqual(p.count('system','task'),12)
            self.assertEqual(post.call_args_list[0].args[0],'http://localhost:8000/tokenize')
            self.assertTrue(post.call_args_list[0].args[2]['add_generation_prompt'])
            self.assertEqual(p.complete('system','task',10).cached_input_tokens,8)

    def test_openai_stream_usage_and_timing(self):
        frames = [{'choices':[{'delta':{'role':'assistant'}}]}, {'choices':[{'delta':{'content':'hello'}}]}, {'choices':[{'delta':{'content':' world'},'finish_reason':'stop'}]}, {'choices':[],'usage':{'prompt_tokens':10,'completion_tokens':2,'prompt_tokens_details':{'cached_tokens':5}}}, None]
        with patch('context_weaver.providers.events',return_value=iter(frames)) as stream:
            p = OpenAICompatible('test','http://localhost:8000/v1','',stream=True)
            r = p.complete('system','task',10)
            self.assertEqual(r.text,'hello world')
            self.assertEqual(r.cached_input_tokens,5)
            self.assertIsNotNone(r.first_text_ms)
            self.assertGreaterEqual(r.last_text_ms,r.first_text_ms)
            self.assertTrue(stream.call_args.args[2]['stream_options']['include_usage'])

    def test_anthropic_stream_usage(self):
        frames=[{'type':'message_start','message':{'usage':{'input_tokens':10,'cache_read_input_tokens':20,'output_tokens':1}}}, {'type':'content_block_delta','delta':{'type':'text_delta','text':'ok'}}, {'type':'message_delta','delta':{'stop_reason':'end_turn'},'usage':{'output_tokens':2}}, {'type':'message_stop'}]
        with patch.dict(os.environ, {'ANTHROPIC_API_KEY':'dummy'}), patch('context_weaver.providers.events',return_value=iter(frames)):
            r=Anthropic('test',stream=True).complete('system','prompt',10)
            self.assertEqual((r.text,r.input_tokens,r.output_tokens,r.cached_input_tokens),('ok',30,2,20))

    def test_incomplete_stream_fails(self):
        with patch('context_weaver.providers.events',return_value=iter([])):
            with self.assertRaises(RuntimeError):
                OpenAICompatible('test','http://localhost/v1','',stream=True).complete('s','p',10)

if __name__ == '__main__': unittest.main()
