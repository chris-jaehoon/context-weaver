import argparse
import json
import os
from pathlib import Path
from .core import Agent, Harness, load_chunks
from .providers import Mock, Anthropic, OpenAICompatible


def main():
    p = argparse.ArgumentParser(description='Run a scoped multi-agent harness')
    p.add_argument('task')
    p.add_argument('--config', required=True)
    p.add_argument('--root', required=True)
    p.add_argument('--provider', choices=['mock', 'anthropic', 'openai', 'vllm'], default='mock')
    p.add_argument('--model')
    p.add_argument('--stream', action='store_true')
    p.add_argument('--exact-tokenize', action='store_true', help='Use vLLM /tokenize for final admission')
    p.add_argument('--prompt-cache', action='store_true', help='Opt in to Anthropic system prefix caching')
    p.add_argument('--prefix-first', action='store_true', help='Place stable evidence before task for prefix reuse')
    p.add_argument('--max-context', type=int)
    p.add_argument('--max-parallel', type=int, default=1)
    p.add_argument('--max-inflight-tokens', type=int)
    p.add_argument('--output-parameter', choices=['max_tokens', 'max_completion_tokens'], default='max_tokens')
    p.add_argument('--base-url')
    p.add_argument('--benchmark', action='store_true', help='Run scoped and unscoped retrieval (twice the inference calls)')
    p.add_argument('--allow-remote-context', action='store_true', help='Confirm you may transmit selected file content to provider')
    args = p.parse_args()
    if args.provider != 'mock' and not args.model:
        p.error('--model is required for live providers')
    if args.provider != 'mock' and not args.allow_remote_context:
        p.error('Live providers require --allow-remote-context; inspect the root first')
    if args.exact_tokenize and args.provider != 'vllm':
        p.error('--exact-tokenize requires vllm')
    if args.prompt_cache and args.provider != 'anthropic':
        p.error('--prompt-cache requires anthropic')
    if args.provider == 'mock':
        provider = Mock()
    elif args.provider == 'anthropic':
        provider = Anthropic(args.model, cache=args.prompt_cache, stream=args.stream)
    else:
        default = 'https://api.openai.com/v1' if args.provider == 'openai' else 'http://localhost:8000/v1'
        provider = OpenAICompatible(args.model, args.base_url or default,
                    os.environ['OPENAI_API_KEY'] if args.provider == 'openai' else os.getenv('VLLM_API_KEY', ''),
                    tokenize=args.exact_tokenize, stream=args.stream, output_parameter=args.output_parameter)
    cfg = json.loads(Path(args.config).read_text())
    agents = [Agent(**a) for a in cfg['agents']]
    harness = Harness(provider, agents, cfg.get('total_budget', 16000), cfg.get('synthesis_output', 512),
                      max_context=args.max_context, max_parallel=args.max_parallel,
                      max_inflight_tokens=args.max_inflight_tokens, prefix_first=args.prefix_first)
    chunks = load_chunks(args.root)
    scoped = harness.run(args.task, chunks)
    if args.benchmark:
        baseline = harness.run(args.task, chunks, baseline=True)
        print(json.dumps({'scoped': scoped, 'unscoped': baseline}, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(scoped, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
