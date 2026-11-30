"""Provider adapters with explicit counting and cache-aware usage."""
from dataclasses import dataclass
import json
import os
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError


def estimate(text: str) -> int:
    return len(text.encode('utf-8'))


def approximate(system, prompt):
    return estimate(system) + estimate(prompt) + 32


@dataclass(frozen=True)
class Reply:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_input_tokens: int | None = None
    cache_write_tokens: int | None = None
    first_text_ms: float | None = None
    last_text_ms: float | None = None
    finish_reason: str | None = None


def request(url, headers, payload):
    return Request(url, json.dumps(payload).encode(),
                   {'Content-Type': 'application/json', **headers}, method='POST')


def post(url, headers, payload):
    try:
        with urlopen(request(url, headers, payload), timeout=120) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f'Provider HTTP {exc.code}') from None


def events(url, headers, payload):
    """Parse SSE data frames; reject malformed/truncated streams in callers."""
    try:
        with urlopen(request(url, headers, payload), timeout=120) as response:
            data = []
            for line in response:
                line = line.decode('utf-8').rstrip('\r\n')
                if not line:
                    if data:
                        value = '\n'.join(data)
                        yield None if value == '[DONE]' else json.loads(value)
                        data = []
                elif line.startswith('data:'):
                    data.append(line[5:].lstrip(' '))
            if data:
                raise RuntimeError('Incomplete SSE frame')
    except HTTPError as exc:
        raise RuntimeError(f'Provider HTTP {exc.code}') from None


class Mock:
    count_mode = 'byte_proxy'
    remote_count = False

    def count(self, system, prompt):
        return approximate(system, prompt)

    def complete(self, system, prompt, max_tokens):
        task = next((line for line in prompt.splitlines() if line.startswith('Task: ')), '')
        return Reply(('Mock result: ' + task)[:max_tokens])


class Anthropic:
    count_mode = 'anthropic_count_api'
    remote_count = True

    def __init__(self, model, *, cache=False, stream=False):
        self.model, self.cache, self.stream = model, cache, stream
        self.headers = {'x-api-key': os.environ['ANTHROPIC_API_KEY'],
                        'anthropic-version': '2023-06-01'}
        self.url = 'https://api.anthropic.com/v1/messages'

    def body(self, system, prompt):
        body = {'model': self.model, 'system': system,
                'messages': [{'role': 'user', 'content': prompt}]}
        if self.cache:
            # Cache the stable system instruction; evidence prefix reuse is automatic
            # only on providers that support it. Never mark arbitrary task text.
            body['system'] = [{'type': 'text', 'text': system,
                               'cache_control': {'type': 'ephemeral'}}]
        return body

    def count(self, system, prompt):
        return post(self.url + '/count_tokens', self.headers,
                    self.body(system, prompt))['input_tokens']

    def complete(self, system, prompt, max_tokens):
        body = {**self.body(system, prompt), 'max_tokens': max_tokens}
        if not self.stream:
            r = post(self.url, self.headers, body)
            return anthropic_reply('\n'.join(x['text'] for x in r['content'] if x['type'] == 'text'),
                                   r.get('usage', {}), finish=r.get('stop_reason'))
        start = time.perf_counter()
        first = last = None
        usage, parts, finish, done = {}, [], None, False
        for e in events(self.url, self.headers, {**body, 'stream': True}):
            if e is None:
                continue
            kind = e.get('type')
            if kind == 'error':
                raise RuntimeError('Provider stream error')
            if kind == 'message_start':
                usage.update(e['message'].get('usage', {}))
            elif kind == 'message_delta':
                usage.update(e.get('usage', {}))
                finish = e.get('delta', {}).get('stop_reason', finish)
            elif kind == 'content_block_delta' and e.get('delta', {}).get('type') == 'text_delta':
                text = e['delta'].get('text', '')
                if text:
                    last = (time.perf_counter() - start) * 1000
                    first = last if first is None else first
                    parts.append(text)
            elif kind == 'message_stop':
                done = True
        if not done:
            raise RuntimeError('Incomplete provider stream')
        return anthropic_reply(''.join(parts), usage, first, last, finish)


def anthropic_reply(text, usage, first=None, last=None, finish=None):
    base = usage.get('input_tokens')
    read, write = usage.get('cache_read_input_tokens', 0), usage.get('cache_creation_input_tokens', 0)
    total = None if base is None else base + read + write
    return Reply(text, total, usage.get('output_tokens'), read if base is not None else None,
                 write if base is not None else None, first, last, finish)


class OpenAICompatible:
    def __init__(self, model, base_url, key, *, tokenize=False, stream=False, output_parameter='max_tokens'):
        self.model, self.url = model, base_url.rstrip('/') + '/chat/completions'
        base = base_url.rstrip('/')
        self.tokenize_url = (base[:-3] if base.endswith('/v1') else base) + '/tokenize'
        self.headers = {'Authorization': 'Bearer ' + key} if key else {}
        self.remote_count, self.stream = tokenize, stream
        self.count_mode = 'vllm_tokenize_api' if tokenize else 'byte_proxy'
        if output_parameter not in ('max_tokens', 'max_completion_tokens'):
            raise ValueError('Unsupported output parameter')
        self.output_parameter = output_parameter

    def body(self, system, prompt):
        return {'model': self.model, 'messages': [
            {'role': 'system', 'content': system}, {'role': 'user', 'content': prompt}]}

    def count(self, system, prompt):
        if not self.remote_count:
            return approximate(system, prompt)
        return post(self.tokenize_url, self.headers,
                    {**self.body(system, prompt), 'add_generation_prompt': True})['count']

    def complete(self, system, prompt, max_tokens):
        body = {**self.body(system, prompt), self.output_parameter: max_tokens}
        if not self.stream:
            r = post(self.url, self.headers, body)
            choice = r['choices'][0]
            return openai_reply(choice['message']['content'] or '', r.get('usage') or {},
                                finish=choice.get('finish_reason'))
        start = time.perf_counter()
        first = last = None
        parts, usage, finish, done = [], {}, None, False
        for e in events(self.url, self.headers, {**body, 'stream': True,
                         'stream_options': {'include_usage': True}}):
            if e is None:
                done = True
                break
            if 'error' in e:
                raise RuntimeError('Provider stream error')
            if e.get('usage'):
                usage = e['usage']
            for choice in e.get('choices', []):
                text = choice.get('delta', {}).get('content') or ''
                if text:
                    last = (time.perf_counter() - start) * 1000
                    first = last if first is None else first
                    parts.append(text)
                finish = choice.get('finish_reason') or finish
        if not done:
            raise RuntimeError('Incomplete provider stream')
        return openai_reply(''.join(parts), usage, first, last, finish)


def openai_reply(text, usage, first=None, last=None, finish=None):
    detail = usage.get('prompt_tokens_details') or {}
    return Reply(text, usage.get('prompt_tokens'), usage.get('completion_tokens'),
                 detail.get('cached_tokens'), detail.get('cache_write_tokens'), first, last, finish)
