# Contributing

Issues and pull requests are welcome. Start by running `python -m unittest discover -s tests -v` from the repository root. Keep the default path runnable offline with Python 3.10+ and no API key. Add a regression test for each behavioral change. Use synthetic or publicly licensed fixtures only; never include confidential source, credentials or private prompts in tests, logs or bug reports.

For benchmark contributions, provide the fixture, configuration, model ID, provider, baseline, raw token usage and latency, plus a quality metric. Keep estimated input units distinct from provider-reported tokens. Report failed and skipped calls. Avoid unsupported performance claims.

Potential first contributions: exact token accounting for compatible endpoints, configurable chunking, retrieval relevance tests, bounded parallel scheduling, and benchmark fixtures with known answers. Please open an issue before introducing new dependencies or changing the public configuration format.
