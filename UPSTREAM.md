# Upstream sources and notices

This handoff contains original DRM implementation and model artifacts. A license for those artifacts is pending owner review.

- **TinyStories** is fetched by pinned revision from [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). Dataset metadata declares CDLA Sharing 1.0. Training corpus files are acquired separately.
- **FineWeb-Edu** is fetched by pinned revision from [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu). Dataset metadata declares ODC-By. Check `replay/part08/pins.json` for revision and acquisition receipts and follow the upstream source terms.
- **GPT-2** reference weights are acquired separately from [OpenAI's GPT-2 repository](https://github.com/openai/gpt-2) or the pinned model mirror. The downloadable original vocabulary is accessed through [OpenAI's tiktoken](https://github.com/openai/tiktoken), and its mapping is independently checked against a recorded hash. Neither GPT-2 weights nor its vocabulary payload is bundled.
- **Names** is fetched from the pinned [makemore](https://github.com/karpathy/makemore) source. Its upstream license is included under `notices/` as a reference.
- **Published comparison checkpoints and benchmark tasks** are obtained from their upstream providers. Their source and task revisions are recorded with the evaluation. Consult their model cards, task documentation and license files before redistributing.

Dependency versions are recorded in `uv.lock`. See [primary references](docs/references.md) for the research behind the series.
