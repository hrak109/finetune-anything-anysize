# Contributing to `rightsize-llm`

Contributions are welcome! Whether you are adding a new model mapping, an example `TaskSpec` recipe, a backend improvement, or a bug fix, please follow these guidelines.

## Development Setup

```bash
git clone https://github.com/<owner>/rightsize-llm.git
cd rightsize-llm
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```

## Common Contributions

- **Adding a model to the registry:** Edit `src/rightsize_llm/models/registry.py` with the HuggingFace repo ID, Ollama tag, parameter count, and exact chat-template markers (`instruction_part`, `response_part`), and add a resolution test in `tests/test_registry_and_config.py`.
- **Adding a public example recipe:** Create a self-contained folder under `examples/<your_task>/` with `experiment.yaml`, synthetic sample data (no private/PII data), and an optional custom `TaskSpec` plugin.
- **Core engine / validator changes:** Include unit tests under `tests/` that run cleanly on CPU without requiring a GPU or external API keys.

## Pull Request Checklist

1. `pytest -v` passes with zero failures.
2. Code is clean, readable, and contains no credentials, PII, or environment-specific paths.
3. All contributions are licensed under the [Apache License 2.0](LICENSE).
