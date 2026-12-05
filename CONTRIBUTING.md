# Contributing

Thanks for helping improve Lily. Keep changes focused and preserve the local-first,
user-controlled design.

## Development setup

Lily supports Python 3.12. Clone the repository, create a virtual environment, then run:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[test]'
python -m pytest
```

Install `.[voice]` only when working on the optional audio integrations. Tests should
mock model and hardware boundaries so they do not need Ollama, audio devices, or model
downloads.

## Pull requests

- Explain the user-visible behavior and any configuration changes.
- Add tests for behavior changes and run `python -m pytest`.
- Keep secrets, personal databases, recordings, and model weights out of commits.
- Do not add a paid cloud inference dependency to the default install.
- Update the README when commands, limitations, or configuration change.
