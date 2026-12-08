# Contributing

Small fixes, reproducible bug reports, and documentation improvements are welcome. For larger changes, open an issue to describe the problem first.

Follow the setup in [README.md](./README.md). Keep generator changes general: preserve lecture explanations, examples, qualifications, and source references. NotebookLM handles study aids after export.

## Checks

From the repository root with backend and frontend dependencies installed:

```powershell
# Windows
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests
```

```sh
# macOS / Linux
.venv/bin/python -m unittest discover -s backend/tests
```

```sh
npm --prefix frontend test
npm --prefix frontend run build
```

Automated checks do not establish live note quality or cross-platform desktop behavior. For pipeline changes, describe any source comparison you performed and any live API usage. For desktop changes, report which operating system and whether you tested source or packaged builds.

## Bug reports and pull requests

Include reproduction steps, your operating system, whether you used desktop or web mode, and relevant sanitized error messages. For note-quality issues, supply a short example you have permission to share and explain the expected meaning.

Never include API keys, `.env`, private lecture recordings, or your runtime `data` directory. Describe changes and checks in your pull request; keep unrelated changes separate.
