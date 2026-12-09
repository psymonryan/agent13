# Contributing

Contributions are welcome! But not in the traditional PR sense.

## The Workflow

1. Found a bug or have a feature idea? → **Open a GitHub issue**
2. Describe what you want clearly (what problem does it solve?)
3. I'll review the issue and, when ready, use it as input to the agent
4. The agent implements it, I review the result, and if it's good → it ships

## Why Not Pull Requests?

This project is developed with AI assistance. Merging external PRs creates merge conflicts, requires careful review of unfamiliar code, and disrupts the single-developer workflow. Issues work better here.

## What I'm Looking For

- **Clear bug reports** - what did you expect vs what happened?
- **Feature requests with a use case** - why would this be useful?
- **Real-world usage feedback** - how are you using agent13? What could be better?

## Dependencies

The shipped wheel pins its **entire runtime dependency closure** to the exact versions in `uv.lock`, so an install gets the set CI tested rather than whatever happens to be latest that day. Release 0.7.0 floated 9 names and left `httpx2` (openai's transport) unpinned; it moved to a breaking version four days after the release and every fresh install died at startup while the suite stayed green.

`utils/pin_deps.py` owns that list. Only two things are hand-maintained:

- `[tool.agent13] roots` in `pyproject.toml` - what agent13 imports, plus any transitive we pin on purpose (`httpx2` is one). Add `==x.y.z` to a root to hold it still across an upgrade; a bare name is free to move.
- nothing else. `[project.dependencies]` is generated - never edit it by hand.

| I want to | run |
| --- | --- |
| check the pins are current | `uv run --frozen utils/pin_deps.py --check` |
| regenerate after the lock changed | `uv run utils/pin_deps.py` |
| upgrade the closure | `uv run utils/pin_deps.py --upgrade` |
| add or remove a dependency | edit `roots`, then `--upgrade` |

`--check` must keep `--frozen`: a bare `uv run` updates `uv.lock` to match `pyproject.toml` *before* the script starts, so a hand-edited pin would rewrite the lock and then agree with itself. `./release.sh` runs the check before every release, and the release workflow installs the built wheel in a clean venv and starts it, so a dependency that cannot run is caught before a user finds it.

## Getting Started

1. Check existing issues - your idea might already be there
2. Open a new issue with a clear title and description
3. Say hi - I'm happy to hear from you

Looking forward to hearing your ideas.
