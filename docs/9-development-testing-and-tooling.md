# Development, testing and tooling

Work from the repository root with [uv](https://docs.astral.sh/uv/).
The [Python pin](../.python-version) selects 3.15. Use the checkout's
environment so subprocesses can find tools such as Ruff.

```sh
uv sync --locked
uv run naughty --version
uv run ruff format --check .
uv run ruff check .
uv run ty check
uv run pytest
```

## Choose checks for a change

| Change | Start here |
| --- | --- |
| Public API or import behavior | [Package map](1.2-package-layout-and-public-api.md) and `uv run pytest tests/test_behavior_cli.py` |
| Engine, adapters or accounting | [Test suite guide](9.2-test-suite-organization.md) for fixtures and regression suites |
| README or manual links | `uv run pytest tests/test_behavior_cli.py -k 'documentation_links or license'` |
| Project scaffold, skill or campaign scripts | [Skill and templates](9.3-agent-skill-and-project-templates.md) and an installation from the built wheel |
| Packaging or dependencies | [Build and static analysis](9.1-build-dependencies-and-static-analysis.md) |

When changing a public contract, update examples and tests together. The
[pre-1.0 policy](../README.md#before-10) also covers persisted state and caches.
