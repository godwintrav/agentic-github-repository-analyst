# AI GitHub Repository Analyst

A read-only agent that inspects GitHub or local repositories and produces Markdown reports with verified source citations.

## Run an analysis

Set `OPENAI_API_KEY` in the environment or the project’s `.env` file. From the project root, run the same architecture task with each agent:

```bash
uv run --locked python -m repo_analyst \
  --repo tests/fixtures/analyst_repository --mode architecture \
  --provider openai --model gpt-5.4-mini --agent baseline

uv run --locked python -m repo_analyst \
  --repo tests/fixtures/analyst_repository --mode architecture \
  --provider openai --model gpt-5.4-mini --agent deep
```

Omitting `--agent` selects the baseline. Both variants print Markdown to the terminal. Use `--output` with a new file outside the repository being analyzed to save the report.

## Baseline agent graph

![Compiled single-agent graph showing the model, repository tools, and planning and call-limit middleware](docs/agent-graph.png)

The diagram comes from the compiled `create_agent` baseline. Dashed arrows represent conditional transitions. The investigation gate wraps the model call and controls tool and response-format availability within that node.

To regenerate the PNG, install Graphviz and run this from the project root:

```bash
uv run --locked python draw_agent.py
```

The script renders locally and uses a placeholder model. It requires no model credentials.
