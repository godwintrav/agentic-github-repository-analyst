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

Use `--agent multi` for specialist delegation. Full analysis uses all four specialists. A targeted mode uses its matching specialist. Custom mode uses the task to select specialists.

```bash
uv run --locked python -m repo_analyst \
  --repo tests/fixtures/analyst_repository --mode architecture \
  --provider openai --model gpt-5.4-mini --agent multi --output architecture-report.md
```

The architecture specialist describes the system’s components and, when supported by the source, one representative execution sequence. The report includes a styled left-to-right Mermaid flowchart and a separate Mermaid sequence diagram. Each view includes the source lines behind it.

Saving the report exports `architecture-report.architecture.mmd` and `architecture-report.sequence.mmd` for the available views. With Graphviz on PATH, the CLI also renders matching PNGs locally.

## Trace a CLI run with LangSmith

Add these settings to the project’s `.env` file, then run the same CLI command with a new output filename:

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-langsmith-key
LANGSMITH_PROJECT=repo-analyst
```

Open that project in LangSmith and inspect the `task` span for the architecture specialist’s draft and the `Validate report` span for diagram exclusions. Tracing sends prompts, tool results with repository excerpts, and model output to LangSmith. Set `LANGSMITH_HIDE_INPUTS=true` and `LANGSMITH_HIDE_OUTPUTS=true` to hide those payloads and retain the run tree. Set `LANGSMITH_ENDPOINT` if your workspace uses a non-default API endpoint.

## Baseline agent graph

![Compiled single-agent graph showing the model, repository tools, and planning and call-limit middleware](docs/agent-graph.png)

The diagram comes from the compiled `create_agent` baseline. Dashed arrows represent conditional transitions. The investigation gate wraps the model call and controls tool and response-format availability within that node.

To regenerate the PNG, install Graphviz and run this from the project root:

```bash
uv run --locked python draw_agent.py
```

The script renders locally and uses a placeholder model. It requires no model credentials.
