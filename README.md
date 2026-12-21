# AI GitHub Repository Analyst

A read-only agent that inspects GitHub or local repositories and produces Markdown reports with verified source citations.

## Run an analysis

Set `OPENAI_API_KEY` in the environment or the project’s `.env` file. The OpenAI default is `gpt-6-luna`. Use `--model` to select a different model or to name an Ollama model. From the project root, run the same architecture task with each agent:

```bash
uv run --locked python -m repo_analyst \
  --repo tests/fixtures/analyst_repository --mode architecture \
  --provider openai --agent baseline

uv run --locked python -m repo_analyst \
  --repo tests/fixtures/analyst_repository --mode architecture \
  --provider openai --agent deep
```

Omitting `--agent` selects the baseline. Both variants print Markdown to the terminal. Use `--output` with a new file outside the repository being analyzed to save the report.

Use `--agent multi` for specialist delegation. Full analysis uses all four specialists. A targeted mode uses its matching specialist. Custom mode uses the task to select specialists.

```bash
uv run --locked python -m repo_analyst \
  --repo tests/fixtures/analyst_repository --mode architecture \
  --provider openai --agent multi --output architecture-report.md
```

The `deep` and `multi` variants use a report writer to explain the verified findings in plain language. If the writer fails or has too little verified evidence, the CLI renders the verified data directly. Reports include findings, plan progress, coverage, and limitations, including for incomplete investigations.

The architecture specialist maps the major components and, when supported by the source, one representative execution sequence. Each node, connection, and sequence step carries its own file and line reference. Reports embed both diagrams as Mermaid directly beside the relevant narrative and source citations.

In `--agent multi --mode architecture`, the report includes a checklist for entry points, main components, a cross-component execution path, and storage or external boundaries. The coordinator uses one follow-up attempt by default when the cited source or diagram connections leave a gap. Remaining gaps make the analysis incomplete and appear in the report.

Saving `architecture-report.md` also creates `architecture-report.json` with the findings, evidence, specialist outcomes, coverage, and artifact status. Available diagrams are saved as `architecture-report.architecture.mmd` and `architecture-report.sequence.mmd`. With Graphviz on PATH, the CLI also renders matching PNGs locally. The report lists which files were saved and why any companion file is missing.

Both report formats include local timing and call counts for investigation and report writing. Investigation includes delegated model calls, planning, and tools. Report writing has its own metrics for `deep` and `multi`. Counts cover LangChain invocations and their errors, including recoverable repository tool errors. The reports show token totals for the calls that supplied usage. Phase timings exclude checkout, citation validation, and artifact export.

## Run the Gradio app

Install Git and uv, then run `uv sync --locked` from the project root. For OpenAI, set `OPENAI_API_KEY` in the environment or the project's `.env` file.

```bash
uv run --locked python -m repo_analyst.ui --provider openai
```

Open the local URL printed in the terminal. Enter a public GitHub repository and optionally choose a branch. Select Full, Architecture, Security, Code quality, Testing, or Custom. Custom requires a task. For the other modes, the task is an optional focus.

1. Click **Propose plan** to see the scope and ordered steps.
2. Click **Approve** to start the multi-agent analysis. To revise it, enter feedback and click **Request changes**, then review the updated plan. **Cancel** discards the pending plan.
3. Follow the plan progress while the agent investigates and writes the report. The verified Markdown appears below the plan, including available findings and limitations for an incomplete run.

Use **Report downloads** below the report to save the Markdown, structured JSON, and any verified architecture or sequence diagrams as `.mmd` files. The Markdown includes the Mermaid diagrams inline. Save anything you want to keep before starting another plan, changing the scope, or closing the page.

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
