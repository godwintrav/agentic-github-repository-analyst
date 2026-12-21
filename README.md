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

The `deep` and `multi` variants use a report writer to explain the verified findings in plain language. If the writer fails or has too little verified evidence, the CLI renders the verified data directly. Reports include findings, plan progress, coverage, and limitations, including for incomplete investigations.

The architecture specialist maps the major components and, when supported by the source, one representative execution sequence. Each node, connection, and sequence step carries its own file and line reference. Reports embed both diagrams as Mermaid directly beside the relevant narrative and source citations.

In `--agent multi --mode architecture`, the report includes a checklist for entry points, main components, a cross-component execution path, and storage or external boundaries. The coordinator uses one follow-up attempt by default when the cited source or diagram connections leave a gap. Remaining gaps make the analysis incomplete and appear in the report.

Saving `architecture-report.md` also creates `architecture-report.json` with the findings, evidence, specialist outcomes, coverage, and artifact status. Available diagrams are saved as `architecture-report.architecture.mmd` and `architecture-report.sequence.mmd`. With Graphviz on PATH, the CLI also renders matching PNGs locally. The report lists which files were saved and why any companion file is missing.

Both report formats include local timing and call counts for investigation and report writing. Investigation includes delegated model calls, planning, and tools. Report writing has its own metrics for `deep` and `multi`. Counts cover LangChain invocations and their errors, including recoverable repository tool errors. The reports show token totals for the calls that supplied usage. Phase timings exclude checkout, citation validation, and artifact export.

## Run the Gradio app

```bash
uv run --locked python -m repo_analyst.ui --provider openai --model gpt-5.4-mini
```

Open the local URL printed in the terminal. Enter a public GitHub repository and choose an analysis mode. **Propose plan** shows the scope and ordered steps. Approve to start the multi-agent analysis, request changes with feedback, or cancel. After report writing, the verified Markdown report appears below the investigation plan. Partial results also show their available findings and limitations.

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
