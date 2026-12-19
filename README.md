# AI GitHub Repository Analyst

A read-only agent that inspects GitHub or local repositories and produces Markdown reports with verified source citations.

## Current agent graph

![Compiled single-agent graph showing the model, repository tools, and planning and call-limit middleware](docs/agent-graph.png)

The diagram comes from the same compiled agent that runs analyses. Dashed arrows represent conditional transitions. The investigation gate wraps the model call and controls tool and response-format availability within that node.

To regenerate the PNG, install Graphviz and run this from the project root:

```bash
uv run --locked python draw_agent.py
```

The script renders locally and uses a placeholder model. It requires no model credentials.
