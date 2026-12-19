"""Save the current analyst graph as a PNG for the README."""

import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.runnables.graph import Graph

from repo_analyst.analyst import build_analyst
from repo_analyst.repository_tools import open_repository_run
from repo_analyst.request import AnalysisRequest


def _to_dot(graph: Graph) -> str:
    """Translate the compiled graph's nodes and edges into Graphviz DOT."""
    lines = [
        "digraph {",
        'graph [bgcolor="white", pad="0.25", dpi="144"];',
        'node [shape=box, style="rounded,filled", fillcolor="#f2f0ff", fontname="Helvetica"];',
    ]
    for node in graph.nodes.values():
        label = node.name.replace("Middleware.", "Middleware\n")
        lines.append(f"{json.dumps(node.id)} [label={json.dumps(label)}];")
    for edge in graph.edges:
        style = "dashed" if edge.conditional else "solid"
        lines.append(f"{json.dumps(edge.source)} -> {json.dumps(edge.target)} [style={style}];")
    return "\n".join([*lines, "}"])


def main() -> None:
    """Build the graph with a placeholder model and render it locally."""
    dot = shutil.which("dot")
    if dot is None:
        raise SystemExit("Install Graphviz so the dot command is available on PATH.")
    destination = Path(__file__).resolve().parent / "docs" / "agent-graph.png"
    with TemporaryDirectory(prefix="analyst-graph-") as directory:
        request = AnalysisRequest(repo=directory)
        with open_repository_run(request) as run:
            agent = build_analyst(run, GenericFakeChatModel(messages=iter(())))
            graph = agent.get_graph()
    png = subprocess.run([dot, "-Tpng"], input=_to_dot(graph).encode(), stdout=subprocess.PIPE, check=True).stdout
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(png)
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()
