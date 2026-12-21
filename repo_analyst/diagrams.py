"""Parse and locally render the architecture specialist's Mermaid flowcharts."""

from dataclasses import dataclass
import json
import shutil
import subprocess
from textwrap import fill


from .specialists import ArchitectureDiagram


@dataclass(frozen=True)
class Flowchart:
    """Hold the flowchart source and its parsed nodes and edges."""

    mermaid: str
    direction: str
    nodes: dict[str, str]
    edges: list[tuple[str, str, str | None]]

    @property
    def elements(self) -> set[str]:
        """Return the node and edge identifiers required by the citation contract."""
        return set(self.nodes) | {f"{start} --> {end}" for start, end, _ in self.edges}


@dataclass(frozen=True)
class SequenceDiagram:
    """Hold a Mermaid sequence and the ordered interactions for PNG export."""

    mermaid: str
    participants: dict[str, str]
    steps: list[tuple[str, str, str, bool]]


_COLORS = {
    "entry": ("#1e1b4b", "#6366f1"),
    "component": ("#2e1065", "#8b5cf6"),
    "endpoint": ("#0f172a", "#3b82f6"),
}


def _node_roles(nodes: dict[str, str], edges: list[tuple[str, str, str | None]]) -> dict[str, str]:
    """Use graph position to distinguish entry, intermediate, and terminal components."""
    incoming = {target for _, target, _ in edges}
    outgoing = {source for source, _, _ in edges}
    return {
        node: "entry" if node in outgoing - incoming else
        "endpoint" if node in incoming - outgoing else "component"
        for node in nodes
    }


def _mermaid_label(label: str) -> str:
    """Encode punctuation that Mermaid could interpret as flowchart syntax."""
    return "".join(
        character if character.isalnum() or character in " ._()/,:+-" else f"#{ord(character)};"
        for character in label
    )


def build_flowchart(diagram: ArchitectureDiagram) -> Flowchart:
    """Generate Mermaid from validated component IDs, labels, and connections."""
    nodes = {}
    for node in diagram.nodes:
        label = " ".join(node.label.split())
        if not node.id.strip() or node.id in nodes or not label:
            raise ValueError("Diagram components need unique IDs and nonblank labels.")
        nodes[node.id] = label

    identifiers = {node: f"node_{index}" for index, node in enumerate(nodes, start=1)}
    # SVG labels keep the node colors independent of a Markdown viewer's HTML text styles.
    lines = ["---", "config:", "  htmlLabels: false", "---", "flowchart LR"]
    for node, label in nodes.items():
        lines.append(f'    {identifiers[node]}["{_mermaid_label(label)}"]')

    edges = []
    for edge in diagram.edges:
        if edge.source not in nodes or edge.target not in nodes:
            raise ValueError("A diagram connection references an unknown component.")
        label = " ".join(edge.label.split()) if edge.label else None
        edge_label = f'|"{_mermaid_label(label)}"|' if label else ""
        lines.append(f"    {identifiers[edge.source]} -->{edge_label} {identifiers[edge.target]}")
        edges.append((edge.source, edge.target, label))
    for role, (background, border) in _COLORS.items():
        lines.append(f"    classDef {role} fill:{background},stroke:{border},color:#fff,stroke-width:2px")
    for node, role in _node_roles(nodes, edges).items():
        lines.append(f"    class {identifiers[node]} {role}")
    return Flowchart("\n".join(lines) + "\n", "LR", nodes, edges)


def build_sequence(diagram: ArchitectureDiagram, chart: Flowchart) -> SequenceDiagram:
    """Serialize the specialist's ordered interactions using safe Mermaid identifiers."""
    participants = {}
    steps = []
    for step in diagram.sequence:
        if step.source not in chart.nodes or step.target not in chart.nodes:
            raise ValueError("A sequence step references an unknown component.")
        label = " ".join(step.label.split())
        if not label:
            raise ValueError("A sequence step needs a message label.")
        for node in (step.source, step.target):
            participants[node] = chart.nodes[node]
        steps.append((step.source, step.target, label, step.is_return))
    ids = {node: f"participant_{index}" for index, node in enumerate(participants, start=1)}
    lines = ["sequenceDiagram"]
    lines.extend(f"    participant {ids[node]} as {_mermaid_label(name)}" for node, name in participants.items())
    for source, target, label, is_return in steps:
        arrow = "-->>" if is_return else "->>"
        lines.append(f"    {ids[source]}{arrow}{ids[target]}: {_mermaid_label(label)}")
    return SequenceDiagram("\n".join(lines) + "\n", participants, steps)


def render_flowchart_png(flowchart: Flowchart) -> bytes:
    """Render a polished left-to-right flowchart locally with Graphviz."""
    lines = [
        "digraph {", f"rankdir={flowchart.direction};",
        'graph [bgcolor="#ffffff", pad=0.28, nodesep=0.45, ranksep=0.7, dpi=144];',
        'node [shape=box, style="rounded,filled", fontname="Helvetica", fontcolor=white, margin="0.18,0.12", penwidth=2];',
        'edge [color="#475569", fontcolor="#334155", fontname="Helvetica", penwidth=1.5];',
    ]
    roles = _node_roles(flowchart.nodes, flowchart.edges)
    for identifier, label in flowchart.nodes.items():
        background, border = _COLORS[roles[identifier]]
        label = json.dumps(fill(label, 30), ensure_ascii=False)
        lines.append(f'{json.dumps(identifier)} [label={label}, fillcolor="{background}", color="{border}"];')
    for start, end, label in flowchart.edges:
        edge = f"{json.dumps(start)} -> {json.dumps(end)}"
        lines.append(edge + (f" [label={json.dumps(fill(label, 22), ensure_ascii=False)}];" if label else ";"))
    return _render_png(lines)


def render_sequence_png(sequence: SequenceDiagram) -> bytes:
    """Render ordered messages and participant lifelines at fixed Graphviz positions."""
    lines = [
        "digraph {",
        'graph [bgcolor=white, pad=0.3, dpi=144, splines=line];',
        'node [fontname="Helvetica", fontsize=12];',
        'edge [color="#475569", penwidth=1.4, arrowsize=0.7];',
    ]
    positions = {node: index * 220 for index, node in enumerate(sequence.participants)}
    top = len(sequence.steps) * 64 + 52
    previous = {}
    for index, (node, label) in enumerate(sequence.participants.items()):
        header = f"head{index}"
        x = positions[node]
        title = json.dumps(fill(label, 24), ensure_ascii=False)
        lines.append(
            f'{header} [pos="{x},{top}!", label={title}, shape=box, style="rounded,filled", '
            'fillcolor="#2e1065", color="#8b5cf6", fontcolor=white, margin="0.16,0.10", penwidth=2];'
        )
        previous[node] = header
    for index, (source, target, label, is_return) in enumerate(sequence.steps):
        y = top - (index + 1) * 64
        row = {}
        for column, (node, x) in enumerate(positions.items()):
            point = f"point{index}_{column}"
            lines.append(f'{point} [pos="{x},{y}!", shape=point, width=0, label=""];')
            lines.append(f'{previous[node]} -> {point} [style=dashed, color="#cbd5e1", arrowhead=none];')
            row[node] = point
        style = "dashed" if is_return else "solid"
        left, right = positions[source], positions[target]
        if source == target:
            right += 72
            loop_top, loop_bottom, end = f"loop_top{index}", f"loop_bottom{index}", f"loop_end{index}"
            for point, x, point_y in (
                (loop_top, right, y), (loop_bottom, right, y - 18), (end, left, y - 18),
            ):
                lines.append(f'{point} [pos="{x},{point_y}!", shape=point, width=0, label=""];')
            lines.append(f"{row[source]} -> {loop_top} -> {loop_bottom} [style={style}, arrowhead=none];")
            lines.append(f"{loop_bottom} -> {end} [style={style}];")
            row[source] = end
        else:
            lines.append(f"{row[source]} -> {row[target]} [style={style}];")
        text = json.dumps(fill(label, 34), ensure_ascii=False)
        lines.append(f'label{index} [pos="{(left + right) / 2},{y + 18}!", shape=plaintext, label={text}];')
        previous = row
    return _render_png(lines, "-Kneato", "-n2")


def _render_png(lines: list[str], *options: str) -> bytes:
    """Run the local Graphviz renderer on application-generated DOT."""
    dot = shutil.which("dot")
    if dot is None:
        raise RuntimeError("Graphviz is unavailable. Install it to render architecture PNGs.")
    try:
        return subprocess.run(
            [dot, *options, "-Tpng"], input="\n".join([*lines, "}"]).encode(),
            capture_output=True, check=True, timeout=15,
        ).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("Graphviz could not render the architecture PNG.") from exc
