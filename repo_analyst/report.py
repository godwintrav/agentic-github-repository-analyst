"""Validate source citations and render the baseline Markdown report."""

from collections import Counter
from dataclasses import dataclass
import json
import re

from .analyst import AnalysisResult
from .diagrams import Flowchart, SequenceDiagram, build_flowchart, build_sequence
from .exploration import ExplorationError, RepositoryExplorer
from .findings import Finding, SourceCitation, SourceRange
from .redaction import redact_source
from .request import AnalysisRequest
from .specialists import ArchitectureDraft


@dataclass(frozen=True)
class PreparedReport:
    """Keep the report text and validated flowchart available after checkout cleanup."""

    markdown: str
    diagram: Flowchart | None
    diagram_exclusions: tuple[str, ...] = ()
    sequence: SequenceDiagram | None = None


def _matching_excerpt(evidence: str, source: str) -> str | None:
    """Accept exact source text or a JSON-quoted string containing that text."""
    candidates = [evidence]
    if evidence.strip().startswith('"'):
        try:
            decoded = json.loads(evidence)
        except json.JSONDecodeError:
            decoded = None
        if isinstance(decoded, str):
            candidates.append(decoded)
    for candidate in candidates:
        candidate = candidate.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
        if candidate.strip() and candidate in source:
            return candidate
    return None


def validate_findings(
    findings: list[Finding], explorer: RepositoryExplorer
) -> tuple[list[Finding], Counter[str]]:
    """Reread citations through the filtered explorer and count rejection reasons."""
    accepted = []
    rejected: Counter[str] = Counter()
    for finding in findings:
        try:
            excerpt = _validate_citation(finding, explorer)
        except ValueError as exc:
            rejected[str(exc)] += 1
            continue
        accepted.append(finding.model_copy(update={"evidence": excerpt}))
    return accepted, rejected


def _validate_citation(citation: SourceCitation, explorer: RepositoryExplorer) -> str:
    """Return the exact cited excerpt or raise a safe validation reason."""
    source = _read_cited_source(citation, explorer)
    excerpt = _matching_excerpt(citation.evidence, source)
    if excerpt is None:
        raise ValueError("Excerpt did not match the cited source")
    return excerpt


def _read_cited_source(citation: SourceRange, explorer: RepositoryExplorer) -> str:
    """Retrieve the exact source range through the redacting explorer."""
    if citation.start_line < 1 or citation.end_line < citation.start_line:
        raise ValueError("Invalid line range")
    try:
        result = explorer.read_file(citation.file_path, citation.start_line, citation.end_line)
    except ExplorationError as exc:
        raise ValueError("File or line range unavailable through the source explorer") from exc
    return "\n".join(line["text"] for line in result["lines"])


def _validate_read_range(citation: SourceRange, result: AnalysisResult, explorer: RepositoryExplorer) -> None:
    """Check that a diagram reference names nonempty source exposed by a repository read."""
    source = _read_cited_source(citation, explorer)
    file_coverage = result.coverage["files"].get(citation.file_path, {})
    read_lines = set(file_coverage.get("lines_by_tool", {}).get("read_file", ()))
    if not source.strip() or not all(
        line in read_lines for line in range(citation.start_line, citation.end_line + 1)
    ):
        raise ValueError("The cited lines need a repository read with source content.")


def _report_diagram(
    result: AnalysisResult, explorer: RepositoryExplorer,
) -> tuple[Flowchart | None, SequenceDiagram | None, list[str], list[str]]:
    """Select a diagram with supported syntax and citations for every component and connection."""
    exclusions = []
    for outcome in result.delegations:
        if not isinstance(outcome.draft, ArchitectureDraft) or outcome.draft.diagram is None:
            continue
        diagram = outcome.draft.diagram
        try:
            diagram_text = diagram.model_dump_json(exclude={"sequence"})
            if redact_source(diagram_text) != diagram_text:
                raise ValueError("The diagram contains a recognized credential.")
            chart = build_flowchart(diagram)
            supported = set()
            citations = {}
            for citation in diagram.citations:
                element = re.sub(r"\s*-->\s*", " --> ", citation.element.strip())
                if element not in chart.elements:
                    exclusions.append(f"- Diagram citation ignored — {_text(element)} is outside the diagram.")
                    continue
                try:
                    _validate_read_range(citation, result, explorer)
                except ValueError as exc:
                    exclusions.append(
                        f"- Diagram citation excluded — {_text(element)} at {_text(citation.file_path)}, "
                        f"lines {citation.start_line}–{citation.end_line} — {_text(str(exc))}"
                    )
                    continue
                supported.add(element)
                citations.setdefault(element, []).append(
                    f"- {_text(element)} — {_text(citation.file_path)}, "
                    f"lines {citation.start_line}–{citation.end_line}"
                )
            nodes = [node for node in diagram.nodes if node.id in supported]
            edges = [
                edge for edge in diagram.edges
                if {edge.source, edge.target, f"{edge.source} --> {edge.target}"} <= supported
            ]
            if not nodes:
                raise ValueError("No component had a valid source citation.")
            retained = build_flowchart(diagram.model_copy(update={"nodes": nodes, "edges": edges}))
            omitted = chart.elements - retained.elements
            if omitted:
                exclusions.append(
                    "- Architecture diagram is partial. Omitted elements without usable citation coverage — "
                    + ", ".join(_text(element) for element in sorted(omitted))
                )
            chart = retained
        except ValueError as exc:
            exclusions.append(f"- Architecture diagram excluded — {_text(str(exc))}")
            continue
        fence = chr(96) * 3
        references = [line for element in sorted(chart.elements) for line in citations[element]]
        lines = ["## Architecture diagram", "", fence + "mermaid", chart.mermaid.rstrip(), fence, "", *references, ""]
        sequence = None
        if diagram.sequence:
            try:
                sequence_citations = []
                for step in diagram.sequence:
                    if redact_source(step.label) != step.label:
                        raise ValueError("A sequence label contains a recognized credential.")
                    _validate_read_range(step, result, explorer)
                    sequence_citations.append(
                        f"- {_text(step.label)} — {_text(step.file_path)}, lines {step.start_line}–{step.end_line}"
                    )
                sequence = build_sequence(diagram, chart)
            except ValueError as exc:
                exclusions.append(f"- Architecture sequence excluded — {_text(str(exc))}")
            else:
                lines.extend([
                    "## Execution sequence", "", fence + "mermaid", sequence.mermaid.rstrip(),
                    fence, "", *sequence_citations, "",
                ])
        return chart, sequence, lines, exclusions
    return None, None, [], exclusions


def _text(value: str) -> str:
    """Escape Markdown markup and mask recognized credentials in prose."""
    value = " ".join(redact_source(value).splitlines())
    return re.sub(r"([\\\x60*_{}\[\]()#+<>|&])", r"\\\1", value)


def _finding_lines(finding: Finding) -> list[str]:
    """Render one finding and quote its verified excerpt in a code fence."""
    evidence = redact_source(finding.evidence)
    backticks = max((len(match[0]) for match in re.finditer(r"\x60+", evidence)), default=0)
    fence = chr(96) * max(3, backticks + 1)
    return [
        f"### {_text(finding.title)}",
        "",
        f"- {finding.category} · {finding.severity} severity · {finding.confidence} confidence",
        f"- {_text(finding.file_path)}, lines {finding.start_line}–{finding.end_line}",
        "",
        _text(finding.description),
        "",
        f"**Impact** — {_text(finding.impact)}",
        "",
        f"**Recommendation** — {_text(finding.recommendation)}",
        "",
        fence,
        evidence,
        fence,
        "",
    ]


def render_report(
    request: AnalysisRequest,
    result: AnalysisResult,
    explorer: RepositoryExplorer,
    *,
    agent_name: str | None = None,
) -> str:
    """Validate the draft against the open checkout and render the analysis report."""
    return prepare_report(request, result, explorer, agent_name=agent_name).markdown


def prepare_report(
    request: AnalysisRequest,
    result: AnalysisResult,
    explorer: RepositoryExplorer,
    *,
    agent_name: str | None = None,
) -> PreparedReport:
    """Combine verified specialist evidence and prepare both report outputs."""
    repo = explorer.repository
    draft = result.draft
    candidates = {finding.model_dump_json(): finding for finding in draft.findings} if draft else {}
    specialists = []
    specialist_limitations = []
    for outcome in result.delegations:
        if outcome.draft is None:
            specialists.append(f"- {_text(outcome.specialist)} — failed. {_text(outcome.error or 'No draft returned.')}")
            continue
        child = outcome.draft
        verified, _ = validate_findings(child.findings, explorer)
        specialists.append(
            f"- {_text(outcome.specialist)} — completed. "
            f"Verified citations: {len(verified)}. Excluded: {len(child.findings) - len(verified)}."
        )
        for finding in child.findings:
            candidates.setdefault(finding.model_dump_json(), finding)
        if outcome.specialist == "architecture" and verified and len(verified) == len(child.findings) and child.summary:
            specialists.extend(["", _text(child.summary), ""])
        specialist_limitations.extend(f"{outcome.specialist} — {item}" for item in child.limitations)
    findings, rejected = validate_findings(list(candidates.values()), explorer)
    diagram, sequence, diagram_lines, diagram_exclusions = _report_diagram(result, explorer)
    lines = [
        f"# Repository analysis — {_text(repo.name)}",
        "",
        f"- Source — {_text(repo.source)}",
        f"- Snapshot — {repo.snapshot}",
        f"- Branch — {_text(repo.branch or 'Unavailable')}",
        f"- Commit — {_text(repo.commit or 'Unavailable')}",
        f"- Mode — {request.mode}",
        f"- Task — {_text(request.task or 'Default for the selected mode')}",
        f"- Status — {result.status}",
    ]
    if agent_name is not None:
        lines.append(f"- Agent — {_text(agent_name)}")
    if result.reason:
        lines.append(f"- Reason — {_text(result.reason)}")
    if draft and draft.summary and not rejected:
        lines.extend(["", "## Analyst summary", "", _text(draft.summary)])

    lines.extend(["", "## Findings", ""])
    lines.append(f"Findings with verified citations: {len(findings)}. Excluded: {sum(rejected.values())}.")
    lines.extend(f"- {reason} ({count})" for reason, count in sorted(rejected.items()))
    lines.append("")
    for finding in findings:
        lines.extend(_finding_lines(finding))
    if specialists or agent_name == "multi":
        lines.extend(["## Specialist participation", "", *(specialists or ["No specialist completed a call."]), ""])
    if diagram is not None:
        lines.extend(diagram_lines)

    lines.extend(["## Plan", ""])
    lines.extend(
        [f"- {_text(item['status'])} — {_text(item['content'])}" for item in result.plan]
        or ["No plan was recorded."]
    )
    lines.extend(["", "## Source coverage", "", f"Source returned from {result.coverage['file_count']} files."])
    for path, detail in result.coverage["files"].items():
        counts = ", ".join(f"{tool} ({len(numbers)} lines)" for tool, numbers in detail["lines_by_tool"].items())
        scope = "full read" if detail["full_read"] else "partial read or preview"
        lines.append(f"- {_text(path)} — {scope}. {_text(counts)}.")

    lines.extend(["", "## Limitations", ""])
    lines.append("- Citation checks establish that the excerpt exists in the cited source.")
    if repo.snapshot == "working-tree":
        lines.append("- Files reflect the local working tree, which may include uncommitted edits.")
    if rejected:
        lines.append("- The draft summary was omitted because some citations failed validation.")
    if draft:
        lines.extend(f"- {_text(limitation)}" for limitation in draft.limitations)
    lines.extend(f"- {_text(limitation)}" for limitation in specialist_limitations)
    lines.extend(diagram_exclusions)
    return PreparedReport("\n".join(lines) + "\n", diagram, tuple(diagram_exclusions), sequence)
