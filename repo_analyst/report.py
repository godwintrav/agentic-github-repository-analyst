"""Validate source citations and render the baseline Markdown report."""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import json
import re
from typing import Literal
from urllib.parse import quote

from pydantic import TypeAdapter

from .analyst import AnalysisResult
from .diagrams import Flowchart, SequenceDiagram, build_flowchart, build_sequence
from .exploration import ExplorationError, RepositoryExplorer
from .findings import ArchitectureCoverageResult, DelegationResult, Finding, SourceCitation, SourceRange
from .metrics import PhaseMetrics
from .redaction import redact_source
from .report_writer import ReportNarrative
from .request import AnalysisCategory, AnalysisMode, AnalysisRequest
from .specialists import ArchitectureDraft, ArchitectureReviewDraft, DiagramCitation, SequenceStep


@dataclass(frozen=True)
class VerifiedFinding:
    """Associate a citation-checked finding with its report ID and contributors."""

    id: str
    finding: Finding
    contributors: tuple[str, ...]


@dataclass(frozen=True)
class SpecialistParticipation:
    """Record one specialist invocation and its citation validation outcome."""

    name: str
    status: str
    verified: int = 0
    excluded: int = 0
    summary: str | None = None
    error: str | None = None
    architecture_coverage: tuple[ArchitectureCoverageResult, ...] = ()
    gaps: tuple[str, ...] = ()


@dataclass(frozen=True)
class VerifiedDiagrams:
    """Carry validated architecture artifacts, source references, and omitted elements."""

    flowchart: Flowchart | None = None
    flowchart_citations: tuple[DiagramCitation, ...] = ()
    sequence: SequenceDiagram | None = None
    sequence_citations: tuple[SequenceStep, ...] = ()
    exclusions: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReportArtifact:
    """Describe a companion file and its availability for this report."""

    label: str
    filename: str
    status: Literal["saved", "unavailable", "failed"]
    reason: str | None = None


@dataclass(frozen=True)
class ReportData:
    """Provide a checkout-independent record for report writers and exporters."""

    name: str
    source: str
    snapshot: str
    branch: str | None
    commit: str | None
    mode: AnalysisMode
    task: str | None
    categories: tuple[AnalysisCategory, ...]
    agent: str | None
    status: str
    reason: str | None
    summary: str | None
    findings: tuple[VerifiedFinding, ...]
    rejected: dict[str, int]
    specialists: tuple[SpecialistParticipation, ...]
    plan: tuple[dict[str, str], ...]
    coverage: dict
    limitations: tuple[str, ...]
    diagrams: VerifiedDiagrams
    provider: str | None = None
    model: str | None = None
    investigation_metrics: PhaseMetrics | None = None
    report_writer_metrics: PhaseMetrics | None = None

    def to_dict(self) -> dict:
        """Serialize the report into JSON-compatible data for a writer or exporter."""
        return TypeAdapter(ReportData).dump_python(self, mode="json")


@dataclass(frozen=True)
class PreparedReport:
    """Keep the report text and validated flowchart available after checkout cleanup."""

    markdown: str
    data: ReportData

    @property
    def diagram(self) -> Flowchart | None:
        """Expose the verified overview to the current CLI exporter."""
        return self.data.diagrams.flowchart

    @property
    def diagram_exclusions(self) -> tuple[str, ...]:
        """Expose diagram exclusions to CLI tracing."""
        return self.data.diagrams.exclusions

    @property
    def sequence(self) -> SequenceDiagram | None:
        """Expose the verified sequence to the current CLI exporter."""
        return self.data.diagrams.sequence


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
            accepted.append(_verified_finding(finding, explorer))
        except ValueError as exc:
            rejected[str(exc)] += 1
    return accepted, rejected


def _verified_finding(finding: Finding, explorer: RepositoryExplorer) -> Finding:
    """Verify the source excerpt and redact model-authored text for downstream use."""
    excerpt = _validate_citation(finding, explorer)
    return finding.model_copy(update={
        "evidence": redact_source(excerpt),
        "title": redact_source(finding.title),
        "description": redact_source(finding.description),
        "impact": redact_source(finding.impact),
        "recommendation": redact_source(finding.recommendation),
    })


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


def _validate_read_range(citation: SourceRange, coverage: dict, explorer: RepositoryExplorer) -> None:
    """Check that a diagram reference names nonempty source exposed by a repository read."""
    source = _read_cited_source(citation, explorer)
    file_coverage = coverage["files"].get(citation.file_path, {})
    read_lines = set(file_coverage.get("lines_by_tool", {}).get("read_file", ()))
    if not source.strip() or not all(
        line in read_lines for line in range(citation.start_line, citation.end_line + 1)
    ):
        raise ValueError("The cited lines need a repository read with source content.")


def _report_diagram(
    delegations: tuple[DelegationResult, ...], coverage: dict, explorer: RepositoryExplorer,
) -> VerifiedDiagrams:
    """Collect validated diagram data and report why unsupported elements were omitted."""
    exclusions = []
    for outcome in sorted(delegations, key=lambda item: bool(item.gaps)):
        if not isinstance(outcome.draft, ArchitectureDraft) or outcome.draft.diagram is None:
            continue
        diagram = outcome.draft.diagram
        try:
            diagram_text = diagram.model_dump_json(exclude={"sequence"})
            if redact_source(diagram_text) != diagram_text:
                raise ValueError("The diagram contains a recognized credential.")
            chart = build_flowchart(diagram)
            elements = chart.elements
            citations: dict[str, list[DiagramCitation]] = {}
            references = [
                *((node.id, node.source_reference) for node in diagram.nodes),
                *((f"{edge.source} --> {edge.target}", edge.source_reference) for edge in diagram.edges),
            ]
            for element, reference in references:
                try:
                    _validate_read_range(reference, coverage, explorer)
                except ValueError as exc:
                    exclusions.append(
                        f"Diagram citation excluded — {element} at {reference.file_path}, "
                        f"lines {reference.start_line}–{reference.end_line} — {exc}"
                    )
                    continue
                citations.setdefault(element, []).append(DiagramCitation(element=element, **reference.model_dump()))
            supported = citations.keys()
            sequence = None
            if diagram.sequence:
                try:
                    for step in diagram.sequence:
                        if redact_source(step.label) != step.label:
                            raise ValueError("A sequence label contains a recognized credential.")
                        _validate_read_range(step, coverage, explorer)
                    sequence = build_sequence(diagram, chart)
                except ValueError as exc:
                    exclusions.append(f"Architecture sequence excluded — {exc}")

            nodes = [node for node in diagram.nodes if node.id in supported]
            edges = [
                edge for edge in diagram.edges
                if {edge.source, edge.target, f"{edge.source} --> {edge.target}"} <= supported
            ]
            if edges:
                connected = {node for edge in edges for node in (edge.source, edge.target)}
                nodes = [node for node in nodes if node.id in connected]
            if not nodes or (not edges and (diagram.edges or len(diagram.nodes) > 1)):
                exclusions.append(
                    "Architecture diagram excluded — no connections had usable source citations "
                    "with both endpoints supported."
                )
                chart = None
            else:
                chart = build_flowchart(diagram.model_copy(update={"nodes": nodes, "edges": edges}))
                omitted = elements - chart.elements
                if omitted:
                    exclusions.append(
                        "Architecture diagram is partial. Omitted elements without usable citation coverage — "
                        + ", ".join(sorted(omitted))
                    )
        except ValueError as exc:
            exclusions.append(f"Architecture diagram excluded — {exc}")
            continue
        return VerifiedDiagrams(
            flowchart=chart,
            flowchart_citations=(
                tuple(cite for element in sorted(chart.elements) for cite in citations[element]) if chart else ()
            ),
            sequence=sequence,
            sequence_citations=tuple(diagram.sequence) if sequence else (),
            exclusions=tuple(redact_source(item) for item in exclusions),
        )
    return VerifiedDiagrams(exclusions=tuple(redact_source(item) for item in exclusions))


_ARCHITECTURE_TOPICS = {
    "entry_points": "Entry points",
    "components": "Main components",
    "execution_path": "Cross-component execution path",
    "boundaries": "Storage and external boundaries",
}


def verify_architecture_coverage(
    draft: ArchitectureReviewDraft, coverage: dict, explorer: RepositoryExplorer,
) -> tuple[tuple[ArchitectureCoverageResult, ...], tuple[str, ...]]:
    """Check architecture topics against inspected lines and the validated diagram path."""
    results = []
    gaps = []
    for topic, label in _ARCHITECTURE_TOPICS.items():
        entry = getattr(draft.coverage, topic)
        reason = redact_source(entry.detail.strip())
        if entry.status != "unresolved":
            if not entry.references or not reason:
                reason = "Provide a clear assessment and at least one source reference."
            else:
                try:
                    for reference in entry.references:
                        _validate_read_range(reference, coverage, explorer)
                except ValueError as exc:
                    reason = redact_source(
                        f"Recheck {reference.file_path}, lines {reference.start_line}–{reference.end_line}. {exc}"
                    )
                else:
                    status = "covered" if entry.status == "observed" else "not_applicable"
                    results.append(ArchitectureCoverageResult(label, status, reason, tuple(entry.references)))
                    continue
        results.append(ArchitectureCoverageResult(label, "missing", reason))
        gaps.append(f"{label} — {reason}")

    if results[2].status == "covered" or (draft.diagram is not None and (draft.diagram.edges or draft.diagram.sequence)):
        diagrams = _report_diagram((DelegationResult("architecture", draft),), coverage, explorer)
        if diagrams.flowchart is None or diagrams.sequence is None:
            gaps.append("Diagrams — provide a connected overview and ordered sequence with cited source for each step.")
            gaps.extend(diagrams.exclusions)
        else:
            links = {(source, target) for source, target, _ in diagrams.flowchart.edges}
            sequence_links = {
                (source, target) for source, target, _, is_return in diagrams.sequence.steps
                if source != target and not is_return
            }
            if not sequence_links:
                gaps.append("Diagrams — show at least one cited call between components in the sequence.")
            for source, target in sorted(sequence_links - links):
                gaps.append(f"Diagrams — cite the overview connection {redact_source(source)} → {redact_source(target)}.")
    if draft.findings:
        accepted, rejected = validate_findings(draft.findings, explorer)
        if not accepted and rejected:
            gaps.append("Findings — re-read the cited lines and return exact source excerpts.")
    return tuple(results), tuple(gaps)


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


def collect_report_data(
    request: AnalysisRequest,
    result: AnalysisResult,
    explorer: RepositoryExplorer,
    *,
    agent_name: str | None = None,
) -> ReportData:
    """Validate findings and diagrams while the checkout is available."""
    repo = explorer.repository
    cache: dict[str, Finding | None] = {}
    rejected: Counter[str] = Counter()
    merged: dict[tuple, tuple[Finding, set[str]]] = {}

    def add_findings(proposals: list[Finding], contributor: str) -> int:
        """Validate unique proposals and merge findings with the same cited claim."""
        verified_count = 0
        accepted = set()
        for proposal in proposals:
            serialized = proposal.model_dump_json()
            if serialized not in cache:
                try:
                    cache[serialized] = _verified_finding(proposal, explorer)
                except ValueError as exc:
                    cache[serialized] = None
                    rejected[str(exc)] += 1
            finding = cache[serialized]
            if finding is None:
                continue
            verified_count += 1
            claim = " ".join((finding.description or finding.title).casefold().split())
            key = (
                finding.category, finding.file_path, finding.start_line, finding.end_line,
                finding.evidence.strip(), claim,
            )
            merged.setdefault(key, (finding, set()))[1].add(contributor)
            accepted.add(serialized)
        return verified_count

    draft = result.draft
    coordinator_verified = 0
    if draft:
        coordinator_verified = add_findings(draft.findings, "coordinator" if agent_name == "multi" else "analyst")

    specialists = []
    limitations = ["Citation checks establish that the excerpt exists in the cited source."]
    if repo.snapshot == "working-tree":
        limitations.append("Files reflect the local working tree, which may include uncommitted edits.")
    if draft:
        limitations.extend(draft.limitations)
    for outcome in result.delegations:
        child = outcome.draft
        if child is None:
            specialists.append(SpecialistParticipation(
                outcome.specialist, "failed", error=redact_source(outcome.error or "No draft returned."),
            ))
            continue
        verified = add_findings(child.findings, outcome.specialist)
        omitted = len(child.findings) - verified
        summary = redact_source(child.summary) if outcome.specialist == "architecture" and verified and not omitted else None
        specialists.append(SpecialistParticipation(
            outcome.specialist, "incomplete" if outcome.gaps else "completed", verified, omitted, summary,
            architecture_coverage=outcome.architecture_coverage, gaps=outcome.gaps,
        ))
        limitations.extend(f"{outcome.specialist} — {item}" for item in child.limitations)

    summary = None
    if draft and draft.summary:
        if coordinator_verified == len(draft.findings):
            summary = redact_source(draft.summary)
        else:
            limitations.append("The draft summary was omitted because some citations failed validation.")

    return ReportData(
        name=redact_source(repo.name),
        source=redact_source(repo.source),
        snapshot=repo.snapshot,
        branch=redact_source(repo.branch) if repo.branch else None,
        commit=repo.commit,
        mode=request.mode,
        task=redact_source(request.task) if request.task else None,
        categories=request.categories,
        agent=agent_name,
        status=result.status,
        reason=redact_source(result.reason) if result.reason else None,
        summary=summary,
        findings=tuple(
            VerifiedFinding(f"F{index:03}", finding, tuple(sorted(contributors)))
            for index, (finding, contributors) in enumerate(merged.values(), start=1)
        ),
        rejected=dict(rejected),
        specialists=tuple(specialists),
        plan=tuple({key: redact_source(value) for key, value in item.items()} for item in result.plan),
        coverage=deepcopy(result.coverage),
        limitations=tuple(redact_source(item) for item in limitations),
        diagrams=_report_diagram(result.delegations, result.coverage, explorer),
        provider=request.model.provider if request.model else None,
        model=redact_source(request.model.name) if request.model else None,
        investigation_metrics=result.investigation_metrics,
    )


def _diagram_blocks(diagrams: VerifiedDiagrams) -> dict[str, list[str]]:
    """Prepare Mermaid blocks with captions and their verified source references."""
    blocks = {}
    if diagrams.flowchart:
        blocks["architecture"] = [
            "### Architecture diagram", "",
            "Components and connections supported by the inspected source.", "",
            "```mermaid", diagrams.flowchart.mermaid.rstrip(), "```", "",
            *(
                f"- {_text(citation.element)} — {_text(citation.file_path)}, lines {citation.start_line}–{citation.end_line}"
                for citation in diagrams.flowchart_citations
            ),
            "",
        ]
    if diagrams.sequence:
        blocks["sequence"] = [
            "### Execution sequence", "",
            "A representative execution path based on the cited source lines.", "",
            "```mermaid", diagrams.sequence.mermaid.rstrip(), "```", "",
            *(
                f"- {_text(step.label)} — {_text(step.file_path)}, lines {step.start_line}–{step.end_line}"
                for step in diagrams.sequence_citations
            ),
            "",
        ]
    return blocks


def render_report_data(
    data: ReportData,
    *,
    narrative: ReportNarrative | None = None,
    artifacts: tuple[ReportArtifact, ...] = (),
) -> str:
    """Render Markdown from validated data without accessing the checkout."""
    lines = [
        f"# Repository analysis — {_text(data.name)}",
        "",
        f"- Source — {_text(data.source)}",
        f"- Snapshot — {data.snapshot}",
        f"- Branch — {_text(data.branch or 'Unavailable')}",
        f"- Commit — {_text(data.commit or 'Unavailable')}",
        f"- Mode — {data.mode}",
        f"- Task — {_text(data.task or 'Default for the selected mode')}",
        f"- Status — {data.status}",
    ]
    if data.agent is not None:
        lines.append(f"- Agent — {_text(data.agent)}")
    if data.model is not None and data.provider is not None:
        lines.append(f"- Model — {_text(data.model)} ({data.provider})")
    if data.reason:
        lines.append(f"- Reason — {_text(data.reason)}")
    diagrams = data.diagrams
    diagram_blocks = _diagram_blocks(diagrams)
    if narrative is not None:
        lines.extend(["", "## Overview", ""])
        for paragraph in narrative.overview:
            lines.extend([_text(paragraph), ""])
        for section in narrative.sections:
            lines.extend([f"## {_text(section.heading)}", ""])
            for paragraph in section.paragraphs:
                lines.extend([_text(paragraph), ""])
            references = [f"[{item}](#finding-{item.lower()})" for item in section.finding_ids]
            if references:
                lines.extend(["See " + ", ".join(references) + ".", ""])
            for diagram_id in section.diagram_ids:
                lines.extend(diagram_blocks.pop(diagram_id, []))
    elif data.summary:
        lines.extend(["", "## Analyst summary", "", _text(data.summary)])

    lines.extend(["", "## Findings", ""])
    lines.append(f"Findings with verified citations: {len(data.findings)}. Excluded: {sum(data.rejected.values())}.")
    lines.extend(f"- {reason} ({count})" for reason, count in sorted(data.rejected.items()))
    lines.append("")
    for verified in data.findings:
        if narrative is not None:
            lines.extend([f'<a id="finding-{verified.id.lower()}"></a>', ""])
        lines.extend(_finding_lines(verified.finding))

    if data.specialists or data.agent == "multi":
        lines.extend(["## Specialist participation", ""])
        for specialist in data.specialists:
            name = _text(specialist.name)
            if specialist.error:
                lines.append(f"- {name} — failed. {_text(specialist.error)}")
                continue
            lines.append(
                f"- {name} — {specialist.status}. Verified citations: {specialist.verified}. Excluded: {specialist.excluded}."
            )
            if specialist.summary:
                lines.extend(["", _text(specialist.summary), ""])
        if not data.specialists:
            lines.append("No specialist completed a call.")
        lines.append("")

    if diagram_blocks:
        lines.extend(["## Diagrams", ""])
        for block in diagram_blocks.values():
            lines.extend(block)

    reviews = [item for item in data.specialists if item.architecture_coverage]
    if reviews:
        review = next((item for item in reversed(reviews) if not item.gaps), reviews[-1])
        lines.extend(["## Architecture coverage", ""])
        for item in review.architecture_coverage:
            lines.append(f"- {_text(item.topic)} ({item.status.replace('_', ' ')}) — {_text(item.detail)}")
            for cite in item.references:
                lines.append(f"  - {_text(cite.file_path)}, lines {cite.start_line}–{cite.end_line}")
        lines.extend(f"- {_text(gap)}" for gap in review.gaps if not any(
            gap.startswith(f"{item.topic} —") for item in review.architecture_coverage
        ))
        lines.append("")

    lines.extend(["## Plan", ""])
    lines.extend(
        [f"- {_text(item['status'])} — {_text(item['content'])}" for item in data.plan]
        or ["No plan was recorded."]
    )
    lines.extend(["", "## Source coverage", "", f"Source returned from {data.coverage['file_count']} files."])
    for path, detail in data.coverage["files"].items():
        counts = ", ".join(f"{tool} ({len(numbers)} lines)" for tool, numbers in detail["lines_by_tool"].items())
        scope = "full read" if detail["full_read"] else "partial read or preview"
        lines.append(f"- {_text(path)} — {scope}. {_text(counts)}.")

    phases = (("Investigation", data.investigation_metrics), ("Report writer", data.report_writer_metrics))
    if any(metrics is not None for _, metrics in phases):
        lines.extend(["", "## Run metrics", ""])
        for label, metrics in phases:
            if metrics is None:
                continue
            lines.append(
                f"- {label} — {metrics.elapsed_seconds:.3f} s, "
                f"{metrics.model_calls} model calls ({metrics.failed_model_calls} failed), "
                f"{metrics.tool_calls} tool calls ({metrics.failed_tool_calls} failed)."
            )
            usage = metrics.token_usage
            if usage is not None:
                lines.append(
                    f"  - Tokens — {usage['input_tokens']:,} in, {usage['output_tokens']:,} out, "
                    f"{usage['total_tokens']:,} total. Usage reported for "
                    f"{metrics.model_calls_with_token_usage} of {metrics.model_calls} model calls."
                )
            elif metrics.model_calls:
                lines.append("  - Token usage unavailable.")

    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {_text(item)}" for item in (*data.limitations, *diagrams.exclusions))
    if artifacts:
        lines.extend(["", "## Report files", ""])
        for artifact in artifacts:
            reason = f" — {_text(artifact.reason)}" if artifact.reason else ""
            filename = _text(artifact.filename)
            if artifact.status == "saved":
                filename = f"[{filename}](./{quote(artifact.filename, safe='')})"
            lines.append(f"- {artifact.label} — {filename} ({artifact.status}){reason}")
    return "\n".join(lines) + "\n"


def prepare_report(
    request: AnalysisRequest,
    result: AnalysisResult,
    explorer: RepositoryExplorer,
    *,
    agent_name: str | None = None,
) -> PreparedReport:
    """Validate once and prepare the Markdown and export data for the CLI."""
    data = collect_report_data(request, result, explorer, agent_name=agent_name)
    return PreparedReport(render_report_data(data), data)
