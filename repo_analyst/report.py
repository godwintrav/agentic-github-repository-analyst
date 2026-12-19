"""Validate source citations and render the baseline Markdown report."""

from collections import Counter
import json
import re

from .analyst import AnalysisResult
from .exploration import ExplorationError, RepositoryExplorer
from .findings import Finding
from .redaction import redact_source
from .request import AnalysisRequest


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
        if finding.start_line < 1 or finding.end_line < finding.start_line:
            rejected["Invalid line range"] += 1
            continue
        try:
            citation = explorer.read_file(finding.file_path, finding.start_line, finding.end_line)
        except ExplorationError:
            rejected["File or line range unavailable through the source explorer"] += 1
            continue
        source = "\n".join(line["text"] for line in citation["lines"])
        excerpt = _matching_excerpt(finding.evidence, source)
        if excerpt is None:
            rejected["Excerpt did not match the cited source"] += 1
            continue
        accepted.append(finding.model_copy(update={"evidence": excerpt}))
    return accepted, rejected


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
    repo = explorer.repository
    draft = result.draft
    findings, rejected = validate_findings(draft.findings if draft else [], explorer)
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
    return "\n".join(lines) + "\n"
