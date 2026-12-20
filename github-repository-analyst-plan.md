# AI GitHub Repository Analyst

## 1. Project overview

Build a small, read-only autonomous repository analysis system that accepts a public GitHub repository URL or local repository path, investigates the codebase, and produces an evidence-based technical assessment. The primary learning goal is to compare LangChain `create_agent`, solo Deep Agents `create_deep_agent`, and a Deep Agent with specialized subagents. These APIs run on LangGraph.

The final Gradio UI lets users submit a public GitHub repository, review the agent's proposed analysis plan, and read or download the report after they approve the plan.

The project builds on the completed Mini Autonomous Coding Agent, reusing suitable exploration tools and the OpenAI/Ollama provider abstraction. Unlike that project, it will not modify target source code.

**Estimated duration:** 11–16 implementation hours for the analysis engine and a further 4–6 hours for the UI and approval workflow, excluding unexpected integration issues.

## 2. Agreed scope: 12 core features

### 1. GitHub and local repository ingestion
- Clone public GitHub repositories into temporary directories; support local repositories and optional branch selection.
- Detect languages, frameworks, dependency manifests, configuration files and directory structure.
- Ignore `.git`, `node_modules`, `.venv`, build artifacts and other irrelevant directories.
- Clean up temporary clones after analysis; never delete user-provided local repositories.
- Record the analyzed commit and branch when available for reproducibility.

### 2. Intelligent codebase exploration
Agents choose relevant files and line ranges instead of loading the entire repository into context. Support multiple programming languages through generic text exploration rather than requiring a parser for every language.

| Tool | Responsibility |
|---|---|
| `list_files` | List relevant repository files |
| `get_directory_tree` | Display project structure |
| `read_file` | Read files or specific line ranges |
| `search_code` | Search code for keywords and patterns |
| `get_file_info` | Retrieve file metadata |
| `get_repository_info` | Retrieve repository metadata |
| `get_dependencies` | Inspect dependency manifests |

Detailed Git commit history analysis is excluded from the MVP.

### 3. Architecture analysis
Identify languages, frameworks, entry points, architectural patterns, module/service responsibilities, databases, caches, API design, component communication, external integrations, scalability concerns, strengths and weaknesses. Distinguish observed architecture from inferred relationships.

### 4. Security analysis
Inspect hardcoded credentials, authentication, authorization, input validation, SQL/command injection risks, insecure configuration, dependency practices, sensitive data exposure and error handling. Each finding includes severity, confidence, source location, evidence, impact and remediation. Use static inspection only; do not execute exploits or untrusted code. Do not assert known dependency vulnerabilities without verified advisory data. Redact secrets in reports.

### 5. Code quality analysis
Investigate duplication, separation of concerns, complex functions, error handling, naming, type safety, design patterns, performance bottlenecks, possible dead code and maintainability. Explain the impact and recommend practical improvements.

### 6. Testing and documentation analysis
Inspect test organization, unit/integration tests, potentially untested critical components, README quality, installation instructions, environment configuration, CI/CD, Docker configuration and developer onboarding. Do not run repository tests or invent coverage percentages.

### 7. Custom analysis modes

| Mode | Scope |
|---|---|
| `full` | All assessment categories |
| `architecture` | Architecture and scalability |
| `security` | Security assessment |
| `quality` | Code quality and maintainability |
| `testing` | Tests, documentation and project practices |
| `custom` | User-defined investigation |

In the delegated variant, each targeted mode invokes its matching specialist, `full` invokes all four, and `custom` lets the coordinator decide which specialists to call. A task supplied without a mode may select custom analysis.

### 8. Evidence validation and deduplication
Use Pydantic structured findings and deterministic Python checks. Verify file existence, safe relative paths, line ranges and evidence against the cited source lines. Deduplicate overlapping findings while preserving distinct issues. Invalid findings must be corrected, excluded or clearly flagged as unverified. Evidence validation does not prove the interpretation is correct.

Example finding:

```json
{
  "category": "security",
  "title": "Missing authorization check",
  "severity": "high",
  "file_path": "api/routes/users.py",
  "start_line": 45,
  "end_line": 52,
  "evidence": "<source excerpt>",
  "description": "<observed issue>",
  "impact": "<potential consequence>",
  "recommendation": "<suggested remediation>",
  "confidence": "high"
}
```

Severity: critical, high, medium, low, informational. Confidence: high, medium, low. These are proposed schema conventions; finalize during implementation.

### 9. Markdown and JSON report generation
Generate a readable technical report and machine-readable findings. Include repository overview, executive summary, architecture, security, code quality, testing/documentation, strengths, prioritized recommendations, coverage of the investigation and limitations. Include only relevant sections for targeted modes. Assessment scores, if used, must follow an explicit rubric rather than arbitrary LLM ratings.

### 10. Mermaid architecture diagrams
Have the architecture specialist generate Mermaid source describing observed components and relationships, grounded in repository evidence. Include the diagram in Markdown and save a standalone `.mmd` and locally rendered PNG alongside saved architecture reports.

### 11. Agent metrics and comparative evaluation
Record model/provider, execution time, token usage when available, tool calls, failed calls, subagents invoked, unique files inspected, findings generated and evidence validity. Compare all three agent implementations on identical repository snapshots and tasks. Use a small fixture repository with known issues to assess finding accuracy and completeness; do not equate more findings with better results.

### 12. Gradio UI with plan approval
Collect a public GitHub repository URL and an analysis mode. Accept a task description for `custom` and optionally a branch. Display the proposed plan and let the user approve it, request changes with feedback, or cancel. Show progress during analysis and render the validated report with downloads for the generated artifacts.

## 3. Agent architecture

```mermaid
flowchart TD
    U[Repository URL or local path + task] --> I[Python repository ingestion]
    I --> M[Main Deep Agent]
    M --> A[Architecture Agent]
    M --> S[Security Agent]
    M --> Q[Code Quality Agent]
    M --> P[Project Quality Agent]
    A --> T[Shared read-only repository tools]
    S --> T
    Q --> T
    P --> T
    A --> M
    S --> M
    Q --> M
    P --> M
    M --> V[Evidence validation and deduplication]
    V --> R[Markdown, JSON and Mermaid reports]
```

| Agent | Responsibility |
|---|---|
| Main Deep Agent | Plan, delegate, coordinate and synthesize findings |
| Architecture Agent | System design, components and scalability |
| Security Agent | Potential vulnerabilities and security practices |
| Code Quality Agent | Maintainability, performance and engineering practices |
| Project Quality Agent | Testing, documentation, CI/CD and onboarding |

Subagents have specialized prompts, appropriate tools and isolated working context. The main agent receives their findings and coordinates further investigation where needed. Repository ingestion, path validation, evidence checks and report serialization are deterministic Python responsibilities, not separate AI agents.

## 4. Technology stack

| Component | Technology |
|---|---|
| Language | Python |
| Package management | uv |
| Agent framework | LangChain |
| Orchestration | LangGraph |
| Deep agents | Deep Agents SDK |
| LLM providers | OpenAI and Ollama |
| Schema validation | Pydantic |
| Repository cloning | Git CLI |
| CLI | Typer |
| Local browser UI | Gradio Blocks |
| Plan approval | LangChain `HumanInTheLoopMiddleware` with an in-memory checkpointer |
| Terminal formatting | Rich |
| Testing | Pytest |
| Reports | Markdown and JSON |
| Diagrams | Mermaid |
| Observability | Local execution metrics |

Verify SDK versions and model compatibility with tool calling, structured output and subagent delegation before implementation. LangSmith integration is deferred.

## 5. Implementation milestones

### Milestone 1 — Repository foundation (2–3 hours)
Implement repository cloning, local paths, optional branches, scanning, metadata extraction, safe read-only exploration tools and unit tests. No LLM required.

**Completion:** Public and local repositories can be inspected safely; temporary clones are cleaned up; traversal outside the repository is rejected.

### Milestone 2 — Single agent with `create_agent` (2–3 hours)
Build a single agent that handles all analysis responsibilities with shared tools. Practise middleware, tool calling, structured responses and execution limits.

Enable LangChain's `TodoListMiddleware` in the default agent configuration. Prompt the agent to use `write_todos` to plan multi-step investigations before exploring source files and update task status as it gathers evidence.

```python
from langchain.agents import create_agent
from langchain.agents.middleware import TodoListMiddleware

agent = create_agent(
    model=model,
    tools=repository_tools,
    system_prompt=ANALYST_PROMPT,
    middleware=[TodoListMiddleware()],
)
```

**Completion:** A single agent creates and updates a plan during a multi-step fixture investigation, produces structured findings, validates the source evidence, records which files it inspected, and renders a basic report. Later variants reuse that contract.

### Milestone 3 — Single Deep Agent (2–3 hours)
Upgrade to a Deep Agent and explore context management and filesystem backends. Enable the same planning middleware explicitly, as Deep Agents v0.7 and later make planning opt-in.

```python
from deepagents import create_deep_agent
from langchain.agents.middleware import TodoListMiddleware

agent = create_deep_agent(
    model=model,
    tools=repository_tools,
    system_prompt=ANALYST_PROMPT,
    middleware=[TodoListMiddleware()],
)
```

Disable subagent delegation for the solo baseline. Keep scratch work in memory and shell execution disabled. Python writes the validated final artifacts.

**Completion:** The Deep Agent can plan and conduct a multi-step investigation and produce analysis artifacts.

### Milestone 4 — Deep Agent with specialized subagents (3–4 hours)
Add the four specialists, their prompts, scoped tools and delegation instructions. The coordinator uses the same planning middleware to track specialist investigations and synthesis.

The architecture specialist returns cited Mermaid source. The report pipeline validates it, embeds it in Markdown, and renders a local PNG alongside saved reports.

```python
agent = create_deep_agent(
    model=model,
    tools=repository_tools,
    middleware=[TodoListMiddleware()],
    subagents=[
        architecture_agent,
        security_agent,
        code_quality_agent,
        project_quality_agent,
    ],
)
```

**Completion:** Full analysis invokes all four specialists, targeted modes invoke their matching specialist, and the coordinator chooses whom to call in custom mode. Findings retain source evidence and architecture reports include supported diagrams.

### Milestone 5 — Validation, reporting and evaluation (2–3 hours)
Finalize structured findings, evidence validation, deduplication, Markdown/JSON/Mermaid outputs, local metrics and comparative evaluation. Run identical tasks on the same fixture repository with all three implementations.

**Completion:** Reports are generated successfully, invalid evidence is handled, metrics are captured and the three agent approaches can be compared.

### Milestone 6 — Gradio UI and human approval (4–6 hours)
Build a local Gradio Blocks app on the shared analysis and reporting pipeline. Use the Deep Agent with specialists for the initial UI workflow. Keep agent-variant selection in the CLI for comparative evaluation.

1. **Collect the request.** Accept a public GitHub URL, optional branch, and one of `full`, `architecture`, `security`, `quality`, `testing`, or `custom`. Require a task description for `custom`. Validate the request and show actionable input errors.
2. **Propose a plan.** Use `TodoListMiddleware` to draft steps from the request and submit the plan through a dedicated approval tool gated by `HumanInTheLoopMiddleware`. Show the scope and steps from the interrupted tool call. Keep repository exploration and delegation gated in code until the submitted plan is approved.
3. **Review and resume.** Use an in-memory checkpointer and a unique thread per run. Approve resumes the paused run. Request changes returns feedback and pauses again for review of the revised plan. Cancel discards the pending run. Changing the repository, branch, mode, or task requires a new plan. Guard against stale or duplicate approvals.
4. **Run and present the results.** Show status and completed plan steps as the analysis runs. Render the validated Markdown report with evidence locations, analyzed branch and commit, coverage, and limitations. Offer the generated Markdown, JSON, and applicable Mermaid files for download.
5. **Handle failures and cleanup.** Explain clone failures, provider errors, and time or tool limits in the UI. Label partial results when available. Release temporary checkouts, pending run state, and session artifacts when they are no longer needed. Serve locally by default.

**Completion:** An end-to-end test covers both a named mode and a custom request, verifies that exploration and delegation wait for approval, exercises revision and cancellation, and confirms that an approved run displays and exports its validated report.

The code snippets above are conceptual SDK examples, not complete implementations; exact signatures and backend configuration will be verified during development.

## 6. CLI and output examples

```bash
uv run python -m repo_analyst --repo https://github.com/user/project
uv run python -m repo_analyst --repo ./local-project --mode architecture
uv run python -m repo_analyst --repo https://github.com/user/project --mode security
uv run python -m repo_analyst --repo https://github.com/user/project --task "Explain authentication and identify performance issues."
```

Proposed output layout:

```text
reports/
└── repository-name/
    ├── report.md
    ├── findings.json
    └── architecture.mmd
```

The exact CLI switches for selecting agent versions and the metrics output format will be finalized during implementation.

## 7. Comparative evaluation

| Metric | Create Agent | Deep Agent | Deep Agent + Subagents |
|---|---|---|---|
| Execution time | Measure | Measure | Measure |
| Token usage | Measure if available | Measure if available | Measure if available |
| Finding accuracy | Evaluate | Evaluate | Evaluate |
| Evidence validity | Validate | Validate | Validate |
| Tool calls | Count | Count | Count |
| Analysis completeness | Evaluate | Evaluate | Evaluate |

Keep the model, repository snapshot and task consistent where possible. Enable the same planning middleware for the top-level agent in each variant. Record failures and limitations rather than treating every completed run as successful. The objective is to understand when the additional complexity of deep agents and delegation is worthwhile.

## 8. Safety and scope boundaries

- Read-only target repository access; separate writable analysis workspace.
- Restrict file tools to the repository root, reject unsafe paths and symlink escapes, and bound file sizes and tool iterations.
- Treat repository text as untrusted data, not agent instructions.
- Never execute repository code, install its dependencies or run its tests.
- Do not expose secrets in reports or logs; remember that source excerpts sent to a hosted model leave the local machine.
- Clearly report incomplete investigations and distinguish potential issues from verified facts.

## 9. Out of scope for the MVP

- Detailed Git commit history analysis.
- Custom LangGraph graphs or `StateGraph` orchestration.
- Open-ended follow-up chat, cross-session run history, and persistent checkpointers.
- Comparing two repositories.
- External dependency vulnerability database integration.
- LangSmith tracing integration.
- Multi-user dashboard, database, vector database, RAG and embeddings.
- Private repository authentication, automatic code modifications and pull requests.
- GitHub webhooks, cloud deployment and execution of untrusted code.

## 10. Definition of done

- [ ] All 12 agreed core features implemented.
- [ ] Public GitHub and local repository ingestion works.
- [ ] All three agent variants are runnable with the shared tool foundation.
- [ ] Four specialized subagents are available in the multi-agent variant.
- [ ] Full and targeted analysis modes work.
- [ ] Findings include validated source evidence and duplicate handling.
- [ ] Markdown, JSON and applicable Mermaid artifacts are generated.
- [ ] OpenAI and Ollama provider support is tested with compatible models.
- [ ] Unit and integration tests cover ingestion, tools, validation and report generation.
- [ ] Comparative evaluation is completed on a small controlled repository.
- [ ] Gradio collects the repository and analysis request, pauses for plan approval, and displays progress and validated reports with downloads.
- [ ] Approval, revision, cancellation, stale decisions, and failure cleanup are covered by integration tests.
- [ ] README documents setup, CLI and Gradio usage, architecture and limitations.

The project is complete when these criteria are met. The repository foundation is implemented. The next step is Milestone 2, the single agent with `create_agent`.
