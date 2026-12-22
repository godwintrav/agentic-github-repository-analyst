# Repository analysis — agentic-github-repository-analyst

- Source — https://github.com/godwintrav/agentic-github-repository-analyst.git
- Snapshot — checkout
- Branch — main
- Commit — 9ca77bcda4cb6c2f310107d578cf9d41aa2cc732
- Mode — architecture
- Task — Explain how this repo analyst is built, for a Python developer learning LangChain. Identify the CLI and Gradio entry points, the planning and approval boundary, the repository checkout and read-only tools, the multi-agent coordinator and architecture specialist, and citation validation through the Markdown report writer. Cover external GitHub and OpenAI calls and temporary storage where the source shows them. Focus on repo\_analyst/\_\_main\_\_.py, ui.py, planning.py, approval.py, pipeline.py, repository.py, repository\_tools.py, analyst.py, deep\_analyst.py, multi\_analyst.py, report.py, and report\_writer.py. Give concrete, cited findings that explain the roles and handoffs. Choose concise verbatim excerpts from line-numbered tool results. Draw a connected component overview and an ordered sequence for the approved Gradio investigation. Tie each interaction to an actual call in the source.
- Status — completed
- Agent — multi
- Model — gpt-6-luna (openai)

## Overview

This repository analyzes local directories or public GitHub repositories and produces source-cited reports. I inspected the CLI and Gradio entry points, planning and approval flow, repository checkout and read tools, analysis pipeline and agents, and report validation and writing.

The main takeaway is that Gradio requires an approved plan before analysis, while the CLI calls the pipeline directly. Both feed a pipeline that runs agents against allowlisted repository inspection tools, verifies citations while the checkout is available, and then renders a report. The architecture investigation completed without recorded gaps, but several underlying implementations and deployment details were outside its scope.

## Entry points: direct CLI and review-first Gradio

The Typer command in repo\_analyst/\_\_main\_\_.py accepts a local directory or public HTTPS GitHub URL, along with provider, model, branch, mode, task, output, and agent-variant options. It calls generate\_report directly; the CLI is therefore not gated on plan approval. \[F009\]

The Gradio callbacks in repo\_analyst/ui.py take a different route: propose builds a request and calls the plan workflow, then presents a review state. Approval passes the review identifiers to AnalysisApproval, which checks the pending revision before starting analysis. \[F010\]\[F001\]

See [F009](#finding-f009), [F010](#finding-f010), [F001](#finding-f001).

## Main components: plan, repository access, agents, and reports

The architecture diagram connects the entry points to the planning and approval workflow, analysis pipeline, repository tools, coordinator and specialists, and report validation and writing. It also shows the Git and model-provider boundaries. \[F001\]\[F003\]\[F004\]\[F005\]\[F007\]

Planning is a separate model workflow in repo\_analyst/planning.py. It creates an agent with a plan-submission tool and an in-memory checkpoint saver; approval resumes the pending plan and passes its confirmed steps to generate\_report. The CLI bypasses this Gradio review workflow. \[F001\]\[F009\]\[F012\]

repo\_analyst/repository.py opens a repository run. Remote repositories use HTTPS Git cloning into a temporary directory; a local directory without a selected branch may be analyzed in place, while branch-selected inputs use a separate checkout. repo\_analyst/repository\_tools.py exposes read-oriented operations such as listing, reading, searching, and metadata lookup, rather than a general shell interface. The wrappers track source-reading coverage, but the underlying explorer implementation was not inspected. \[F002\]\[F003\]

See [F001](#finding-f001), [F002](#finding-f002), [F003](#finding-f003), [F009](#finding-f009), [F012](#finding-f012).

### Architecture diagram

Components and connections supported by the inspected source.

```mermaid
---
config:
  htmlLabels: false
---
flowchart LR
    node_1["CLI and Gradio entrypoints"]
    node_2["Plan and approval workflow"]
    node_3["Analysis pipeline"]
    node_4["Repository checkout and read tools"]
    node_5["Coordinator and specialists"]
    node_6["Citation validation and Markdown writer"]
    node_7["Git and model providers"]
    node_1 -->|"CLI direct invocation"| node_3
    node_1 -->|"Gradio propose/approve"| node_2
    node_2 -->|"Approved steps start report"| node_3
    node_3 -->|"Open repository run"| node_4
    node_3 -->|"Dispatch multi-agent analysis"| node_5
    node_5 -->|"Specialists inspect source via tools"| node_4
    node_5 -->|"Coordinator/provider model use"| node_7
    node_3 -->|"Collect and verify report data"| node_6
    node_6 -->|"Narrative model call"| node_7
    classDef entry fill:#1e1b4b,stroke:#6366f1,color:#fff,stroke-width:2px
    classDef component fill:#2e1065,stroke:#8b5cf6,color:#fff,stroke-width:2px
    classDef endpoint fill:#0f172a,stroke:#3b82f6,color:#fff,stroke-width:2px
    class node_1 entry
    class node_2 component
    class node_3 component
    class node_4 endpoint
    class node_5 component
    class node_6 component
    class node_7 endpoint
```

- agents — repo\_analyst/multi\_analyst.py, lines 201–233
- agents --\> repo — repo\_analyst/specialists.py, lines 136–147
- agents --\> services — repo\_analyst/analyst.py, lines 233–238
- approval — repo\_analyst/approval.py, lines 55–70
- approval --\> pipe — repo\_analyst/approval.py, lines 62–70
- pipe — repo\_analyst/pipeline.py, lines 77–103
- pipe --\> agents — repo\_analyst/pipeline.py, lines 81–88
- pipe --\> repo — repo\_analyst/pipeline.py, lines 77–80
- pipe --\> reports — repo\_analyst/pipeline.py, lines 89–105
- repo — repo\_analyst/repository\_tools.py, lines 133–138
- reports — repo\_analyst/report.py, lines 375–399
- reports --\> services — repo\_analyst/report\_writer.py, lines 103–114
- services — repo\_analyst/models.py, lines 64–77
- ui — repo\_analyst/\_\_main\_\_.py, lines 25–36
- ui --\> approval — repo\_analyst/ui.py, lines 205–219
- ui --\> pipe — repo\_analyst/\_\_main\_\_.py, lines 30–36

## Multi-agent analysis and the architecture specialist

repo\_analyst/pipeline.py selects the multi-agent path by default when approval calls generate\_report. The coordinator in repo\_analyst/multi\_analyst.py uses the Deep Agents harness, chooses specialists according to analysis mode, and is instructed to delegate scoped questions and synthesize their evidence. \[F001\]\[F004\]\[F017\]

In architecture mode, the coordinator uses an architecture-review output schema and routes work to the architecture specialist defined in repo\_analyst/specialists.py. The specialist receives repository tools for inspection; thus the handoff is from coordinator, to specialist, to read-oriented repository operations, and back with evidence for synthesis. The Deep Agents dependency’s internal execution details were not inspected. \[F015\]

repo\_analyst/analyst.py and repo\_analyst/deep\_analyst.py represent single-agent alternatives. The CLI can select an agent variant; the reviewed Gradio approval path supplies approved steps and relies on the pipeline’s default multi-agent variant. \[F009\]\[F011\]\[F017\]

See [F001](#finding-f001), [F004](#finding-f004), [F009](#finding-f009), [F011](#finding-f011), [F015](#finding-f015), [F017](#finding-f017).

## Approved Gradio investigation: ordered execution

The sequence diagram follows one supported path: Gradio proposes a plan; approval confirms the pending revision; the pipeline opens the repository and runs the coordinator; specialists inspect source through repository tools; report collection validates citations; and narrative generation follows. \[F010\]\[F001\]\[F017\]\[F014\]\[F016\]\[F018\]

In repo\_analyst/ui.py, the propose callback calls the planning workflow and returns a review state. On approval, repo\_analyst/approval.py claims the matching pending operation, resumes the planner to confirm the submitted steps, clears the operation, and calls generate\_report with those steps. A stale revision is rejected rather than launched. \[F010\]\[F001\]

repo\_analyst/pipeline.py opens the repository run before dispatching analysis. In the approved Gradio path it runs the multi-agent coordinator, then collects report data before the repository context closes. The cited path establishes this ordering; it does not establish every internal tool invocation made by the agents. \[F017\]\[F004\]

See [F001](#finding-f001), [F004](#finding-f004), [F010](#finding-f010), [F017](#finding-f017).

### Execution sequence

A representative execution path based on the cited source lines.

```mermaid
sequenceDiagram
    participant participant_1 as CLI and Gradio entrypoints
    participant participant_2 as Plan and approval workflow
    participant participant_3 as Analysis pipeline
    participant participant_4 as Coordinator and specialists
    participant participant_5 as Repository checkout and read tools
    participant participant_6 as Citation validation and Markdown writer
    participant_1->>participant_2: Propose a plan and return review
    participant_2->>participant_3: Approve and generate report
    participant_3->>participant_4: Run coordinator
    participant_4->>participant_5: Read repository source
    participant_3->>participant_6: Validate evidence and write narrative
```

- Propose a plan and return review — repo\_analyst/ui.py, lines 213–219
- Approve and generate report — repo\_analyst/approval.py, lines 62–70
- Run coordinator — repo\_analyst/pipeline.py, lines 81–88
- Read repository source — repo\_analyst/specialists.py, lines 140–147
- Validate evidence and write narrative — repo\_analyst/pipeline.py, lines 89–105

## Citation validation and Markdown report writing

repo\_analyst/report.py validates proposed findings against repository citations while the explorer is available, and carries validated findings, delegation outcomes, plan, coverage, limitations, and diagrams into ReportData. Invalid or unsupported citations are filtered before rendering. \[F005\]

For non-baseline variants, the pipeline passes collected report data to repo\_analyst/report\_writer.py. That module may ask a configured model for a structured narrative, then checks that references point to known finding and diagram IDs. The application-controlled renderer—not the model narrative—renders Markdown and source citations, with a fallback if the model call or validation fails. \[F006\]\[F017\]

See [F005](#finding-f005), [F006](#finding-f006), [F017](#finding-f017), [F018](#finding-f018).

## External services and temporary storage

Remote Git access crosses a network boundary: remote checkouts use HTTPS and are scoped to a temporary directory. In-place local analysis may observe the user’s working tree; the review did not independently inspect the repository explorer’s filtering or symlink behavior. \[F002\]\[F013\]

repo\_analyst/models.py provides the model boundary for OpenAI and Ollama. Planning, analysis, and narrative writing can make provider calls. The source configures OpenAI options including store=False for its default model, but provider endpoint behavior, credential provisioning, and provider-side retention are not established by this review. \[F007\]\[F020\]

Plan checkpoints are held in process memory. Gradio writes downloadable report artifacts into per-run temporary directories beneath its download cache and has cleanup paths for replaced or released state. The CLI instead writes exports to the requested filesystem path. These are distinct lifetimes from the repository checkout. \[F012\]\[F008\]\[F019\]

See [F002](#finding-f002), [F007](#finding-f007), [F008](#finding-f008), [F012](#finding-f012), [F013](#finding-f013), [F019](#finding-f019), [F020](#finding-f020).


## Findings

Findings with verified citations: 21. Excluded: 5.
- Excerpt did not match the cited source (5)

<a id="finding-f001"></a>

### Approval is revision-bound and hands approved steps to analysis

- architecture · informational severity · high confidence
- repo\_analyst/approval.py, lines 55–70

AnalysisApproval claims the pending plan operation, resumes the planner to confirm the submitted steps, clears the operation, and rejects a stale revision. It then calls generate\_report with the approved steps. The downstream pipeline defaults to the multi-agent variant.

**Impact** — The approved steps are the handoff between the human-reviewed plan and the investigation pipeline.

**Recommendation** — Retain exact-revision checks and planner confirmation so a stale or replaced plan cannot launch analysis.

```
pending.approve()
        finally:
            current = self._clear_operation(session_id, operation)
            pending.discard()
        if not current:
            raise StalePlanError("This plan revision is no longer awaiting review.")
        return generate_report(pending.request, approved_steps=pending.steps, on_progress=on_progress)
```

<a id="finding-f002"></a>

### Repository runs use local trees or temporary Git checkouts

- architecture · informational severity · high confidence
- repo\_analyst/repository.py, lines 122–144

Remote repositories are cloned into a TemporaryDirectory; the code restricts remote Git transport to HTTPS and disables redirects. Local directories without a selected branch can be analyzed in place, while branch-selected inputs use a separate checkout. The temporary checkout is scoped to the repository-run context.

**Impact** — GitHub analysis crosses a network boundary, while checkout files are temporary. In-place local analysis can observe the user's existing working tree.

**Recommendation** — Keep temporary checkout cleanup scoped to the context manager and communicate whether a run analyzes a working tree or a branch checkout.

```
with TemporaryDirectory(prefix="repo-analyst-") as temp_dir:
        parent = Path(temp_dir)
        root = parent / "checkout"
```

<a id="finding-f003"></a>

### Repository access is exposed through read-oriented agent tools

- architecture · informational severity · high confidence
- repo\_analyst/repository\_tools.py, lines 58–82

RepositoryRun wraps explorer operations for listing files, tree views, reading source, literal search, file/repository metadata, and dependency previews. Read and search operations contribute line-level coverage. A separate deep\_repository\_tools adapter renames the source-reading operation for specialist contexts.

**Impact** — The agent-facing repository interface is an allowlist of inspection operations rather than a shell or general write interface.

**Recommendation** — Keep new repository tools narrowly scoped and ensure source-returning operations continue to update coverage.

```
def _build_tools(self) -> list[BaseTool]:
        """Expose typed wrappers around the seven read-only explorer operations."""
```

<a id="finding-f004"></a>

### The multi-agent analyzer coordinates scoped specialist work

- architecture · informational severity · high confidence
- repo\_analyst/multi\_analyst.py, lines 201–233

The multi-agent path builds a coordinator on the deep-agent harness, selects required subagents according to analysis mode, and adds delegation tracking. The coordinator is prompted to delegate scoped questions and synthesize returned evidence. Architecture mode uses the architecture-review output schema.

**Impact** — The coordinator separates task routing and synthesis from specialist repository inspection; a missing specialist result can leave category coverage incomplete.

**Recommendation** — Keep mode-to-specialist routing explicit and surface specialist outcomes and gaps in the final report.

```
return _build_deep_agent(
            run, model,
            middleware=[
```

<a id="finding-f005"></a>

### Report collection verifies findings against repository citations

- architecture · informational severity · high confidence
- repo\_analyst/report.py, lines 375–399

collect\_report\_data processes proposed findings through citation verification, filters unsupported or invalid citations, and carries validated findings, delegation outcomes, plan, coverage, limitations, and diagrams into ReportData. It runs while the explorer is still available.

**Impact** — The report layer, rather than the model response alone, decides which source-backed findings proceed to rendering.

**Recommendation** — Preserve the evidence-verification step before rendering and retain clear reporting for rejected or incomplete claims.

```
def collect_report_data(
    request: AnalysisRequest,
    result: AnalysisResult,
    explorer: RepositoryExplorer,
```

<a id="finding-f006"></a>

### Narrative generation is model-assisted, while Markdown rendering remains application-controlled

- architecture · informational severity · high confidence
- repo\_analyst/report\_writer.py, lines 103–119

The writer sends report data to a configured model with a structured narrative schema. It validates references to known finding and diagram identifiers and falls back when the model call or schema validation fails. Markdown construction and citation rendering are handled by the application report renderer.

**Impact** — The model can provide narrative framing but does not directly author arbitrary Markdown or source citations.

**Recommendation** — Keep structured-output validation and the non-model rendering fallback.

```
writer = create_chat_model(config, model=model, max_output_tokens=3000)
        structured = writer.with_structured_output(ReportNarrative, method="json_schema")
```

<a id="finding-f007"></a>

### Model calls can be routed to OpenAI or Ollama

- architecture · informational severity · high confidence
- repo\_analyst/models.py, lines 53–77

The model factory returns an injected model or constructs ChatOpenAI or ChatOllama from configuration. Planning, analysis, and narrative generation therefore may make outbound provider calls. The default OpenAI configuration uses an API key obtained from settings and, for the default model, configures Responses API behavior and store=False.

**Impact** — Provider calls are external to the repository checkout; actual provider retention and endpoint behavior are not established by these source files.

**Recommendation** — Keep credentials in settings/environment and review provider data-handling settings independently.

```
def create_chat_model(
    config: ModelConfig | None = None,
    *,
```

<a id="finding-f008"></a>

### Gradio report downloads use per-run temporary directories

- architecture · informational severity · high confidence
- repo\_analyst/ui.py, lines 298–315

After analysis, the UI creates a temporary directory beneath Gradio's download cache, saves the Markdown and companion artifacts there, and stores the directory in report state. The UI cleanup path removes prior report directories when runs are superseded or their state is released.

**Impact** — Download artifacts have a separate temporary lifecycle from both the planner's in-memory checkpoints and the repository checkout.

**Recommendation** — Maintain cleanup for replaced report state and document the temporary download lifetime.

```
directory = TemporaryDirectory(dir=download_cache, prefix="repo-analyst-report-")
                    output = Path(directory.name) / "report.md"
```

<a id="finding-f009"></a>

### CLI accepts either a local repository or public GitHub URL

- architecture · informational severity · high confidence
- repo\_analyst/\_\_main\_\_.py, lines 14–22

Observed: the Typer command takes a repository, provider, optional model/branch/mode/task/output, and an agent variant. It invokes generate\_report and either prints Markdown or saves report artifacts.

**Impact** — The command-line entry point is a direct, non-approval route into analysis; choosing an agent variant is separate from choosing the analysis mode.

**Recommendation** — Document the CLI as the direct-run interface and clarify that human plan approval is specific to the Gradio workflow.

```
def analyze(
    repo: Annotated[str, typer.Option(help="Local directory or public HTTPS GitHub URL.")],
    provider: Annotated[str, typer.Option(help="Model provider, openai or ollama.")],
```

<a id="finding-f010"></a>

### Gradio begins with plan proposal rather than immediate investigation

- architecture · informational severity · high confidence
- repo\_analyst/ui.py, lines 190–219

Observed: the UI builds a GitHub request, charges the planning quota when configured, clears prior run state, calls workflow.propose, then displays an awaiting-approval review state. The approval callback passes the review's thread and revision identifiers to AnalysisApproval.

**Impact** — The public-facing UI has an explicit approval gate before the report-generating pipeline starts.

**Recommendation** — Keep request validation and review-state checks ahead of every approve or revise action.

```
def propose(
            repository_url: str, branch_name: str, analysis_mode: AnalysisMode, focus: str,
            previous_report: TemporaryDirectory | None, request: gr.Request,
        ):
            """Validate the submitted form, then show the resulting plan at its approval pause."""
```

<a id="finding-f011"></a>

### Approval confirms the pending revision before multi-agent execution

- architecture · informational severity · high confidence
- repo\_analyst/approval.py, lines 55–70

Observed: approval claims a matching session/thread/interrupt, resumes the planning agent to confirm its submitted steps, discards its checkpoint, and invokes generate\_report with approved\_steps. The later pipeline call uses the default MULTI variant.

**Impact** — The approval decision is bound to the exact plan revision and provides approved steps to the downstream coordinator.

**Recommendation** — Preserve the exact-revision claim and planner confirmation when evolving approval behavior.

```
pending.approve()
        finally:
            current = self._clear_operation(session_id, operation)
            pending.discard()
        if not current:
            raise StalePlanError("This plan revision is no longer awaiting review.")
        return generate_report(pending.request, approved_steps=pending.steps, on_progress=on_progress)
```

<a id="finding-f012"></a>

### Planner is a separate, checkpointed model workflow

- architecture · informational severity · high confidence
- repo\_analyst/planning.py, lines 124–149

Observed: propose\_analysis\_plan creates a planning-only agent with a plan submission tool, todo middleware, a model-call limit, human-in-the-loop approve/reject decisions, and an InMemorySaver. It invokes the planner with a generated thread ID and extracts a validated pending plan. Revision resumes the interrupt with redacted feedback; discard deletes the in-memory checkpoint thread.

**Impact** — The plan checkpoint is process-memory state rather than durable external storage, and plan creation/revision is a distinct model interaction from analysis.

**Recommendation** — If review state must survive process restarts or multiple workers, explicitly introduce a shared durable checkpoint store and lifecycle policy.

```
agent = create_agent(
        model=create_chat_model(request.model, model=model),
        tools=[submit_analysis_plan],
```

<a id="finding-f013"></a>

### Remote and branch-selected inputs use disposable Git checkouts

- architecture · informational severity · high confidence
- repo\_analyst/repository.py, lines 122–144

Observed: the repository context manager clones into a TemporaryDirectory, disallows Git protocols except HTTPS for remotes or file for local copies, disables redirects, and yields checkout metadata. Without a branch, a local directory is analyzed in place; a selected local branch also uses a separate checkout.

**Impact** — The checkout is temporary for cloned paths, while local working-tree mode may include edits. GitHub cloning is an external network boundary.

**Recommendation** — Retain cleanup via context management and make snapshot provenance visible in report output.

```
with TemporaryDirectory(prefix="repo-analyst-") as temp_dir:
        parent = Path(temp_dir)
        root = parent / "checkout"
```

<a id="finding-f014"></a>

### Agent repository access is through allowlisted explorer tools

- architecture · informational severity · high confidence
- repo\_analyst/repository\_tools.py, lines 58–82

Observed: RepositoryRun builds wrappers for file listing/tree, source reads, literal search, file/repository info, and dependency previews. Read and search operations record line-level coverage; expected exploration errors are returned after source redaction. deep\_repository\_tools renames read\_file to read\_repository\_file for specialist/tool contexts.

**Impact** — Agents are given structured read-only repository operations rather than arbitrary filesystem or shell access through this tool layer.

**Recommendation** — Keep tool wrappers allowlisted and ensure all new source-returning tools contribute to coverage accounting.

```
def _build_tools(self) -> list[BaseTool]:
        """Expose typed wrappers around the seven read-only explorer operations."""
```

<a id="finding-f015"></a>

### Multi-agent coordinator dispatches isolated specialists

- architecture · informational severity · high confidence
- repo\_analyst/multi\_analyst.py, lines 201–233

Observed: the coordinator is built on the deep-agent harness, receives selected subagents and a delegation-tracking middleware, and is instructed to call task with scoped questions and synthesize returned evidence. Mode determines required specialist names; architecture mode selects the architecture-review schema. Specialist calls have independent model/tool limits and attempt limits. The architecture specialist implementation and schemas are in specialists.py.

**Impact** — The multi-agent path separates orchestration from category-specific repository inspection; specialist failures or architecture coverage gaps can make the overall result incomplete.

**Recommendation** — Keep routing requirements and per-specialist outcome/gap accounting aligned with each analysis mode.

```
return _build_deep_agent(
            run, model,
            middleware=[
```

<a id="finding-f016"></a>

### Report collection validates citations while the checkout remains open

- architecture · informational severity · high confidence
- repo\_analyst/report.py, lines 375–399

Observed: collect\_report\_data calls \_verified\_finding for proposed findings, rejects invalid citations, merges validated claims, and carries delegation outcomes, plan, coverage, limitations, and diagrams into ReportData. The validation occurs before the repository run context closes.

**Impact** — The writer and renderer receive a checkout-independent verified data record instead of relying on repository files later.

**Recommendation** — Maintain the ordering that validates evidence while explorer access is available and renders only from collected data.

```
def collect_report_data(
    request: AnalysisRequest,
    result: AnalysisResult,
    explorer: RepositoryExplorer,
```

<a id="finding-f017"></a>

### Pipeline orders checkout, analysis, validation, narrative, then cleanup

- architecture · informational severity · high confidence
- repo\_analyst/pipeline.py, lines 77–107

Observed: generate\_report opens a repository run, dispatches to run\_multi\_analysis or run\_analysis, collects validated ReportData, then for non-baseline variants calls write\_report. It returns data and narrative after leaving the checkout context. The baseline and deep variants use the shared single-agent runner; the multi variant uses the coordinator.

**Impact** — Citation verification precedes narrative generation, and the narrative writer operates on verified report data rather than live repository access.

**Recommendation** — Keep report writing downstream of evidence validation and preserve the returned data as independent of checkout cleanup.

```
with open_repository_run(request) as run:
        if output is not None:
            _validate_output(output, run.explorer.repository)
```

<a id="finding-f018"></a>

### Narrative writer is bounded and falls back to verified report rendering

- architecture · informational severity · high confidence
- repo\_analyst/report\_writer.py, lines 103–119

Observed: the writer sends a reduced ReportData payload to a configured model using a structured narrative schema, then rejects references to unknown finding or diagram IDs. Provider/schema failures return None. The application renderer remains responsible for embedding diagrams and rendering source citations.

**Impact** — Narrative generation is an external model call, but it does not author raw Markdown or source citations; the renderer controls those.

**Recommendation** — Retain ID validation and a usable non-narrative rendering path when writer calls fail.

```
writer = create_chat_model(config, model=model, max_output_tokens=3000)
        structured = writer.with_structured_output(ReportNarrative, method="json_schema")
```

<a id="finding-f019"></a>

### Report exports are written to new files with companion artifacts

- architecture · informational severity · high confidence
- repo\_analyst/pipeline.py, lines 145–172

Observed: save\_report creates a new Markdown file, writes JSON data, and for multi-agent architecture reports attempts Mermaid flowchart and sequence artifacts; PNG rendering is optional. The Gradio caller uses a TemporaryDirectory within Gradio's cache for downloads and cleans it when runs are superseded or session state is released.

**Impact** — Output storage is filesystem-backed: user-selected CLI paths or temporary per-report Gradio download directories.

**Recommendation** — Preserve exclusive file creation and per-session temporary-directory cleanup.

```
with output.open("x", encoding="utf-8") as markdown:
```

<a id="finding-f020"></a>

### Model boundary supports OpenAI and Ollama

- architecture · informational severity · high confidence
- repo\_analyst/models.py, lines 53–77

Observed: create\_chat\_model returns an injected model or constructs ChatOpenAI/ChatOllama from configuration. OpenAI uses the configured API key and a configured timeout; Ollama uses its client timeout. With the default OpenAI model, options include the Responses API and store=False. The key is sourced through Settings; its value is not included here.

**Impact** — Planning, investigation, and narrative generation can make outbound model-provider calls; local Ollama is an alternate provider path.

**Recommendation** — Keep credentials in settings/environment and avoid logging provider payloads or secrets.

```
def create_chat_model(
    config: ModelConfig | None = None,
    *,
```

<a id="finding-f021"></a>

### Gradio stores downloadable exports in per-run temporary directories

- architecture · informational severity · high confidence
- repo\_analyst/ui.py, lines 298–315

Observed: after analysis, Gradio saves artifacts in a TemporaryDirectory beneath its download cache and stores that directory in report state. Cleanup helpers remove prior/superseded report directories. Separately, settings and model construction support optional LangSmith tracing, although trace export behavior is configured outside the inspected execution path.

**Impact** — Reports are temporarily persisted for download; plan state is process-local and checkout data has a separate temporary lifecycle.

**Recommendation** — Document these distinct storage lifetimes and configure LangSmith deliberately if tracing is enabled.

```
directory = TemporaryDirectory(dir=download_cache, prefix="repo-analyst-report-")
                    output = Path(directory.name) / "report.md"
```

## Specialist participation

- architecture — completed. Verified citations: 13. Excluded: 0.

The repository exposes a Typer CLI and a Gradio approval workflow. The CLI can run the baseline, deep, or multi-agent pipeline directly; Gradio proposes a plan, pauses for session-scoped human approval, and then runs the shared multi-agent pipeline. Analysis operates on a local working tree or temporary Git checkout through explorer-backed read-only tools. Findings, architecture coverage, and diagrams are checked against inspected source before Markdown/JSON and optional diagram artifacts are produced. External boundaries include GitHub/Git, OpenAI or Ollama, optional LangSmith tracing, process-local in-memory plan checkpoints, and temporary checkout/download directories.


## Architecture coverage

- Entry points (covered) — CLI uses Typer to construct an AnalysisRequest and call generate\_report, printing Markdown or saving artifacts. Gradio exposes form submission, approval, revision, cancellation, and launches on loopback. The UI's propose callback calls the plan workflow; approval starts the analysis pipeline.
  - repo\_analyst/\_\_main\_\_.py, lines 25–36
  - repo\_analyst/ui.py, lines 339–356
- Main components (covered) — Major layers are the entrypoints/UI, approval/planner, pipeline, repository run/tools, multi-agent coordinator/specialists, and validated report/writer. Lower-level tools wrap explorer reads and track coverage; the Deep Agent harness has an in-memory workspace for notes. Alternate paths include CLI direct execution, baseline/deep single-agent variants, and multi-agent execution; Gradio approval is multi-agent.
  - repo\_analyst/pipeline.py, lines 42–45
  - repo\_analyst/pipeline.py, lines 81–103
  - repo\_analyst/specialists.py, lines 132–148
  - repo\_analyst/deep\_analyst.py, lines 56–73
- Cross-component execution path (covered) — Representative approval path: Gradio proposes a plan; AnalysisApproval stores a pending plan; approval resumes and confirms that exact submission, then invokes generate\_report with approved steps. Pipeline opens the repository context, runs the multi-agent coordinator, collects citation-checked ReportData while the checkout is open, invokes the narrative writer, and returns data for rendering/export.
  - repo\_analyst/ui.py, lines 205–219
  - repo\_analyst/approval.py, lines 62–70
  - repo\_analyst/pipeline.py, lines 77–107
  - repo\_analyst/report.py, lines 375–399
- Storage and external boundaries (covered) — Remote repositories are fetched through Git over HTTPS into a temporary checkout; local directories may be used in place or cloned for branch selection. Planning checkpoints and review records are held in process memory. Gradio exports use per-run temporary directories in its cache. Models can be OpenAI or Ollama, and tracing can use LangSmith when configured. CLI report files are written to the requested path using exclusive creation.
  - repo\_analyst/repository.py, lines 122–144
  - repo\_analyst/planning.py, lines 124–149
  - repo\_analyst/ui.py, lines 297–315
  - repo\_analyst/models.py, lines 64–77
  - repo\_analyst/pipeline.py, lines 153–171

## Plan

- completed — Inspect the repository’s architecture-relevant source and verify line-numbered evidence
- completed — Delegate the bounded architecture-specialist investigation and reconcile its evidence
- completed — Synthesize cited component roles, call handoffs, and the approved Gradio sequence

## Source coverage

Source returned from 15 files.
- repo\_analyst/\_\_main\_\_.py — full read. read\_file \(52 lines\).
- repo\_analyst/analyst.py — partial read or preview. read\_file \(281 lines\).
- repo\_analyst/approval.py — partial read or preview. read\_file \(139 lines\).
- repo\_analyst/deep\_analyst.py — full read. read\_file \(73 lines\).
- repo\_analyst/models.py — full read. read\_file \(77 lines\).
- repo\_analyst/multi\_analyst.py — partial read or preview. read\_file \(243 lines\).
- repo\_analyst/pipeline.py — partial read or preview. read\_file \(172 lines\).
- repo\_analyst/planning.py — partial read or preview. read\_file \(149 lines\).
- repo\_analyst/report.py — partial read or preview. read\_file \(441 lines\).
- repo\_analyst/report\_writer.py — full read. read\_file \(119 lines\).
- repo\_analyst/repository.py — partial read or preview. read\_file \(144 lines\).
- repo\_analyst/repository\_tools.py — partial read or preview. read\_file \(138 lines\).
- repo\_analyst/settings.py — full read. read\_file \(27 lines\).
- repo\_analyst/specialists.py — full read. read\_file \(149 lines\).
- repo\_analyst/ui.py — partial read or preview. read\_file \(360 lines\).

## Run metrics

- Investigation — 88.384 s, 14 model calls (0 failed), 37 tool calls (0 failed).
  - Tokens — 211,188 in, 10,344 out, 221,532 total. Usage reported for 14 of 14 model calls.
- Report writer — 10.473 s, 1 model calls (0 failed), 0 tool calls (0 failed).
  - Tokens — 8,422 in, 1,456 out, 9,878 total. Usage reported for 1 of 1 model calls.

## Limitations

- Citation checks establish that the excerpt exists in the cited source.
- This architecture-focused review did not independently inspect the underlying RepositoryExplorer implementation, so claims about filesystem filtering, symlinks, and internal read behavior are limited to the exposed tool wrappers.
- The architecture specialist's full prompt and output schema were not included in the supplied specialist excerpt; its tool handoff is evidenced, but deeper prompt details are not asserted.
- Provider endpoint behavior, provider-side retention, and credential provisioning are outside the inspected source.
- architecture — The bounded target list did not include source for AnalysisRequest construction/validation, RepositoryExplorer internals, finding schemas, diagram builder internals, usage limiter implementation, or observability configuration. Claims are confined to the reads cited above.
- architecture — The Gradio and CLI entrypoints are evidenced, but deployment configuration and any additional packaged entry points were not inspected.
- architecture — Provider calls are evidenced by model construction and invoke paths, but remote endpoint behavior, provider-side retention, and credential provisioning are not established by these files.
- architecture — LangSmith tracing is referenced by pipeline/planning code and settings, but the implementation and activation configuration of trace\_analysis were not inspected.
- architecture — The coordinator creates the architecture specialist through specialists.py; the specialist's complete prompt/schema configuration is read, but detailed subordinate execution internals are provided by the Deep Agents dependency and were not inspected.
- architecture — The tool layer is read-only by the exposed operations shown; the underlying explorer implementation was not inspected to independently validate filesystem filtering or symlink behavior.
- The draft summary was omitted because some citations failed validation.
