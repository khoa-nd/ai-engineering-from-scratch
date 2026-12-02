# Practical Best Practices for Building with LLMs and AI Agents

> Field notes for engineers who ship LLM features and agents to production. Each practice has a short explanation of *why* it works, because a rule you understand is a rule you can adapt.

These practices are grouped by the layer of the system they affect: context and caching, prompting, tools, orchestration, cost, memory, evaluation, reliability, security, human oversight, observability, retrieval, and shipping. Most of them come from one observation: **an LLM call is expensive, slow, non-deterministic, and only as good as the context you give it.** Every practice below either cuts the cost, cuts the latency, reduces the non-determinism, or improves the context.

---

## 1. Context engineering and the KV cache

### 1.1 Append to the context. Don't edit it.

This is the practice with the biggest effect on agent cost and latency, and the least well known.

An LLM request runs in two phases:

- **Prefill.** The model reads the whole prompt and computes the attention keys and values (the **KV cache**) for every input token. Cost and time grow with prompt length.
- **Decode.** The model generates output tokens one at a time, reusing the KV cache.

In an agent loop the prompt grows every turn: system prompt, tool definitions, history, tool results. If you run prefill on the whole prompt each turn, you pay again for tokens the model has already processed.

**Prefix caching** removes that cost. Inference engines and API providers reuse the KV cache for any prefix that matches a recent request exactly. The match must be exact, token for token, from the start. When one token changes, the cache is invalid from that point to the end.

So build agents to **append messages and tool results to the end of the context**. Don't modify, reorder or insert content at the start or in the middle. Then the old prefix keeps its KV cache, and each turn only prefills the new tokens.

```mermaid
flowchart LR
    subgraph Good["Append-only: cache hit"]
        A1[System prompt] --> A2[Tool definitions] --> A3[Turn 1] --> A4[Tool result 1] --> A5[Turn 2 NEW]
    end
    subgraph Bad["Edit in the middle: cache miss"]
        B1[System prompt] --> B2[Tool definitions EDITED] --> B3[Turn 1] --> B4[Tool result 1] --> B5[Turn 2 NEW]
    end
```

In the "Good" case only *Turn 2* needs prefill. In the "Bad" case, everything after the edited tool definitions is prefilled again. On a long agent session that can be most of the token bill and most of the time to first token.

### 1.2 Put stable content first and volatile content last

Order the context from least to most likely to change:

1. System prompt and policies
2. Tool definitions
3. Static reference material (docs, schemas, style guides)
4. Conversation history
5. The latest user message or tool result

A common mistake is putting a **timestamp at the top of the system prompt**, for example `Current time: 2026-12-02 10:41:07`. It changes every request, so the cache misses on every request. If the model needs the time, put it near the end, or round it to the day.

### 1.3 Keep the tool list fixed during a session

Adding or removing tools mid-session changes the tool-definition block near the start of the context. That invalidates the cache, and it can confuse the model when earlier turns refer to tools that no longer exist. To narrow what the agent may do in a given state, **restrict instead of removing**:

- Use `tool_choice` settings, or decoding constraints where your stack supports them.
- Or have the tool reject calls that aren't allowed in the current state, with a clear message.

### 1.4 Serialize deterministically

If your code builds context from dictionaries or JSON, make the serialization deterministic: sorted keys, stable formatting, no random IDs in the prefix. Two semantically identical prompts that differ in key order are different token sequences, so they are two cache misses.

### 1.5 Compact on purpose, not every turn

Context windows fill up, and you eventually have to summarize or drop history. Compaction **rewrites the prefix**, so it costs one full cache miss. Do it rarely, at natural boundaries such as the end of a subtask, and not as a small rewrite on every turn.

### 1.6 Treat the file system as extended memory

Don't put a 40,000-token log file or API response into the context. Write it to a file or object store and give the model a **reference** (path, URL or ID) plus a short summary. The model can read the relevant part when it needs it. This is lossless compression: nothing is thrown away, it just leaves the context window.

### 1.7 More context isn't always better

Model quality drops as context grows ("context rot"). Distractors compete for attention, and the important instruction gets lost among tool output. Give the model the **smallest set of high-signal tokens** that lets it do the task. Retrieve when needed instead of preloading everything "just in case".

### 1.8 Long documents first, question last

When the prompt includes long documents, put the documents first and the instructions or question at the end. Models tend to answer better when the question is closest to where generation starts. This ordering is also cache-friendly, because the documents are the stable part.

### 1.9 Restate the plan at the end of the context

In long tasks, have the agent maintain a short `todo` or plan and update it near the end of the context as it works. This keeps the goal in recent attention, so it isn't buried 100k tokens back. It is cheap and noticeably reduces drift in long-horizon tasks.

### 1.10 Leave errors in the context

When a tool call fails, don't remove the failed attempt from the history. A visible error and stack trace is evidence: it lets the model update its beliefs and avoid repeating the mistake. Hiding failures makes agents retry the same broken action.

---

## 2. Prompting

### 2.1 Be explicit, and give the reason

Models follow instructions more reliably when they understand the purpose. "Never use ellipses" is weaker than "Never use ellipses, because this text is read aloud by a speech engine that can't pronounce them."

### 2.2 Separate instructions from data

Wrap inputs in clear delimiters such as XML-style tags (`<document>`, `<ticket>`, `<email>`) so the model can tell what you are asking from what it is processing. This also gives some (not complete) protection against prompt injection.

### 2.3 Vary few-shot examples

Few-shot examples are powerful, and models copy them closely. If every example has the same structure, length and phrasing, the model will reproduce that pattern even when it doesn't fit. Use varied examples, and include edge cases.

### 2.4 Use structured outputs, not parsing

When code consumes the output, use the provider's **structured output / JSON schema** support or constrained decoding instead of extracting fields with regex. Validate the result against the schema anyway, and treat a validation failure as a normal, retryable error.

### 2.5 Match reasoning effort to the task

Reasoning ("thinking") improves multi-step problems but costs tokens and latency. Use high effort for planning, debugging and difficult analysis. Use low effort, or none, for classification, extraction and formatting.

### 2.6 Version prompts like code

Prompts are production logic. Keep them in source control, review changes, and run evals on every change (see section 7). A one-word edit can change behavior across thousands of requests.

---

## 3. Tool design

### 3.1 Fewer, better tools

Each tool definition takes context and adds a decision for the model. Prefer a few well-designed, higher-level tools (`search_tickets`, `update_ticket`) over one-to-one wrappers of every API endpoint. Consolidate tools that are always called together.

### 3.2 Name and document tools as you would for a new colleague

- Use clear names with a namespace prefix (`jira_search`, `gitlab_create_mr`) so the model, and you, can tell systems apart.
- Write docstrings that say **when** to use the tool, not just what it does.
- Use enums and typed parameters instead of free-text strings wherever possible.

### 3.3 Return high-signal output

Tool results become context. Return what the model needs to decide its next step: readable identifiers instead of opaque UUIDs, relevant fields instead of full objects. Paginate or truncate large results, and **say that you did**, for example "showing 20 of 312, refine with `query=`".

### 3.4 Make errors actionable

`Error 400` teaches the model nothing. `Invalid date format "12/02/2026"; expected ISO 8601 like "2026-12-02"` lets it fix the call in one step. Write error messages for the model.

### 3.5 Design parameters so mistakes are hard

Require absolute paths instead of relative ones. Use enums instead of strings. Require explicit confirmation flags for destructive operations. Each parameter that can't be misused removes a whole category of agent errors.

### 3.6 Make tools idempotent and support dry runs

Agents retry, and so do networks. A tool that creates a duplicate ticket on retry causes problems in production. Accept idempotency keys, and provide `dry_run` modes for anything that changes external systems.

### 3.7 Use a standard protocol

Exposing tools through a standard protocol such as the **Model Context Protocol (MCP)** lets one integration work with any agent runtime that supports it, instead of being rewritten for each framework.

---

## 4. Orchestration and architecture

### 4.1 Start with a workflow, not an agent

If you can write the steps down, write them down. A deterministic workflow (prompt chain, router, parallel fan-out) is cheaper, faster and easier to test than an autonomous agent. Use agents where the path really can't be predicted in advance.

### 4.2 Own your control flow

Frameworks are useful, but you should be able to explain and change the agent loop: what runs when, what stops it, and what happens on failure. If the framework hides that, you can't debug it in production.

### 4.3 Single agent first, multi-agent for breadth

Multi-agent systems cost more tokens and add coordination failures. They work well for **broad, parallelizable** tasks, such as researching ten independent questions, and badly for tightly coupled tasks where every step depends on the previous one. Start with one capable agent and split only when you have evidence you need to.

### 4.4 Use subagents to isolate context

A good reason to use a subagent is **context hygiene**. The subagent explores, reads 50 files and makes failed attempts in its own context, then returns a **short summary** to the parent. The parent's context stays clean and its cache prefix stays intact.

### 4.5 Every loop needs a stop condition

Set a maximum step count, a time limit and a token or cost budget for every agent run. Detect loops, such as the same tool called with the same arguments three times. An agent without limits will eventually turn one bad input into a large bill.

### 4.6 Checkpoint long-running work

Agents that run for minutes or hours will hit crashes, deploys and rate limits. Persist state at each step (durable execution) so a run can **resume**, not restart. This also makes it possible to pause for human approval for hours or days.

### 4.7 Keep agents small and focused

An agent with one clear job, a short prompt and a few tools is easier to evaluate and more reliable than a general-purpose agent with 60 tools. Compose small agents in your own workflow code.

---

## 5. Cost and latency

### 5.1 Route by difficulty

Not every step needs the strongest model. Use small, fast models for classification, extraction, routing and formatting, and the strongest model for planning, hard reasoning and final review. A simple router often cuts cost by a large factor with no measurable loss in quality.

### 5.2 Use prompt caching

Most providers bill cached input tokens at a fraction of the normal price, and cached prefixes also reduce time to first token. Everything in section 1 helps here. **Track your cache hit rate** as a first-class metric.

### 5.3 Use batch APIs for anything that isn't interactive

Offline evals, backfills, nightly summarization and bulk classification usually don't need a response in seconds. Batch APIs typically cost about half as much.

### 5.4 Limit output tokens

Output tokens usually cost more than input tokens, and they set the latency, because decode is sequential. Ask for concise output, set `max_tokens`, and don't ask the model to repeat the input back.

### 5.5 Stream when a person is waiting

Streaming doesn't make a request finish sooner, but it greatly improves perceived latency. Use it for anything a person watches.

### 5.6 Measure cost per successful task

Cost per token is misleading. A cheaper model that needs three retries and a human fix costs more than an expensive model that gets it right the first time. Measure **cost per accepted outcome**, such as a resolved ticket, a merged MR or a correct answer.

---

## 6. Memory

### 6.1 Separate working context from long-term memory

The **context window** is working memory for this task. **Long-term memory** is what persists across sessions: user preferences, project facts, lessons learned. Keep them separate and decide explicitly what is promoted from one to the other.

### 6.2 Write memories deliberately, with provenance

Every long-term memory should record where it came from, when, and why it was saved. Memories without provenance can't be audited or corrected.

### 6.3 Review what goes into memory

Agents can turn one harmless interaction into an over-general rule ("the user said skip the tests once" becomes "always skip tests"). Untrusted input can also **poison** memory on purpose. Treat writes to long-term memory as a privileged action: validate, scope, expire and review them.

---

## 7. Evaluation and quality

### 7.1 Start with error analysis, not metrics

Before building dashboards, **read 50–100 real traces** and write down what went wrong. Group the failures into categories. The categories tell you what to measure. Generic metrics such as "helpfulness" rarely match your actual failure modes.

### 7.2 Build the eval set from real failures

Each production bug becomes a test case. Over time this gives you a **regression suite** that reflects your actual risk. Run it in CI on every prompt, model or tool change.

### 7.3 Prefer code checks to LLM judges

If you can check something with code (valid JSON, test passes, link resolves, SQL runs), do it. It's cheap, fast and deterministic. Use LLM judges only for judgments that really need language understanding.

### 7.4 Make LLM judges binary, then validate them

Pass/fail with a specific rubric is more reliable than a 1–10 score. Before trusting a judge, check its agreement with human labels on a sample. A judge that hasn't been validated is just another unchecked model output.

### 7.5 Don't let a model grade itself

Models tend to rate their own outputs more favorably. Use a **different model**, or at least a different prompt and context, to review than to generate. This matters most for automated QA gates.

### 7.6 Evaluate the trajectory, not just the result

An agent can reach the right answer by an unsafe or wasteful route: deleting files and recreating them, or making 40 tool calls where 4 would do. Evaluate the steps taken, the tool calls made and the cost, as well as the final answer.

### 7.7 Account for non-determinism

Run each eval case several times. Report pass rates and consistency, not single runs. A test that passes 6 times out of 10 is a flaky feature, not a passing one.

---

## 8. Reliability

### 8.1 Retries, timeouts and fallbacks

Wrap every model and tool call in timeouts and retries with exponential backoff and jitter. Have a fallback model or provider for critical paths. Rate limits and transient errors are normal at scale.

### 8.2 Validate every output that crosses a boundary

Schema-validate structured outputs. Check that referenced IDs exist. Verify that generated code compiles. Never pass unvalidated model output directly into a database write, a shell or a customer message.

### 8.3 Pin model versions

Use dated model identifiers, not moving aliases, in production. When you upgrade, run the full eval suite first. A "better" model can still regress on your specific tasks.

### 8.4 Use low temperature for deterministic tasks

For extraction, classification and code changes, lower randomness where the model allows it (some reasoning models fix sampling parameters). Use higher temperature only where variety is the goal.

---

## 9. Security

### 9.1 Treat everything the model reads as untrusted

Web pages, emails, tickets, documents, tool results and retrieved chunks can all contain **prompt injection**, meaning instructions the model may follow. There's no prompt-level fix that works completely. Rely on architecture to defend against it.

### 9.2 Avoid the "lethal trifecta"

An agent is easiest to exploit when it has all three of:

1. access to **private data**,
2. exposure to **untrusted content**,
3. a way to **send data out** (HTTP requests, emails, comments, image URLs).

Remove at least one of the three for any agent that runs without supervision.

### 9.3 Keep secrets out of the prompt

API keys and passwords should never enter the model's context. Inject credentials at the **tool layer**: the model calls `gitlab_create_mr(...)` and the tool adds the token. Use least-privilege, short-lived and scoped credentials.

### 9.4 Sandbox code execution and restrict network access

Run model-written code in isolated sandboxes with no access to production credentials. Allowlist outbound network destinations. Assume code generated by the model will eventually do something you didn't intend.

### 9.5 Require approval for irreversible actions

Deleting data, sending external messages, spending money, deploying to production and committing to customers should all pass through a human or a strict policy gate. Grant autonomy one **action type** at a time, not all at once.

---

## 10. Human in the loop

### 10.1 Make the human a tool call

Model human approval as a tool the agent calls (`request_approval(summary, diff, risk)`), not as a special case outside the loop. The workflow then pauses durably, resumes when the human answers, and records the decision in the trace.

### 10.2 Tier approvals by risk

- Low-risk actions run automatically and are logged.
- Medium-risk actions are batched for periodic review.
- High-risk actions block until a human approves.

Asking a human to approve everything means they soon approve everything without reading it.

### 10.3 Show evidence, not just a question

An approval request should include what will change (a diff), why (the reasoning or ticket), and how it was checked (test results). Reviewers should be able to decide in seconds without opening other tools.

---

## 11. Observability

### 11.1 Trace every call

Log the prompt, response, tool calls, token counts (including **cached tokens**), latency, cost and model version for every step. Standard conventions, such as the OpenTelemetry semantic conventions for generative AI, keep traces portable between tools.

### 11.2 Watch the metrics that matter for agents

- Task success rate and cost per successful task
- Cache hit rate (see section 1)
- Steps per task and loop/timeout rate
- Human intervention rate and approval latency
- Tool error rate per tool

### 11.3 Make traces replayable

When an agent fails in production, you should be able to load the exact trace and replay it against a new prompt or model. That is how production failures become test cases (see 7.2).

---

## 12. Retrieval (RAG)

### 12.1 Use hybrid search, then rerank

Combine keyword search (BM25), which is good for exact names, codes and IDs, with embedding search, which is good for meaning. Then rerank the top candidates. This beats either method alone in most enterprise corpora.

### 12.2 Chunk with context

A chunk that says "revenue grew 3%" is useless without knowing which company and which quarter. Prepend document-level context (title, section, entity) to each chunk before embedding.

### 12.3 Evaluate retrieval separately from generation

If retrieval misses the right document, no prompt will fix the answer. Measure retrieval quality (recall@k on labeled queries) on its own, before measuring end-to-end answers.

### 12.4 Cite sources

Make the model cite the chunks it used. Citations let users verify answers, let you detect hallucinations automatically, and build trust.

---

## 13. Shipping

### 13.1 Start in shadow mode

Run the agent alongside the existing process. It produces outputs but doesn't act. Compare its outputs to what humans actually did. Promote it to suggest-only, then to acting with approval, then to autonomous, as the evidence supports.

### 13.2 Put AI behavior behind feature flags

Let prompt versions, model choices and autonomy levels be switched per tenant or client without a deploy. You'll need to roll back quickly at some point.

### 13.3 Write down what the agent must never do

Keep an explicit list of prohibited actions, enforce it in the tool layer, and test it in your eval suite. A prompt saying "please don't" is not a control.

---

## Quick checklist

| Area | Check |
|---|---|
| Context | Append-only history; stable prefix first; no timestamps at the top; fixed tool list; deterministic serialization |
| Context | Large outputs stored outside the context and referenced; plan restated near the end; errors left visible |
| Prompting | Explicit instructions with reasons; delimited data; varied examples; structured outputs; prompts in version control |
| Tools | Few, namespaced, well-documented; concise output; actionable errors; idempotent; dry-run support |
| Orchestration | Workflow before agent; single agent before multi-agent; subagents for context isolation; step, time and cost limits; checkpoints |
| Cost | Routing by difficulty; prompt caching with hit rate tracked; batch APIs for offline work; output limits; cost per successful task |
| Memory | Working context separate from long-term memory; provenance recorded; memory writes reviewed |
| Quality | Error analysis first; regression suite from real failures; code checks before judges; validated binary judges; independent reviewer model; trajectory evals; repeated runs |
| Reliability | Timeouts, retries, fallbacks; output validation; pinned model versions |
| Security | All inputs treated as untrusted; trifecta broken; secrets injected at the tool layer; sandboxes and egress allowlists; approval for irreversible actions |
| Human in the loop | Approval as a tool call; risk tiers; evidence attached to every request |
| Observability | Full traces including cached tokens; agent-specific metrics; replayable traces |
| Retrieval | Hybrid search with reranking; contextual chunks; retrieval evaluated separately; citations |
| Shipping | Shadow mode first; feature flags; prohibited actions enforced in code |

---

*These are living notes. If a practice here contradicts what your evals show, trust your evals.*
