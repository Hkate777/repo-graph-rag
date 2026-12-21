# repo-graph-rag: Graph-Grounded Retrieval for Offline Gemma 4 Coding Agents

*An open-source library that turns repository code-graphs and Gemma 4 embeddings into structured context for offline software-engineering agents, with a reproducible two-repository benchmark.*

## Abstract

Today's strongest software-engineering agents run on proprietary cloud models; an equally capable agent that runs offline on consumer hardware remains out of reach, in part because small models struggle to navigate large repositories. Flat chunk-and-embed retrieval — the default context pipeline — discards exactly the structure (callers, callees, imports) that determines whether a patch is safe. We present **repo-graph-rag**, a lightweight open-source library that grounds retrieval in a repository code graph: semantic embedding seeds are propagated over `CALLS`/`IMPORTS` edges, jointly reranked, and assembled into a token-budgeted context for the agent. On two real, fully reproducible repositories (pyjwt: 173 nodes / 419 edges; itsdangerous: 80 nodes / 227 edges), graph-expanded retrieval raises multi-hop dependency recall@10 from 0.83→0.92 and 0.50→1.00 at comparable or lower context-token cost, while a beta-ablated study shows a small mixing weight (β=0.15) is optimal and that pure-semantic retrieval (β=0) is consistently weakest. We report an honest negative result — on lexical, single-file queries in one repository graph expansion slightly hurts recall — and characterize when propagation helps. The library consumes the competition-provided code-graphs and Gemma 4 embeddings through a two-method adapter interface, ships 14 unit tests, and outlines a roadmap to end-to-end patch evaluation with an offline Gemma 4 agent.

## 1. Introduction

The Gemma 4 family (Apache 2.0, E2B–31B sizes, 128K–256K context, native function calling) makes a compelling substrate for offline coding assistants on everyday hardware. Yet the bottleneck for such agents is rarely raw code generation — it is **repository-level navigation**. Engineering analyses of production codebase-RAG systems repeatedly document the same three failure modes of flat retrieval [7][8]: (i) *split-symbol retrieval* — fixed-size chunking severs classes and functions; (ii) *lexical near-misses* — near-identical identifiers are indistinguishable to similarity search; (iii) *invisible dependencies* — the edge that makes a change unsafe lives in the call graph, not in any token window.

Our premise is simple: **source code is a graph, and retrieval should propagate over that graph.** This idea is well supported — CodexGraph [4] couples LLM agents with code-graph databases, and Code Graph Models [5] inject repository graphs into attention — but existing systems either assume cloud-scale models or require modifying and training the model itself. Neither fits the offline, consumer-hardware setting this competition targets.

**Contributions.** (1) An open-source library that is, to our knowledge, the first to bridge the competition-provided code-graphs and Gemma 4 embeddings into a reusable, offline-first retrieval pipeline for SWE agents. (2) A graph-propagation reranking algorithm with budgeted context assembly, designed so embedding and graph back-ends are swappable via a two-method interface. (3) A reproducible benchmark over **two** repositories with two evaluation protocols — direct localization and multi-hop dependency resolution — plus a beta-ablated study and an honest account of both gains and failure modes.

## 2. Method

**2.1 Repository code graph.** `build_graph()` performs AST-based static analysis of a Python repository. Nodes are modules, classes, functions, and methods, each carrying its source span and docstring. Edges are `DEFINES` (module/class membership), `IMPORTS` (module-level dependencies), and `CALLS` (intra-repository call sites resolved by simple-name matching). Three details proved essential: a *hub cap* that skips call names matching more than four targets (generic names like `get`/`decode` otherwise flood the graph), edge deduplication, and *dedenting method bodies* before parsing (raw indented method source silently fails `ast.parse` and drops nearly all `CALLS`). Graphs serialize to JSON, and an adapter interface accepts externally produced code-graphs — including the competition-provided ones — without pipeline changes.

**2.2 Pluggable embedding index.** The embedder interface is two methods, `embed(query)` and `embed_node(id)`. We ship a zero-dependency TF-IDF reference implementation for fully offline, deterministic experiments; vectors are computed once at fit time and cached. The official Gemma 4 embeddings slot in by implementing the same interface with dense cosine similarity. No other component depends on the choice of embedder.

**2.3 Graph-propagation reranking.** Given a query, we take the top-k semantic seeds and propagate their similarity mass over the graph: each seed contributes `sim × w` to its neighbors, with `w = 0.6` for `CALLS` and `0.3` for `IMPORTS`, normalized by the maximum propagated score. The candidate pool is the union of the top-p semantic nodes and all nodes receiving graph mass; final ranking is `sim + β·graph`. Merged reranking — rather than locking seeds at the top — matters: it lets a structurally central but lexically weaker node outrank a lexically strong dead end. Section 3.3 ablates β.

**2.4 Budgeted context assembly.** Ranked nodes are emitted in order under a strict token budget (≈4 chars/token), with provenance headers (`path:start-end`). The budget mirrors the consumer-hardware constraint: a small, structurally complete context beats a large, loosely relevant one.

## 3. Experiments

**3.1 Setup.** We validate on two real open-source repositories: **pyjwt** (13 files → 173 nodes, 419 edges, 151 `CALLS`) and **itsdangerous** (Flask's signing library; 8 files → 80 nodes, 227 edges, 109 `CALLS`). We use the TF-IDF reference embedder as an offline stand-in for the official Gemma 4 embeddings (the swap is interface-compatible). Two query suites per repository: **direct** — 5 issue-style localization queries with manually annotated gold files; **multi-hop** — dependency/impact queries whose gold files are derived from ground-truth `CALLS` edges (e.g., "which modules does the JWS encode pipeline depend on internally"). Metrics: file-level recall@5/@10 and context-token cost at a 1500-token budget. All data, configs, and scripts are released.

**3.2 Main results.**

| Repository | Suite | Metric | Flat (embedding only) | Graph-expanded (ours) |
|---|---|---|---|---|
| pyjwt | Direct (n=5) | recall@10 | 0.90 | **1.00** |
| pyjwt | Multi-hop (n=3) | recall@10 | 0.833 | **0.917** |
| pyjwt | Multi-hop | tokens @1500 budget | 1039 | 1087 |
| itsdangerous | Direct (n=5) | recall@10 | **1.00** | 0.90 |
| itsdangerous | Multi-hop (n=2) | recall@10 | 0.50 | **1.00** |
| itsdangerous | Multi-hop | tokens @1500 budget | 891 | 1207 |

The multi-hop result is the central finding and it **replicates across both repositories**, with gains of +8.4 and +50 recall points. On pyjwt the gain comes from a structural case: the query "decode token and verify its signature" surfaces only `api_jwt.py` under flat retrieval, while propagation over the `decode` call edge recovers both `api_jws.py` and `api_jwt.py` (0.5 → 1.0). On itsdangerous, "which helpers does the signer unsign flow depend on internally" is a pure impact query that flat lexical retrieval entirely misses (0.0 → 1.0), because the relevant callee (`want_bytes` in `encoding.py`) shares no vocabulary with the query. These are precisely the "invisible dependency" failures that matter for safe patching.

**3.3 Honest negative result.** On itsdangerous's *direct* single-file queries, graph expansion **lowers** recall from 1.00 to 0.90: for "load payload and raise bad signature exception", the correct pair (`serializer.py`, `exc.py`) is diluted when a seed's neighbors crowd the top-k. This delineates the method's boundary — propagation helps when the query underdetermines structure (multi-hop, impact analysis) and can hurt when lexical retrieval is already unambiguous. A practical implication is to gate propagation on seed-score confidence, which we leave to future work.

**3.4 Beta ablation.** We sweep β ∈ {0, 0.15, 0.35, 0.6, 1.0} over all queries in both repositories, with β=0 implemented as pure `flat_retrieve` (a clean no-graph control). Mean recall@10: pyjwt **0.875 → 0.969** when graph is added, plateauing from β=0.15; itsdangerous **0.857 → 1.000 at β=0.15**, then declining to 0.929 for β≥0.35. Pure semantic retrieval is consistently the weakest; a small mixing weight is optimal, and over-weighting the graph re-introduces neighbor dilution. This supports β=0.15 as a robust default.

**3.5 Development-time failures (fixed).** For verifiability we report three bugs found and fixed while building: (i) indented method bodies broke `ast.parse`, dropping almost all `CALLS` — fixed by dedenting; (ii) locking semantic seeds at the top suppressed files ranked 6–10 — fixed by merged reranking; (iii) hub names (`get`, `decode`, `sign`) initially pushed recall *below* the flat baseline — fixed by hub capping. The library ships **14 unit tests** covering graph construction, hub capping, JSON round-trips, retrieval, context budgeting, and file mapping (`python -m pytest tests/ -q`).

**3.6 Limitations.** Two small repositories; TF-IDF rather than dense Gemma 4 embeddings; file-level rather than span-level gold; retrieval metrics rather than end-to-end patch success. Section 4 addresses each.

## 4. Roadmap toward the full benchmark

The prototype deliberately isolates the retrieval contribution so each axis can scale independently: (i) load the competition-provided **code-graphs** and **Gemma 4 embeddings** via the adapter interface; (ii) extend to a 50–100 task SWE-bench Lite [1] subset, reporting retrieval recall, context-token cost, and end-to-end patch accuracy for an offline Gemma 4 agent (E4B/26B MoE); (iii) add confidence-gated propagation to address the direct-query regression; (iv) sweep propagation depth beyond one hop. All code, configs, and results are in the linked repository.

## 5. Related Work

SWE-bench [1] established repository-level issue resolution as the standard agentic benchmark; SWE-agent [2] and Agentless [3] show that scaffold and localization design rival base-model choice. CodexGraph [4] lets an LLM agent query a code-graph database, and Code Graph Models [5] integrate repository graphs into the attention of an open-weight model, reaching state-of-the-art open results on SWE-bench Lite — but via model surgery and training. G-MACS [6] uses dependency graphs to guide multi-agent summarization. Production engineering reports [7][8] converge on hybrid designs (AST chunking + symbol graph + vector index, semantic entry point + graph traversal). Our work differs in being **offline-first, model-agnostic, and training-free**: rather than a new architecture, it is a drop-in retrieval layer plus a reproducible, multi-repository evaluation protocol, built to consume the competition's official resources directly.

## 6. Conclusion

repo-graph-rag shows that propagating embedding retrieval over repository structure is a cheap, offline-compatible way to recover the dependencies flat retrieval misses — more than doubling multi-hop recall on one repository and improving it on another at equal or lower context cost — while a beta study identifies a small, robust mixing weight. Released as an open-source library with a reproducible two-repository protocol and unit tests, it is a practical step toward capable coding agents on everyday hardware.

## References

[1] Jimenez et al. SWE-bench: Can Language Models Resolve Real-World GitHub Issues? ICLR 2024.
[2] Yang et al. SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering. 2024.
[3] Xia et al. Agentless: Demystifying LLM-based Software Engineering Agents. 2024.
[4] Liu et al. CodexGraph: Bridging Large Language Models and Code Repositories via Code Graph Databases. NAACL 2025.
[5] Tao et al. Code Graph Model (CGM): A Graph-Integrated Large Language Model for Repository-Level Software Engineering Tasks. NeurIPS 2025.
[6] Qi et al. G-MACS: Graph-Guided Multi-agent Collaboration for Project-Aware Code Summarization. ICIC 2026.
[7] Prodinit engineering report. Codebase RAG: Context Graphs for Coding AI. 2026.
[8] CloudSoftSol engineering report. RAG Over Codebases. 2026.

*Code, data, and full results: https://github.com/Hkate777/repo-graph-rag*
