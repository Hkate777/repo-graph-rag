# repo-graph-rag

**Graph-grounded retrieval augmentation for offline Gemma 4 coding agents.**
An open-source library that turns repository code-graphs and code embeddings into
structured, budget-aware context for software-engineering (SWE) agents that run
fully offline on consumer hardware.

Built for the [Gemma 4 Developer Agent — Paper Track](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper) (Kaggle / Google DeepMind).

## Why

Cloud API coding agents dominate SWE-bench, but the goal of an *offline* agent
(fits on a single consumer accelerator) fails at a mundane step: **finding the
right code**. Flat chunk-and-embed retrieval loses exactly the structure that
matters — callers, callees, imports — so the model hallucinates dependencies it
never saw.

repo-graph-rag fixes this by combining a **repository code graph** with a
**pluggable code-embedding index** through **graph-propagation reranking**,
then assembling context under a strict token budget.

## Features

- `build_graph()` — static (AST) repository code graph: module/class/function/method
  nodes; `DEFINES` / `IMPORTS` / `CALLS` edges; hub-name noise capping; method-body
  dedenting; JSON-serializable.
- `TfidfEmbedder` — zero-dependency reference embedder with fit-time vector caching.
  The interface (`embed()` / `embed_node()`) is deliberately identical to a dense
  code-embedding adapter, so official **Gemma 4 embeddings** drop in with two methods.
- `GraphRetriever` — semantic seeds + propagation over `CALLS`/`IMPORTS`,
  merged reranking (no seed lock-in), tunable mixing weight `beta`, and budgeted
  context assembly.

## Install

```bash
pip install -e .
# or directly:
pip install "git+https://github.com/Hkate777/repo-graph-rag.git"
```

## Quickstart

```python
from repo_graph_rag import build_graph, TfidfEmbedder, GraphRetriever

g = build_graph("path/to/repo", "package_dir")
ids = [i for i, n in g.nodes.items() if n.type in ("function", "method")]
emb = TfidfEmbedder()
emb.fit(ids, [g.nodes[i].doc + "\n" + g.nodes[i].code for i in ids])

r = GraphRetriever(g, emb)
nodes = r.graph_retrieve("decode token and verify its signature", beta=0.15)
context, tokens = r.assemble_context(nodes, budget_tokens=1500)
```

## Reproduce the benchmark

```bash
python experiments/run_benchmark.py   # full multi-repo benchmark + ablation
python experiments/run_demo.py        # original single-repo demo
python -m pytest tests/ -q            # 15 unit tests
```

`run_benchmark.py` clones [pyjwt](https://github.com/jpadilla/pyjwt) and
[itsdangerous](https://github.com/pallets/itsdangerous) on first run and writes
`results/benchmark.json` plus three figures.

## Results at a glance

No need to download the large graph files — the headline numbers are right here.
Full per-query data is in `results/benchmark.json` (8 KB).

| Repository | Suite | Metric | Flat | Graph-expanded (ours) |
|---|---|---|---|---|
| pyjwt (173 nodes) | Direct (n=5) | recall@10 | 0.90 | **1.00** |
| pyjwt | Multi-hop (n=3) | recall@10 | 0.833 | **0.917** |
| itsdangerous (80 nodes) | Direct (n=5) | recall@10 | **1.00** | 0.90 |
| itsdangerous | Multi-hop (n=2) | recall@10 | 0.50 | **1.00** |

Multi-hop gains replicate across both repositories (+8.4 and +50 recall points).
We also report an **honest negative result**: on lexically unambiguous direct
queries in itsdangerous, propagation slightly hurts recall (1.00 → 0.90) by
diluting the top-k with neighbors — the method helps when the query underdetermines
structure, not when flat retrieval is already certain.

### Beta ablation (mean recall@10 over all queries)

| β | 0.0 (pure semantic) | 0.15 | 0.35 | 0.6 | 1.0 |
|---|---|---|---|---|---|
| pyjwt | 0.875 | **0.969** | 0.969 | 0.969 | 0.969 |
| itsdangerous | 0.857 | **1.000** | 0.929 | 0.929 | 0.929 |

A small mixing weight (β=0.15) is optimal in both repositories; over-weighting the
graph re-introduces neighbor dilution.

![Retrieval comparison](results/fig_retrieval_comparison.png)
![Beta ablation](results/fig_ablation_beta.png)
![Generalization](results/fig_generalization.png)

## Compressed graph data

The per-node code graphs are stored **gzip-compressed** to keep the repository light:

| File | Compressed | Uncompressed |
|---|---|---|
| `results/pyjwt_graph.json.gz` | 32 KB | ~300 KB |
| `results/itsdangerous_graph.json.gz` | 16 KB | ~128 KB |

`Graph.from_json()` transparently decompresses any path ending in `.gz`, so loading
is a single line — no manual unpacking needed:

```python
from repo_graph_rag import Graph

g = Graph.from_json("results/pyjwt_graph.json.gz")
print(len(g.nodes), "nodes,", len(g.edges), "edges")
```

To inspect the raw JSON from the shell:

```bash
gunzip -c results/pyjwt_graph.json.gz | head -c 200
# or decompress fully:
gunzip -k results/pyjwt_graph.json.gz
```

`to_json()` is symmetric: pass a `.gz` path to write compressed output directly.
The three result PNGs (~130 KB total) are kept uncompressed so GitHub renders them
inline in the README.

## Roadmap

- Load the competition-provided code-graphs and Gemma 4 embeddings via the adapter.
- Scale to a 50–100 task SWE-bench Lite subset; add end-to-end patch accuracy for an
  offline Gemma 4 agent (E4B / 26B MoE).
- Confidence-gated propagation to address the direct-query regression.
- Sweep propagation depth beyond one hop.

Built for the [Gemma 4 Developer Agent — Paper Track](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper) (Kaggle / Google DeepMind).
