"""run_benchmark.py — 多仓库可复现实验套件（论文正式实验的数据来源）。

在两个真实公开仓库上对比 flat 嵌入检索与图扩展检索，并做 beta 权重消融。
用法：python experiments/run_benchmark.py
输出：results/benchmark.json + 3 张图
  - fig_retrieval_comparison.png  主结果（两仓库 direct / multi-hop recall）
  - fig_ablation_beta.png         beta 消融曲线
  - fig_generalization.png        跨仓库泛化对比
"""
import json
import os
import subprocess
import sys
from collections import defaultdict

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from repo_graph_rag import GraphRetriever, TfidfEmbedder, build_graph, file_of

OUT_DIR = os.path.join(BASE, "results")
REPO_DIR = os.path.join(BASE, "data", "public_repos")
os.makedirs(OUT_DIR, exist_ok=True)

# 每个仓库: (名称, git URL, 本地目录, 包子目录, 克隆后包名)
REPOS = [
    {
        "name": "pyjwt",
        "url": "https://github.com/jpadilla/pyjwt.git",
        "dir": "pyjwt",
        "pkg": "jwt",
        "direct": [
            ("token is expired, expiration claim validation fails", {"jwt/api_jwt.py"}),
            ("HMAC RSA ECDSA signing and verification algorithm", {"jwt/algorithms.py"}),
            ("fetch JSON web keys from JWKS endpoint", {"jwt/jwks_client.py"}),
            ("decode token and verify its signature", {"jwt/api_jws.py", "jwt/api_jwt.py"}),
            ("base64url encode decode with padding", {"jwt/utils.py"}),
        ],
        "multihop": [
            ("which modules does the JWS encode pipeline depend on internally", "PyJWS.encode", "callees"),
            ("what code paths call into the base64url decode helper", "base64url_decode", "callers"),
            ("which components does the top-level jwt decode flow invoke", "PyJWT.decode", "callees"),
        ],
    },
    {
        "name": "itsdangerous",
        "url": "https://github.com/pallets/itsdangerous.git",
        "dir": "itsdangerous",
        "pkg": "src/itsdangerous",
        "direct": [
            ("sign a value with HMAC and verify the signature", {"src/itsdangerous/signer.py"}),
            ("URL safe base64 encoding and decoding helpers", {"src/itsdangerous/encoding.py"}),
            ("timestamp signer validate age and timestamp", {"src/itsdangerous/timed.py"}),
            ("load payload and raise bad signature exception", {"src/itsdangerous/serializer.py", "src/itsdangerous/exc.py"}),
            ("compact JSON dumps and loads serializer", {"src/itsdangerous/_json.py"}),
        ],
        "multihop": [
            ("which helpers does the signer unsign flow depend on internally", "Signer.unsign", "callees"),
            ("what code paths call into the want_bytes conversion helper", "want_bytes", "callers"),
            ("which internal calls does base64 encoding rely on", "base64_encode", "callees"),
        ],
    },
]

BETAS = [0.0, 0.15, 0.35, 0.6, 1.0]


def ensure_repo(spec):
    path = os.path.join(REPO_DIR, spec["dir"])
    if not os.path.isdir(path):
        os.makedirs(REPO_DIR, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", spec["url"], path], check=True)
    return path


def files_of(nodes):
    seen, out = set(), []
    for nid in nodes:
        f = os.path.basename(file_of(nid))
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out


def recall_at(files, gold, k):
    g = {os.path.basename(x) for x in gold}
    return len(set(files[:k]) & g) / len(g) if g else 0.0


def setup(spec):
    repo_path = ensure_repo(spec)
    g = build_graph(repo_path, spec["pkg"])
    g.to_json(os.path.join(OUT_DIR, f"{spec['name']}_graph.json.gz"))
    ids = [n for n, x in g.nodes.items() if x.type in ("function", "method")]
    emb = TfidfEmbedder()
    emb.fit(ids, [g.nodes[i].doc + "\n" + g.nodes[i].code for i in ids])
    r = GraphRetriever(g, emb)
    adj_calls = defaultdict(list)
    for s, d, t in g.edges:
        if t == "CALLS":
            adj_calls[s].append(d)
    return g, r, adj_calls


def multihop_gold(g, adj_calls, suffix, direction):
    """从真实 CALLS 边派生多跳查询的 gold 文件集。"""
    seeds = [nid for nid in g.nodes if nid.endswith(suffix)]
    if not seeds:
        return None
    seed = seeds[0]
    if direction == "callees":
        nbrs = adj_calls.get(seed, [])
    else:
        nbrs = [s for s, d, t in g.edges if t == "CALLS" and d == seed]
    gold = {file_of(x) for x in nbrs} - {file_of(seed)}
    return gold or None


def eval_repo(spec):
    g, r, adj_calls = setup(spec)
    direct_rows, mh_rows = [], []
    for q, gold in spec["direct"]:
        flat = files_of(r.flat_retrieve(q, k=10))
        graph = files_of(r.graph_retrieve(q))
        direct_rows.append({
            "query": q, "gold": sorted(os.path.basename(x) for x in gold),
            "flat_recall@5": recall_at(flat, gold, 5),
            "flat_recall@10": recall_at(flat, gold, 10),
            "graph_recall@5": recall_at(graph, gold, 5),
            "graph_recall@10": recall_at(graph, gold, 10),
        })
    mh_cases = []
    for q, suffix, direction in spec["multihop"]:
        gold = multihop_gold(g, adj_calls, suffix, direction)
        if not gold:
            continue
        flat = r.flat_retrieve(q, k=10)
        graph = r.graph_retrieve(q)
        f_files, g_files = files_of(flat), files_of(graph)
        f_ctx, f_tok = r.assemble_context(flat, budget_tokens=1500)
        g_ctx, g_tok = r.assemble_context(graph, budget_tokens=1500)
        mh_rows.append({
            "query": q, "seed": suffix,
            "gold": sorted(os.path.basename(x) for x in gold),
            "flat_recall@10": recall_at(f_files, gold, 10),
            "graph_recall@10": recall_at(g_files, gold, 10),
            "flat_tokens": f_tok, "graph_tokens": g_tok,
        })
        mh_cases.append((q, gold))

    # beta 消融：β=0 用纯 flat_retrieve 作干净对照，其余用图方法
    all_cases = [(q, gold) for q, gold in spec["direct"]] + mh_cases
    ablation = {}
    for beta in BETAS:
        recs = []
        for q, gold in all_cases:
            if beta == 0.0:
                got = files_of(r.flat_retrieve(q, k=10))
            else:
                got = files_of(r.graph_retrieve(q, beta=beta))
            recs.append(recall_at(got, gold, 10))
        ablation[str(beta)] = round(sum(recs) / len(recs), 4) if recs else 0.0
    return {
        "n_nodes": len(g.nodes), "n_edges": len(g.edges),
        "n_calls": len([e for e in g.edges if e[2] == "CALLS"]),
        "direct": direct_rows, "multihop": mh_rows, "ablation": ablation,
    }


def avg(rows, key):
    return sum(x[key] for x in rows) / len(rows) if rows else 0.0


def main():
    data = {}
    for spec in REPOS:
        print(f"[bench] {spec['name']} ...")
        data[spec["name"]] = eval_repo(spec)

    summary = {}
    for name, d in data.items():
        summary[name] = {
            "graph": d,
            "direct": {
                "flat_recall@5": avg(d["direct"], "flat_recall@5"),
                "flat_recall@10": avg(d["direct"], "flat_recall@10"),
                "graph_recall@5": avg(d["direct"], "graph_recall@5"),
                "graph_recall@10": avg(d["direct"], "graph_recall@10"),
            },
            "multihop": {
                "flat_recall@10": avg(d["multihop"], "flat_recall@10"),
                "graph_recall@10": avg(d["multihop"], "graph_recall@10"),
                "flat_tokens": avg(d["multihop"], "flat_tokens"),
                "graph_tokens": avg(d["multihop"], "graph_tokens"),
            },
        }
    with open(os.path.join(OUT_DIR, "benchmark.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    names = list(summary)
    GRAY, TEAL, AMBER = "#94A3B8", "#2DD4BF", "#F59E0B"

    # 图1：主结果 - 两仓库 direct/multihop recall@10
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, suite in zip(axes, ["direct", "multihop"]):
        flat = [summary[n][suite]["flat_recall@10"] for n in names]
        graph = [summary[n][suite]["graph_recall@10"] for n in names]
        x = list(range(len(names)))
        ax.bar([i - 0.18 for i in x], flat, 0.36, label="Flat", color=GRAY)
        ax.bar([i + 0.18 for i in x], graph, 0.36, label="Graph (ours)", color=TEAL)
        ax.set_xticks(x); ax.set_xticklabels(names)
        ax.set_ylim(0, 1.05); ax.set_ylabel("File recall@10")
        ax.set_title(f"{suite.capitalize()} queries"); ax.legend(fontsize=8)
        for i, (f, g) in enumerate(zip(flat, graph)):
            ax.text(i - 0.18, f + 0.02, f"{f:.2f}", ha="center", fontsize=8)
            ax.text(i + 0.18, g + 0.02, f"{g:.2f}", ha="center", fontsize=8)
    fig.suptitle("Graph-expanded retrieval across two repositories", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_retrieval_comparison.png"), dpi=150)

    # 图2：beta 消融
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for name in names:
        abl = summary[name]["graph"]["ablation"]
        xs = [float(b) for b in BETAS]
        ys = [abl[b] for b in map(str, BETAS)]
        ax.plot(xs, ys, marker="o", label=name, color=TEAL if name == names[0] else AMBER)
    ax.set_xlabel("beta (graph propagation weight)")
    ax.set_ylabel("Mean recall@10")
    ax.set_title("Ablation: mixing semantic + graph scores")
    ax.set_ylim(0, 1.05); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_ablation_beta.png"), dpi=150)

    # 图3：跨仓库泛化 - 提升幅度（graph - flat）
    fig, ax = plt.subplots(figsize=(7, 4.2))
    labels, deltas = [], []
    for name in names:
        for suite in ["direct", "multihop"]:
            labels.append(f"{name}\n{suite}")
            deltas.append(summary[name][suite]["graph_recall@10"] -
                          summary[name][suite]["flat_recall@10"])
    colors = [TEAL if d >= 0 else "#EF4444" for d in deltas]
    ax.bar(labels, deltas, color=colors)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Recall@10 gain (graph - flat)")
    ax.set_title("Generalization: absolute gain per repo/suite")
    for i, d in enumerate(deltas):
        ax.text(i, d + (0.01 if d >= 0 else -0.03), f"{d:+.2f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_generalization.png"), dpi=150)

    print(json.dumps({n: {"direct": summary[n]["direct"],
                          "multihop": summary[n]["multihop"],
                          "ablation": summary[n]["graph"]["ablation"]} for n in names}, indent=2))


if __name__ == "__main__":
    main()
