import argparse
import os

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import breadth_first_order
from sklearn.metrics import roc_auc_score
import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import negative_sampling


def load_graph(path, n_nodes):
    df = pd.read_csv(path, sep=r"\s+", header=None, names=["u", "v"], dtype=np.int64)
    ids, inv = np.unique(np.r_[df.u.values, df.v.values], return_inverse=True)
    u, v = inv[:len(df)], inv[len(df):]
    n = len(ids)
    A = sp.coo_matrix((np.ones(len(u)), (u, v)), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.int8)
    A.setdiag(0)
    A.eliminate_zeros()
    print(f"Graf complet: {n:,} noduri, {A.nnz // 2:,} muchii")
    start = int(np.asarray(A.sum(1)).ravel().argmax())
    idx = np.sort(breadth_first_order(A, start, directed=False, return_predecessors=False)[:n_nodes])
    return nx.from_scipy_sparse_array(A[idx][:, idx])


def node_features(G):
    deg = np.array([d for _, d in G.degree()], dtype=float)
    clust = nx.clustering(G)
    core = nx.core_number(G)
    X = np.stack([np.log1p(deg),
                  [clust[i] for i in G.nodes()],
                  np.log1p([core[i] for i in G.nodes()])], axis=1)
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    return torch.tensor(X, dtype=torch.float)


class GraphSAGE(torch.nn.Module):
    def __init__(self, in_dim, hidden=64, out=32):
        super().__init__()
        self.conv1 = SAGEConv(in_dim, hidden)
        self.conv2 = SAGEConv(hidden, out)

    def forward(self, x, edge_index):
        h = F.dropout(F.relu(self.conv1(x, edge_index)), p=0.3, training=self.training)
        return self.conv2(h, edge_index)

    @staticmethod
    def decode(z, pairs):
        return (z[pairs[0]] * z[pairs[1]]).sum(-1)


def make_pairs(pos, n, edge_set, rng):
    neg = []
    while len(neg) < len(pos):
        a, b = sorted(rng.integers(n, size=2))
        if a != b and a * n + b not in edge_set:
            neg.append((a, b))
    pairs = np.vstack([pos, neg])
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return torch.tensor(pairs.T, dtype=torch.long), y


@torch.no_grad()
def score(model, x, mp, pairs):
    model.eval()
    return torch.sigmoid(model.decode(model(x, mp), pairs)).numpy()


def train(x, train_e, mp, val, test, seed, epochs=200, patience=20):
    torch.manual_seed(seed)
    model = GraphSAGE(x.size(1))
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    pos = torch.tensor(train_e.T, dtype=torch.long)
    best, state, bad = -1, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        z = model(x, mp)
        neg = negative_sampling(mp, num_nodes=x.size(0), num_neg_samples=pos.size(1))
        logits = model.decode(z, torch.cat([pos, neg], 1))
        y = torch.cat([torch.ones(pos.size(1)), torch.zeros(neg.size(1))])
        F.binary_cross_entropy_with_logits(logits, y).backward()
        opt.step()
        auc = roc_auc_score(val[1], score(model, x, mp, val[0]))
        if auc > best:
            best, bad, state = auc, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    return roc_auc_score(test[1], score(model, x, mp, test[0])), epoch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/facebook_combined.txt")
    ap.add_argument("--nodes", type=int, default=20000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--results", default="results_s2")
    args = ap.parse_args()
    rng = np.random.default_rng(42)
    os.makedirs(args.results, exist_ok=True)

    G = load_graph(args.data, args.nodes)
    n = G.number_of_nodes()
    edges = np.array([(min(a, b), max(a, b)) for a, b in G.edges()], dtype=np.int64)

    comms = nx.community.louvain_communities(G, seed=42)
    comm = np.zeros(n, dtype=int)
    for c, nodes in enumerate(comms):
        comm[list(nodes)] = c
    stats = {"Noduri": n, "Muchii": len(edges), "Comunitati": len(comms),
             "Muchii_inter_%": round(100 * float(np.mean(comm[edges[:, 0]] != comm[edges[:, 1]])), 2),
             "Modularitate": round(nx.community.modularity(G, comms), 4)}
    print(stats)
    pd.DataFrame([stats]).to_csv(os.path.join(args.results, "statistici_date.csv"), index=False)

    x = node_features(G)
    perm = rng.permutation(len(edges))
    n_val, n_test = int(0.05 * len(edges)), int(0.10 * len(edges))
    val_e, test_e, train_e = edges[perm[:n_val]], edges[perm[n_val:n_val + n_test]], edges[perm[n_val + n_test:]]
    edge_set = set((edges[:, 0] * n + edges[:, 1]).tolist())
    val, test = make_pairs(val_e, n, edge_set, rng), make_pairs(test_e, n, edge_set, rng)
    t = torch.tensor(train_e.T, dtype=torch.long)
    mp = torch.cat([t, t.flip(0)], 1)

    rows = []
    for s in range(args.seeds):
        auc, ep = train(x, train_e, mp, val, test, seed=s)
        print(f"GraphSAGE seed={s}  AUC={auc:.4f}  ({ep} epoci)")
        rows.append({"Seed": s, "AUC": auc, "Epoci": ep})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.results, "rezultate_s2.csv"), index=False)
    print(f"\nAUC test: {df.AUC.mean():.4f} ± {df.AUC.std():.4f}")


if __name__ == "__main__":
    main()
