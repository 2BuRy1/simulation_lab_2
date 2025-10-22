# Re-run: draw both graphs (System 1 and System 2 H2) with colored edges and legends.
# Keep code compact and robust.

import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D
from pathlib import Path



def ensure_outdir():
    # сохраняем файлы в папку "results" рядом со скриптом
    out = Path("results")
    out.mkdir(parents=True, exist_ok=True)
    return out

def draw_graph(G, pos, node_labels, edge_groups, title, fname_base, with_edge_labels=False):
    plt.figure(figsize=(13, 10))
    ax = plt.gca()
    ax.set_title(title, pad=16)
    nx.draw_networkx_nodes(G, pos, node_color="#ffffff", edgecolors="#222", linewidths=1.2, node_size=1850)
    nx.draw_networkx_labels(G, pos, labels=node_labels, font_size=9)
    # edges
    for name, elist, style, lbl in edge_groups:
        if not elist:
            continue
        nx.draw_networkx_edges(
            G, pos, edgelist=elist, arrows=True,
            edge_color=style.get("edge_color", "#555"),
            width=style.get("width", 2.0),
            alpha=style.get("alpha", 0.9),
            arrowsize=style.get("arrowsize", 14),
            connectionstyle=style.get("connectionstyle", "arc3,rad=0.15"),
        )
    if with_edge_labels:
        edge_labels = {}
        for name, elist, style, lbl in edge_groups:
            for u, v in elist:
                edge_labels[(u, v)] = lbl
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=7, label_pos=0.5)
    legend_elems = [Line2D([0], [0], color=style.get("edge_color", "#555"), lw=3.0, label=lbl)
                    for name, elist, style, lbl in edge_groups]
    ax.legend(handles=legend_elems, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.03))
    ax.axis("off")
    plt.tight_layout()
    out = ensure_outdir()
    png = out / f"{fname_base}.png"
    svg = out / f"{fname_base}.svg"
    plt.savefig(png, dpi=240, bbox_inches="tight")
    plt.savefig(svg, bbox_inches="tight")
    plt.show()
    return str(png), str(svg)


# ----- System 1 -----
def system1():
    states = {
        "S0": "S0 (0/0/0/0)",
        "S1": "S1 (1/0/0/0)",
        "S2": "S2 (1/1/0/0)",
        "S3": "S3 (1/2/0/0)",
        "S4": "S4 (0/0/1/0)",
        "S5": "S5 (0/0/1/1)",
        "S6": "S6 (1/0/1/0)",
        "S7": "S7 (1/1/1/0)",
        "S8": "S8 (1/2/1/0)",
        "S9": "S9 (1/0/1/1)",
        "S10": "S10 (1/1/1/1)",
        "S11": "S11 (1/2/1/1)",
    }
    G = nx.DiGraph()
    G.add_nodes_from(states.keys())
    lam1 = [("S0", "S1"), ("S1", "S2"), ("S2", "S3"),
            ("S4", "S6"), ("S6", "S7"), ("S7", "S8"),
            ("S5", "S9"), ("S9", "S10"), ("S10", "S11")]
    lam2 = [("S0", "S4"), ("S1", "S6"), ("S2", "S7"), ("S3", "S8"),
            ("S4", "S5"), ("S6", "S9"), ("S7", "S10"), ("S8", "S11")]
    mu_p1 = [("S1", "S0"), ("S2", "S1"), ("S3", "S2"),
             ("S6", "S4"), ("S7", "S6"), ("S8", "S7"),
             ("S9", "S5"), ("S10", "S9"), ("S11", "S10")]
    mu_p2 = [("S4", "S0"), ("S5", "S4"),
             ("S6", "S1"), ("S7", "S2"), ("S8", "S3"),
             ("S9", "S6"), ("S10", "S7"), ("S11", "S8")]
    for e in lam1 + lam2 + mu_p1 + mu_p2:
        G.add_edge(*e)
    pos = nx.kamada_kawai_layout(G, weight=None)
    edge_groups = [
        ("lambda1", lam1,
         dict(edge_color="#2ca02c", width=2.6, alpha=0.95, arrowsize=14, connectionstyle="arc3,rad=0.18"), "lambda1"),
        ("lambda2", lam2,
         dict(edge_color="#ff7f0e", width=2.6, alpha=0.95, arrowsize=14, connectionstyle="arc3,rad=-0.18"), "lambda2"),
        ("mu_p1", mu_p1,
         dict(edge_color="#1f77b4", width=2.1, alpha=0.8, arrowsize=12, connectionstyle="arc3,rad=0.26"), "mu (P1)"),
        ("mu_p2", mu_p2,
         dict(edge_color="#9467bd", width=2.1, alpha=0.8, arrowsize=12, connectionstyle="arc3,rad=-0.26"), "mu (P2)"),
    ]
    return draw_graph(G, pos, states, edge_groups,
                      "State Graph — System 1 (P=2, EN=2/1)",
                      "system1_state_graph",
                      with_edge_labels=True)


# ----- System 2 (H2, 45 states) -----
def system2_h2():
    # Build 45 states
    pairs1 = [(0, 0)] + [(f, q) for f in (1, 2) for q in (0, 1, 2, 3)]
    pairs2 = [(0, 0)] + [(1, 0), (2, 0), (1, 1), (2, 1)]
    states_list = []
    for f1, q1 in pairs1:
        for f2, q2 in pairs2:
            if q1 > 0 and f1 == 0:
                continue
            if q2 > 0 and f2 == 0:
                continue
            states_list.append((f1, q1, f2, q2))

    def order_key(s):
        f1, q1, f2, q2 = s
        grp2 = {(0, 0): 0, (1, 0): 1, (2, 0): 2, (1, 1): 3, (2, 1): 4}[(f2, q2)]
        return (grp2, q1, 0 if f1 == 1 else (1 if f1 == 2 else -1))

    states_list = sorted(states_list, key=order_key)
    assert len(states_list) == 45
    names = [f"S{i}" for i in range(len(states_list))]
    name_by_state = {s: n for n, s in zip(names, states_list)}
    label_by_name = {n: n for n in names}

    G = nx.DiGraph()
    G.add_nodes_from(names)

    # Transition builders (labels kept internally but we group edges by type for color/legend)
    def arrival_P1(s):
        f1, q1, f2, q2 = s
        if q1 == 3: return []
        if f1 == 0:
            return [((1, 0, f2, q2), "lambda1"), ((2, 0, f2, q2), "lambda1")]
        else:
            return [((f1, q1 + 1, f2, q2), "lambda1")]

    def arrival_P2(s):
        f1, q1, f2, q2 = s
        if q2 == 1: return []
        if f2 == 0:
            return [((f1, q1, 1, 0), "lambda2"), ((f1, q1, 2, 0), "lambda2")]
        else:
            return [((f1, q1, f2, 1), "lambda2")]

    def service_P1(s):
        f1, q1, f2, q2 = s
        if f1 == 0: return []
        if q1 == 0:
            return [((0, 0, f2, q2), "mu_p1")]
        else:
            return [((1, q1 - 1, f2, q2), "mu_p1"), ((2, q1 - 1, f2, q2), "mu_p1")]

    def service_P2(s):
        f1, q1, f2, q2 = s
        if f2 == 0: return []
        if q2 == 0:
            return [((f1, q1, 0, 0), "mu_p2")]
        else:
            return [((f1, q1, 1, 0), "mu_p2"), ((f1, q1, 2, 0), "mu_p2")]

    edges_l1, edges_l2, edges_mu1, edges_mu2 = [], [], [], []
    for s in states_list:
        for t, lbl in arrival_P1(s):
            edges_l1.append((name_by_state[s], name_by_state[t]))
        for t, lbl in arrival_P2(s):
            edges_l2.append((name_by_state[s], name_by_state[t]))
        for t, lbl in service_P1(s):
            edges_mu1.append((name_by_state[s], name_by_state[t]))
        for t, lbl in service_P2(s):
            edges_mu2.append((name_by_state[s], name_by_state[t]))

    for (u, v) in edges_l1 + edges_l2 + edges_mu1 + edges_mu2:
        G.add_edge(u, v)

    pos = nx.kamada_kawai_layout(G, weight=None)
    edge_groups = [
        ("lambda1", edges_l1,
         dict(edge_color="#2ca02c", width=2.2, alpha=0.95, arrowsize=11, connectionstyle="arc3,rad=0.14"), "lambda1"),
        ("lambda2", edges_l2,
         dict(edge_color="#ff7f0e", width=2.2, alpha=0.95, arrowsize=11, connectionstyle="arc3,rad=-0.14"), "lambda2"),
        ("mu_p1", edges_mu1,
         dict(edge_color="#1f77b4", width=1.9, alpha=0.8, arrowsize=10, connectionstyle="arc3,rad=0.22"), "mu (P1)"),
        ("mu_p2", edges_mu2,
         dict(edge_color="#9467bd", width=1.9, alpha=0.8, arrowsize=10, connectionstyle="arc3,rad=-0.22"), "mu (P2)"),
    ]
    return draw_graph(G, pos, label_by_name, edge_groups,
                      "State Graph — System 2 (H2 with phases, 45 states)",
                      "system2_state_graph",
                      with_edge_labels=False)


# Run both
p1 = system1()
p2 = system2_h2()
p1, p2