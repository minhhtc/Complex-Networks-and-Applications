"""Publication-ready network visualizations."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns


LOGGER = logging.getLogger(__name__)
SEED = 42


def _save_figure(fig: plt.Figure, output_dir: Path, basename: str) -> None:
    """Save a Matplotlib figure in PNG and PDF formats."""
    fig.tight_layout()
    fig.savefig(output_dir / f"{basename}.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / f"{basename}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_degree_distribution(
    graph: nx.DiGraph,
    output_dir: Path,
) -> None:
    """Plot log-log degree distributions."""
    degree_types = {
        "In-degree": np.array([value for _, value in graph.in_degree()]),
        "Out-degree": np.array([value for _, value in graph.out_degree()]),
        "Total degree": np.array([value for _, value in graph.degree()]),
    }
    fig, ax = plt.subplots(figsize=(8, 6))
    for label, degrees in degree_types.items():
        values, counts = np.unique(degrees[degrees > 0], return_counts=True)
        if len(values):
            ax.loglog(
                values,
                counts / counts.sum(),
                marker="o",
                linestyle="none",
                markersize=4,
                label=label,
            )
    ax.set_xlabel("Degree k")
    ax.set_ylabel("P(k)")
    ax.set_title("UNSW-NB15 Degree Distribution")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    _save_figure(fig, output_dir, "degree_distribution_loglog")


def plot_hubs(
    node_metrics: pd.DataFrame,
    output_dir: Path,
    top_k: int = 10,
) -> None:
    """Plot top in-degree and out-degree IP addresses."""
    top_in = node_metrics.nlargest(top_k, "in_degree").sort_values(
        "in_degree", ascending=True
    )
    top_out = node_metrics.nlargest(top_k, "out_degree").sort_values(
        "out_degree", ascending=True
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].barh(top_in["ip"], top_in["in_degree"], color="#4C78A8")
    axes[0].set_title("Top In-Degree Nodes")
    axes[0].set_xlabel("In-degree")
    axes[1].barh(top_out["ip"], top_out["out_degree"], color="#F58518")
    axes[1].set_title("Top Out-Degree Nodes")
    axes[1].set_xlabel("Out-degree")
    for axis in axes:
        axis.tick_params(axis="y", labelsize=7)
    _save_figure(fig, output_dir, "hubs_in_out_degree")


def plot_centrality_heatmap(
    node_metrics: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Plot centrality Pearson correlation heatmap."""
    columns = [
        "in_degree",
        "out_degree",
        "betweenness",
        "closeness",
        "pagerank",
    ]
    available = [column for column in columns if column in node_metrics]
    correlation = node_metrics[available].corr(method="pearson")
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="vlag",
        vmin=-1,
        vmax=1,
        square=True,
        ax=ax,
    )
    ax.set_title("Centrality Metric Correlations")
    _save_figure(fig, output_dir, "centrality_correlation_heatmap")


def plot_subgraph(
    graph: nx.DiGraph,
    node_metrics: pd.DataFrame,
    output_dir: Path,
    top_k: int = 40,
) -> None:
    """Visualize the primary connections among top-ranked core nodes."""
    if graph.number_of_nodes() == 0:
        LOGGER.warning("Cannot plot subgraph: graph is empty")
        return
    core_ips = (
        node_metrics.sort_values(
            ["pagerank", "betweenness"],
            ascending=False,
        )["ip"]
        .head(top_k)
        .tolist()
    )
    core_set = set(core_ips)
    neighbors = set(core_ips)
    for node in core_ips:
        neighbors.update(graph.predecessors(node))
        neighbors.update(graph.successors(node))
        if len(neighbors) >= top_k * 3:
            break
    subgraph = graph.subgraph(neighbors).copy()

    for node in subgraph.nodes:
        subgraph.nodes[node]["core"] = node in core_set
    pos = nx.spring_layout(subgraph, seed=SEED, k=0.25)
    node_colors = [
        "#E45756" if subgraph.nodes[node]["core"] else "#72B7B2"
        for node in subgraph.nodes
    ]
    edge_weights = [
        max(0.2, np.log1p(data["weight"])) for *_, data in subgraph.edges(data=True)
    ]
    fig, ax = plt.subplots(figsize=(12, 9))
    nx.draw_networkx_nodes(
        subgraph,
        pos,
        node_size=[120 if node in core_set else 35 for node in subgraph.nodes],
        node_color=node_colors,
        alpha=0.85,
        ax=ax,
    )
    nx.draw_networkx_edges(
        subgraph,
        pos,
        width=edge_weights,
        alpha=0.25,
        arrows=True,
        arrowsize=5,
        ax=ax,
    )
    labels = {node: node for node in core_ips if node in subgraph}
    nx.draw_networkx_labels(subgraph, pos, labels=labels, font_size=6, ax=ax)
    ax.set_title("Top-K Core IP Subgraph")
    ax.axis("off")
    _save_figure(fig, output_dir, "subgraph_topology")


def create_all_figures(
    graph: nx.DiGraph,
    node_metrics: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    """Create all publication-ready figures."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Creating degree-distribution plot")
    plot_degree_distribution(graph, output_dir)
    LOGGER.info("Creating hub plots")
    plot_hubs(node_metrics, output_dir)
    LOGGER.info("Creating centrality correlation heatmap")
    plot_centrality_heatmap(node_metrics, output_dir)
    LOGGER.info("Creating subgraph topology plot")
    plot_subgraph(graph, node_metrics, output_dir)
