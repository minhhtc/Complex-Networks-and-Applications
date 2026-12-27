"""Macro, meso, and micro metric calculations."""

from __future__ import annotations

import logging
from typing import Dict, Tuple

import networkx as nx
import numpy as np
import pandas as pd


LOGGER = logging.getLogger(__name__)
SEED = 42


def fit_power_law(degrees: np.ndarray) -> Dict[str, float]:
    """Fit a simple log-log power-law estimate.

    Args:
        degrees: Observed degree values.

    Returns:
        Fit results containing exponent, intercept, and R-squared.
    """
    values, counts = np.unique(degrees[degrees > 0], return_counts=True)
    probabilities = counts / counts.sum()
    if len(values) < 2:
        return {"gamma": float("nan"), "intercept": float("nan"),
                "r_squared": float("nan")}
    log_k = np.log(values)
    log_p = np.log(probabilities)
    slope, intercept = np.polyfit(log_k, log_p, 1)
    predicted = slope * log_k + intercept
    residual = np.sum((log_p - predicted) ** 2)
    total = np.sum((log_p - log_p.mean()) ** 2)
    r_squared = 1.0 - residual / total if total > 0 else float("nan")
    return {
        "gamma": float(-slope),
        "intercept": float(intercept),
        "r_squared": float(r_squared),
    }


def calculate_macro_metrics(graph: nx.DiGraph) -> Dict[str, float]:
    """Calculate global network metrics.

    Args:
        graph: Thresholded directed graph.

    Returns:
        Dictionary of macro-level metrics.
    """
    node_count = graph.number_of_nodes()
    edge_count = graph.number_of_edges()
    undirected = graph.to_undirected()

    gwcc = (
        undirected.subgraph(max(nx.weakly_connected_components(graph), key=len))
        if graph.number_of_nodes() > 0
        else nx.Graph()
    )
    if gwcc.number_of_nodes() > 0:
        average_shortest_path = nx.average_shortest_path_length(gwcc)
        diameter = nx.diameter(gwcc)
    else:
        average_shortest_path = float("nan")
        diameter = 0

    try:
        communities = nx.community.louvain_communities(
            undirected,
            weight="weight",
            seed=SEED,
        )
        modularity = nx.community.modularity(
            undirected,
            communities,
            weight="weight",
        )
    except (nx.NetworkXError, ZeroDivisionError):
        communities = []
        modularity = float("nan")

    try:
        assortativity = nx.degree_assortativity_coefficient(graph)
    except (ValueError, ZeroDivisionError):
        assortativity = float("nan")

    degrees = np.array([degree for _, degree in graph.degree()])
    fit = fit_power_law(degrees)
    return {
        "node_count": float(node_count),
        "edge_count": float(edge_count),
        "network_density": nx.density(graph),
        "average_degree": edge_count / node_count if node_count else 0.0,
        "average_clustering_undirected": nx.average_clustering(undirected),
        "gwcc_node_count": float(gwcc.number_of_nodes()),
        "average_shortest_path_gwcc": float(average_shortest_path),
        "diameter_gwcc": float(diameter),
        "modularity": float(modularity),
        "community_count": float(len(communities)),
        "assortativity": float(assortativity),
        "power_law_gamma": fit["gamma"],
        "power_law_intercept": fit["intercept"],
        "power_law_r_squared": fit["r_squared"],
    }


def calculate_micro_metrics(graph: nx.DiGraph) -> pd.DataFrame:
    """Calculate node centrality and neighborhood metrics.

    Args:
        graph: Thresholded directed graph.

    Returns:
        DataFrame containing node-level metrics.
    """
    if graph.number_of_nodes() == 0:
        return pd.DataFrame(
            columns=[
                "ip", "in_degree", "out_degree", "total_degree",
                "weighted_in_degree", "weighted_out_degree",
                "weighted_total_degree",
                "in_degree_centrality", "out_degree_centrality",
                "betweenness", "closeness", "pagerank",
                "local_clustering", "average_neighbor_degree",
                "community",
            ]
        )

    LOGGER.info("Calculating betweenness centrality")
    betweenness = nx.betweenness_centrality(
        graph,
        weight=None,
        normalized=True,
    )
    LOGGER.info("Calculating directed closeness centrality")
    closeness = nx.closeness_centrality(graph)
    LOGGER.info("Calculating weighted PageRank")
    pagerank = nx.pagerank(graph, alpha=0.85, weight="weight", max_iter=500)
    undirected = graph.to_undirected()
    local_clustering = nx.clustering(undirected)
    average_neighbor_degree = nx.average_neighbor_degree(graph)

    undirected_unweighted = undirected.copy()
    for _, _, data in undirected_unweighted.edges(data=True):
        data.pop("weight", None)
    communities = nx.community.louvain_communities(
        undirected_unweighted,
        weight=None,
        seed=SEED,
    )
    community_map = {
        node: community_id
        for community_id, members in enumerate(communities)
        for node in members
    }

    node_count = graph.number_of_nodes()
    rows = []
    for node in graph.nodes():
        in_degree = graph.in_degree(node)
        out_degree = graph.out_degree(node)
        weighted_in_degree = graph.in_degree(node, weight="weight")
        weighted_out_degree = graph.out_degree(node, weight="weight")
        rows.append(
            {
                "ip": node,
                "in_degree": in_degree,
                "out_degree": out_degree,
                "total_degree": in_degree + out_degree,
                "weighted_in_degree": weighted_in_degree,
                "weighted_out_degree": weighted_out_degree,
                "weighted_total_degree":
                    weighted_in_degree + weighted_out_degree,
                "in_degree_centrality":
                    in_degree / (node_count - 1) if node_count > 1 else 0,
                "out_degree_centrality":
                    out_degree / (node_count - 1) if node_count > 1 else 0,
                "betweenness": betweenness[node],
                "closeness": closeness[node],
                "pagerank": pagerank[node],
                "local_clustering": local_clustering[node],
                "average_neighbor_degree": average_neighbor_degree[node],
                "community": community_map.get(node, -1),
            }
        )
    return pd.DataFrame(rows)


def calculate_metrics(
    graph: nx.DiGraph,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """Calculate all macro and node-level metrics.

    Args:
        graph: Thresholded directed graph.

    Returns:
        A macro-metrics dictionary and node-metrics DataFrame.
    """
    LOGGER.info("Calculating macro-level metrics")
    macro = calculate_macro_metrics(graph)
    LOGGER.info("Calculating micro/meso-level metrics")
    micro = calculate_micro_metrics(graph)
    return macro, micro
