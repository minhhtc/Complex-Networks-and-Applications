"""Directed weighted graph construction for UNSW-NB15 flows."""

from __future__ import annotations

import logging

import networkx as nx
import pandas as pd


LOGGER = logging.getLogger(__name__)


def build_directed_graph(
    flows: pd.DataFrame,
    min_weight: int = 2,
) -> nx.DiGraph:
    """Build a thresholded directed weighted graph.

    Args:
        flows: Aggregated directed flow table.
        min_weight: Minimum edge flow count to retain.

    Returns:
        A directed graph with weighted IP-to-IP edges.
    """
    required = {"srcip", "dstip", "flow_count"}
    missing = required.difference(flows.columns)
    if missing:
        raise ValueError(f"Missing flow columns: {sorted(missing)}")

    filtered = flows[flows["flow_count"] >= min_weight].copy()
    graph = nx.DiGraph()
    for row in filtered.itertuples(index=False):
        graph.add_edge(
            str(row.srcip),
            str(row.dstip),
            weight=int(row.flow_count),
            flow_count=int(row.flow_count),
            total_bytes=int(row.total_bytes),
            total_packets=int(row.total_packets),
            proto=str(row.proto),
        )
    LOGGER.info(
        "Built graph with %d nodes and %d edges (min_weight=%d)",
        graph.number_of_nodes(),
        graph.number_of_edges(),
        min_weight,
    )
    return graph
