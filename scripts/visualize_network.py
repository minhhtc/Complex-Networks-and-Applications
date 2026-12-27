"""Create a full directed-network diagram from UNSW-NB15 flow data."""

from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from unsw_network_analysis import data_loader, graph_builder


LOGGER = logging.getLogger("unsw_network_visualization")
SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Draw the complete directed UNSW-NB15 IP network."
    )
    parser.add_argument(
        "--data_path",
        default=str(PROJECT_ROOT / "data" / "raw" / "UNSW-NB15_1.csv"),
        help="Path to the header-less UNSW-NB15 CSV file.",
    )
    parser.add_argument(
        "--features_path",
        default=str(PROJECT_ROOT / "data" / "raw" / "NUSW-NB15_features.csv"),
        help="Path to the UNSW-NB15 feature-name CSV file.",
    )
    parser.add_argument(
        "--min_weight",
        type=int,
        default=2,
        help="Minimum flow count required to retain an edge.",
    )
    parser.add_argument(
        "--output_dir",
        default=str(PROJECT_ROOT / "output" / "figures"),
        help="Directory for the PNG and PDF figures.",
    )
    args = parser.parse_args()
    if args.min_weight < 1:
        parser.error("--min_weight must be at least 1")
    return args


def detect_communities(graph: nx.DiGraph) -> Dict[str, int]:
    """Detect reproducible communities on the unweighted projection.

    Args:
        graph: Directed IP communication graph.

    Returns:
        A mapping from IP address to community index.
    """
    undirected = graph.to_undirected()
    for _, _, attributes in undirected.edges(data=True):
        attributes.pop("weight", None)
    communities = nx.community.louvain_communities(
        undirected,
        weight=None,
        seed=SEED,
    )
    return {
        node: community_id
        for community_id, members in enumerate(communities)
        for node in members
    }


def draw_network(graph: nx.DiGraph, output_dir: Path) -> Tuple[Path, Path]:
    """Draw and save a full-network diagram as PNG and PDF.

    Node color represents Louvain community, node size is proportional to
    weighted PageRank, arrow direction represents traffic direction, and edge
    width is linearly scaled to flow count with a visible minimum width.

    Args:
        graph: Directed weighted IP communication graph.
        output_dir: Destination directory for the figures.

    Returns:
        Paths to the generated PNG and PDF files.

    Raises:
        ValueError: If the graph has no nodes or edges.
    """
    if graph.number_of_nodes() == 0 or graph.number_of_edges() == 0:
        raise ValueError(
            "The graph is empty; lower --min_weight or check the input data."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    community_by_node = detect_communities(graph)
    community_ids = sorted(set(community_by_node.values()))
    palette = plt.get_cmap("tab10")
    community_colors = {
        community_id: palette(index % 10)
        for index, community_id in enumerate(community_ids)
    }
    node_colors = [
        community_colors[community_by_node[node]] for node in graph.nodes()
    ]
    pagerank = nx.pagerank(graph, alpha=0.85, weight="weight")
    node_size_scale = 4000
    node_sizes = [
        node_size_scale * pagerank[node] for node in graph.nodes()
    ]
    maximum_weight = max(
        data["weight"] for _, _, data in graph.edges(data=True)
    )
    edge_width_range = 2.75
    minimum_edge_width = 0.25
    edge_widths = [
        minimum_edge_width
        + edge_width_range * data["weight"] / maximum_weight
        for _, _, data in graph.edges(data=True)
    ]
    components = sorted(
        nx.weakly_connected_components(graph),
        key=len,
        reverse=True,
    )
    columns = math.ceil(math.sqrt(len(components)))
    rows = math.ceil(len(components) / columns)
    positions = {}
    for component_index, component_nodes in enumerate(components):
        row = component_index // columns
        column = component_index % columns
        center = (
            (column - (columns - 1) / 2) * 3.8,
            ((rows - 1) / 2 - row) * 3.3,
        )
        component_graph = graph.subgraph(component_nodes)
        component_positions = nx.spring_layout(
            component_graph,
            k=0.5,
            seed=SEED,
            weight=None,
            iterations=250,
            center=(0.0, 0.0),
            scale=1.25,
        )
        positions.update(
            {
                node: (point[0] + center[0], point[1] + center[1])
                for node, point in component_positions.items()
            }
        )

    label_candidates = sorted(
        graph.nodes(),
        key=lambda node: pagerank[node],
        reverse=True,
    )
    label_nodes = []
    for node in label_candidates:
        if all(
            np.linalg.norm(np.asarray(positions[node]) - positions[other]) >= 0.55
            for other in label_nodes
        ):
            label_nodes.append(node)
        if len(label_nodes) == 8:
            break

    fig, ax = plt.subplots(figsize=(16, 9))
    nx.draw_networkx_edges(
        graph,
        positions,
        width=edge_widths,
        edge_color="#687386",
        alpha=0.4,
        arrows=True,
        arrowstyle="-|>",
        arrowsize=10,
        connectionstyle="arc3,rad=0.08",
        min_source_margin=5,
        min_target_margin=8,
        ax=ax,
    )
    nx.draw_networkx_nodes(
        graph,
        positions,
        node_size=node_sizes,
        node_color=node_colors,
        edgecolors="white",
        linewidths=0.7,
        alpha=0.95,
        ax=ax,
    )
    nx.draw_networkx_labels(
        graph,
        positions,
        labels={node: node for node in label_nodes},
        font_size=8,
        font_color="#18212f",
        bbox={
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.72,
            "pad": 1.2,
        },
        ax=ax,
    )

    community_handles: List[Patch] = [
        Patch(
            facecolor=community_colors[community_id],
            edgecolor="none",
            label=f"Community {community_id + 1}",
        )
        for community_id in community_ids
    ]
    pagerank_examples = sorted(
        {min(pagerank.values()), max(pagerank.values())}
    )
    pagerank_handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markerfacecolor="#8b96a8",
            markeredgecolor="white",
            markersize=math.sqrt(node_size_scale * score),
            label=f"PageRank {score:.3f}",
        )
        for score in pagerank_examples
    ]
    ax.legend(
        handles=community_handles + pagerank_handles,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        frameon=False,
        title="Node color and size",
    )
    ax.set_title(
        "UNSW-NB15 Directed IP Network\n"
        f"{graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges; "
        "arrow = direction, edge width = flow count (linear scale); "
        "labels = separated high-PageRank nodes",
        fontsize=15,
        pad=18,
    )
    ax.axis("off")
    fig.subplots_adjust(right=0.82, top=0.91)

    png_path = output_dir / "network_structure_map.png"
    pdf_path = output_dir / "network_structure_map.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def main() -> None:
    """Load data, build the graph, and export its structural diagram."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    LOGGER.info("Loading and aggregating flow records")
    flows = data_loader.load_unsw_data(
        args.data_path,
        args.features_path,
    )
    LOGGER.info("Building graph with min_weight=%d", args.min_weight)
    graph = graph_builder.build_directed_graph(
        flows,
        min_weight=args.min_weight,
    )
    png_path, pdf_path = draw_network(graph, Path(args.output_dir))
    LOGGER.info("Saved PNG diagram: %s", png_path.resolve())
    LOGGER.info("Saved PDF diagram: %s", pdf_path.resolve())


if __name__ == "__main__":
    main()
