"""Executable pipeline for UNSW-NB15 complex network analysis."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from unsw_network_analysis import (
    data_loader,
    graph_builder,
    metrics_calculator,
    visualizer,
)


LOGGER = logging.getLogger("unsw_pipeline")
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Build and analyze a complex UNSW-NB15 IP network"
    )
    parser.add_argument(
        "--data_path",
        default=str(PROJECT_ROOT / "data" / "raw" / "UNSW-NB15_1.csv"),
        help="Header-less UNSW-NB15 CSV path",
    )
    parser.add_argument(
        "--features_path",
        default=str(PROJECT_ROOT / "data" / "raw" / "NUSW-NB15_features.csv"),
        help="UNSW-NB15 feature-name CSV path",
    )
    parser.add_argument(
        "--min_weight",
        type=int,
        default=2,
        help="Minimum aggregated flow count retained as an edge",
    )
    parser.add_argument(
        "--output_dir",
        default=str(PROJECT_ROOT / "output"),
        help="Base directory for tables and figures",
    )
    return parser.parse_args()


def configure_logging() -> None:
    """Configure pipeline logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def main() -> None:
    """Run the complete network-analysis pipeline."""
    configure_logging()
    args = parse_args()
    output_dir = Path(args.output_dir)
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Stage 1/4: loading and aggregating flows")
    flows = data_loader.load_unsw_data(
        args.data_path,
        args.features_path,
    )

    LOGGER.info("Stage 2/4: constructing thresholded graph")
    graph = graph_builder.build_directed_graph(
        flows,
        min_weight=args.min_weight,
    )

    LOGGER.info("Stage 3/4: calculating metrics")
    macro_metrics, node_metrics = metrics_calculator.calculate_metrics(graph)

    macro_df = pd.DataFrame(
        [{"metric": name, "value": value}
         for name, value in macro_metrics.items()]
    )
    macro_df.to_csv(tables_dir / "macro_metrics_summary.csv", index=False)
    with (tables_dir / "macro_metrics_summary.json").open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(macro_metrics, handle, indent=2)

    top_nodes = node_metrics.sort_values(
        ["pagerank", "betweenness"],
        ascending=False,
    ).head(20)
    top_nodes.to_csv(tables_dir / "top_20_nodes_centrality.csv", index=False)

    communities = node_metrics[["ip", "community"]].rename(
        columns={"ip": "ip_address", "community": "community_id"}
    )
    communities.to_csv(
        tables_dir / "community_clusters.csv",
        index=False,
    )

    LOGGER.info("Stage 4/4: creating visualizations")
    visualizer.create_all_figures(graph, node_metrics, figures_dir)

    LOGGER.info("Pipeline complete")
    LOGGER.info("Output directory: %s", output_dir.resolve())


if __name__ == "__main__":
    main()
