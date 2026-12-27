"""Data loading and cleaning utilities for the UNSW-NB15 dataset."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import List

import pandas as pd


LOGGER = logging.getLogger(__name__)


def parse_feature_names(features_path: str | Path) -> List[str]:
    """Load and normalize the 49 feature names.

    Args:
        features_path: Path to NUSW-NB15_features.csv.

    Returns:
        A list of normalized feature names.

    Raises:
        ValueError: If fewer than 49 valid feature names are found.
    """
    features_df = pd.read_csv(features_path, encoding="ISO-8859-1")
    raw_names = features_df.iloc[:, 1].astype(str)
    feature_names = [
        re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
        for name in raw_names
    ]
    if len(feature_names) != 49:
        raise ValueError(
            f"Expected 49 feature names, found {len(feature_names)} "
            f"in {features_path}"
        )
    LOGGER.info("Parsed %d feature names", len(feature_names))
    return feature_names


def clean_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    """Clean and optimize one data chunk.

    Args:
        chunk: A raw chunk of UNSW-NB15 records.

    Returns:
        A cleaned chunk containing only required model columns.
    """
    required = [
        "srcip",
        "sport",
        "dstip",
        "dsport",
        "proto",
        "sbytes",
        "dbytes",
        "spkts",
        "dpkts",
    ]
    missing = [column for column in required if column not in chunk.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    result = chunk[required].copy()
    result["srcip"] = result["srcip"].astype("string").str.strip()
    result["dstip"] = result["dstip"].astype("string").str.strip()
    result["proto"] = result["proto"].astype("string").str.strip().str.lower()
    for column in ("sport", "dsport", "sbytes", "dbytes", "spkts", "dpkts"):
        result[column] = pd.to_numeric(result[column], errors="coerce")
    result["sbytes"] = result["sbytes"].fillna(0).astype("uint64")
    result["dbytes"] = result["dbytes"].fillna(0).astype("uint64")
    result["spkts"] = result["spkts"].fillna(0).astype("uint32")
    result["dpkts"] = result["dpkts"].fillna(0).astype("uint32")

    result = result.dropna(subset=["srcip", "dstip"])
    result = result[
        (result["srcip"] != "") & (result["dstip"] != "")
        & (result["srcip"] != result["dstip"])
    ]
    return result


def load_unsw_data(
    data_path: str | Path,
    features_path: str | Path,
    chunksize: int = 250_000,
) -> pd.DataFrame:
    """Load a header-less UNSW-NB15 CSV and aggregate directed flows.

    Args:
        data_path: Path to UNSW-NB15_1.csv.
        features_path: Path to NUSW-NB15_features.csv.
        chunksize: Number of rows processed in each chunk.

    Returns:
        Aggregated DataFrame with one row per directed IP pair.

    Raises:
        FileNotFoundError: If either input file is missing.
    """
    data_path = Path(data_path)
    features_path = Path(features_path)
    if not data_path.exists():
        raise FileNotFoundError(data_path)
    if not features_path.exists():
        raise FileNotFoundError(features_path)

    feature_names = parse_feature_names(features_path)
    aggregates = []
    for chunk_number, chunk in enumerate(
        pd.read_csv(
            data_path,
            header=None,
            names=feature_names,
            low_memory=False,
            chunksize=chunksize,
        ),
        start=1,
    ):
        cleaned = clean_chunk(chunk)
        grouped = (
            cleaned.groupby(["srcip", "dstip"], as_index=False)
            .agg(
                flow_count=("srcip", "size"),
                sbytes=("sbytes", "sum"),
                dbytes=("dbytes", "sum"),
                spkts=("spkts", "sum"),
                dpkts=("dpkts", "sum"),
                proto=("proto", lambda values: values.mode().iloc[0]
                       if not values.mode().empty else "unknown"),
            )
        )
        aggregates.append(grouped)
        LOGGER.info(
            "Processed chunk %d (%d cleaned records)",
            chunk_number,
            len(cleaned),
        )

    aggregated = pd.concat(aggregates, ignore_index=True)
    aggregated = (
        aggregated.groupby(["srcip", "dstip"], as_index=False)
        .agg(
            flow_count=("flow_count", "sum"),
            sbytes=("sbytes", "sum"),
            dbytes=("dbytes", "sum"),
            spkts=("spkts", "sum"),
            dpkts=("dpkts", "sum"),
            proto=("proto", lambda values: values.mode().iloc[0]
                   if not values.mode().empty else "unknown"),
        )
    )
    aggregated["total_bytes"] = aggregated["sbytes"] + aggregated["dbytes"]
    aggregated["total_packets"] = aggregated["spkts"] + aggregated["dpkts"]
    LOGGER.info(
        "Aggregated %d records into %d directed IP edges",
        len(pd.concat(aggregates, ignore_index=True)),
        len(aggregated),
    )
    return aggregated
