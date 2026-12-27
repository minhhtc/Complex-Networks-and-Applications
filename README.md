# UNSW-NB15 Complex Network Analysis

The project turns UNSW-NB15 flow records into a directed, weighted IP graph,
calculates network metrics, generates figures, and contains a modular LaTeX
report.

## Project layout

```text
data/raw/                  Original CSV files
src/unsw_network_analysis/ Data loading, graph construction, metrics, plotting
scripts/                   Executable pipeline and graph-visualization scripts
output/tables/             Generated metric tables
output/figures/            Generated figures used by the report
report/                    LaTeX source, chapters, bibliography, and build output
AgentRequirement/          Agent specifications
CourseRequirement/         Course requirements
StudyMaterial/             Course study references
```

## Setup

From the project root, install the package and its dependencies once:

```powershell
python -m pip install -e .
```

## Run the analysis

Default input and output paths are resolved from the project location, so the
commands can be run from the project root:

```powershell
python scripts/run_unsw_pipeline.py --min_weight 2
python scripts/visualize_network.py --min_weight 2
```

Both scripts accept `--data_path`, `--features_path`, and other options; use
`--help` to see them. The analysis writes tables and figures to `output/`.

## Build the report

```powershell
Push-Location .\report
latexmk main.tex
Pop-Location
```

The PDF and LaTeX auxiliary files are written to `report/build/`.
