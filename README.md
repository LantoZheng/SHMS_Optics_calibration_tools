# SHMS Optics Calibration Package

A Python package for SHMS (Super High Momentum Spectrometer) optics calibration using machine learning clustering algorithms.

## Features

- **Data Loading**: Load and preprocess ROOT file data from SHMS experiments
- **Foil Classification**: Automatically classify foil positions based on P_gtr_y distribution
- **Clustering Algorithms**:
  - DBSCAN with automatic parameter optimization
  - HDBSCAN hierarchical clustering
  - Two-Entry DBSCAN (core + edge clustering)
- **Visualization**: Comprehensive plotting functions for clustering results
- **Calibration**: Grid indexing and alignment for sieve hole patterns
- **Evaluation**: Benchmark metrics (efficiency, purity, separability)

## Installation

### From Source

```bash
# Clone the repository
git clone https://github.com/LantoZheng/SHMS_Optics_calibration_tools.git
cd SHMS_Optics_calibration_tools

# Install the package
pip install .

# Or install in development mode
pip install -e .
```

### With Optional Dependencies

```bash
# Install with visualization support
pip install .[viz]

# Install with ROOT file reading support
pip install .[root]

# Install with HDBSCAN support
pip install .[hdbscan]

# Install all optional dependencies
pip install .[all]
```

## Pass-1 clustering and foil/hole indexing

Install from this checkout, then run the public synthetic example.

```sh
python -m pip install .
python examples/synthetic.py demo
shms-index cluster demo/events.npz demo-clusters
shms-index index demo/events.npz demo-clusters/members.npz demo/mc.npz demo/classes.csv demo-index
shms-index index demo/events.npz demo-clusters/members.npz demo/mc.npz demo/classes.csv demo-densest --window densest
```

Run `python examples/check.py` to check both policies against the synthetic truth and verify that every input event is retained.

The clustering step seeds HDBSCAN in FP5D at replay δ > −10% and extends branches downward in one-percentage-point bands using local PCA and kNN density checks. It retains noise, pending branch decisions, and per-step diagnostics. The index step screens parent clusters for split structure, then ranks momentum-matched MC distributions in scaled FP4 using bounded rigid alignment and bidirectional overlap. It keeps the best and runner-up candidates, score margins, and shared hole identities.

### Input and output

| File | Required fields |
|---|---|
| Event NPZ | Unique integer `event_uid`, replay `delta_percent`, `fp4` in x, y, x′, y′ order (cm, cm, rad, rad). The clustering step uses `flow` with five columns, or fits it from `fp4`, `raster_y_adc`, and `reco_targets` (sieve x, sieve y, target y in cm) after installing `.[flow]`. |
| Membership NPZ | `event_uid` in event-file order and `local_growth_cluster` from the clustering step. For a fixed-object comparison, supply `event_uid` and `cluster_id` instead. Negative IDs are unassigned. |
| MC NPZ | `fp4` in the same units, `thrown_delta_percent`, integer `joint_class_id`, and integer `entry`. The matching reference uses entries with `entry % 5 != 0`. |
| Geometry CSV | Unique `joint_class_id` and integer `foil_id`, `hole_col`, and `hole_row`. The class table determines which physical holes are available for indexing. |

Outputs include `members.npz`, `flow.npz`, the growth diagnostics, `indexed_events.npz`, `object_candidates.csv`, the full `ranking.csv`, and the structure screen. The index audit distinguishes direct in-window evidence, identity transfers, pending objects, and unclustered events. All real-data labels are candidates for review. The flow uses reconstruction targets, so this pipeline's real-data output does not constitute independent optics validation.

The default window uses replay δ from 0% to 10% if the object has any events there. Otherwise it chooses the first descending 10-percentage-point window with at least 20 events. The densest option holds object membership fixed and chooses the 10-point window containing the most events. Reference classes need at least eight matching MC events. Use `--mc-pcentral` and `--replay-pcentral` to express the MC window on the replay momentum denominator; both default to 6.358 GeV. The FP4 scale defaults to the joint 25521/25522 fit and can be supplied with `--scale`. Use `--split-confirmed` when the run's MC structure controls support automatic fragment splitting.

For Run 25521 indexed-222 outputs and downstream SVD diagnostics, see the [results repository](https://github.com/LantoZheng/shms-run25521-index222-svd).

## Dependencies

### Required
- Python >= 3.10
- NumPy >= 1.24
- pandas >= 1.5
- SciPy >= 1.10
- scikit-learn >= 1.3

### Optional
- matplotlib >= 3.4.0 (visualization)
- seaborn >= 0.11.0 (visualization)
- uproot >= 4.0.0 (ROOT file reading)
- hdbscan >= 0.8.0 (HDBSCAN clustering)

## Quick Start

### Basic Usage

```python
from SHMS_Optics_calibration_tools import (
    load_and_prepare_data,
    classify_foils_with_range,
    auto_dbscan_clustering,
    visualize_dbscan_results
)

# Load data from ROOT file
df = load_and_prepare_data("path/to/data.root")

# Classify foil positions
df = classify_foils_with_range(df, y_range=(-5, 5))

# Get data for a specific foil
df_foil0 = df[df['foil_position'] == 0].copy()

# Run clustering
df_clustered, eps, n_clusters = auto_dbscan_clustering(
    df_foil0,
    target_clusters=(50, 60)
)

# Visualize results
visualize_dbscan_results(
    df_clustered,
    best_eps=eps,
    n_clusters=n_clusters
)
```

### Clustering by All Foil Positions

```python
from SHMS_Optics_calibration_tools import (
    load_and_prepare_data,
    classify_foils_with_range,
    cluster_by_foil_position,
    build_full_grid_index
)

# Load and prepare data
df = load_and_prepare_data("data.root")
df = classify_foils_with_range(df)

# Cluster all foil positions
results = cluster_by_foil_position(df, method='two_entry')

# Build grid indices
grid_index, params = build_full_grid_index(results)

# View results
print(grid_index[['foil_position', 'cluster', 'row', 'col']].head(20))
```

### Using Configuration Objects

```python
from SHMS_Optics_calibration_tools import (
    DBSCANConfig,
    auto_dbscan_clustering
)

# Create custom configuration
config = DBSCANConfig(
    eps_range=(0.05, 0.25),
    target_clusters=(60, 80),
    distance_threshold=1.5,
    max_cluster_size=2.5
)

# Use configuration
df_clustered, eps, n = auto_dbscan_clustering(df, config=config)
```

### Benchmark Evaluation (with Simulation Data)

```python
from SHMS_Optics_calibration_tools import (
    load_simulation_data,
    auto_dbscan_clustering,
    calculate_cluster_metrics
)

# Load simulation with truth labels
df_sim = load_simulation_data("simulation.root")

# Run clustering
df_clustered, _, _ = auto_dbscan_clustering(df_sim)

# Evaluate against truth
cluster_metrics, truth_metrics, overall = calculate_cluster_metrics(
    df_clustered,
    truth_col='truth_hole_id'
)

print(f"Mean Purity: {overall['mean_purity']:.4f}")
print(f"Mean Efficiency: {overall['mean_efficiency']:.4f}")
```

## Module Documentation

### Data I/O (`data_io`)

| Function | Description |
|----------|-------------|
| `load_root_file` | Load ROOT file into pandas DataFrame |
| `load_and_prepare_data` | Load, project, and filter data |
| `load_simulation_data` | Load simulation data with truth labels |
| `project_to_sieve` | Calculate sieve-plane projection |
| `add_sieve_projection` | Add sieve_x, sieve_y columns |
| `filter_sieve_range` | Filter data to sieve-plane range |

### Preprocessing (`preprocessing`)

| Function | Description |
|----------|-------------|
| `classify_foils_with_range` | Classify foil positions from P_gtr_y |
| `get_foil_positions` | Get list of valid foil positions |
| `get_foil_subset` | Extract data for specific foil |

### Clustering (`clustering`)

| Function | Description |
|----------|-------------|
| `auto_dbscan_clustering` | DBSCAN with automatic parameter search |
| `peel_and_cluster_edges` | Second-stage edge clustering |
| `two_entry_dbscan` | Combined core + edge clustering |
| `auto_hdbscan_clustering` | HDBSCAN with parameter search |
| `cluster_by_foil_position` | Apply clustering to each foil |

### Visualization (`visualization`)

| Function | Description |
|----------|-------------|
| `visualize_dbscan_results` | Plot clustering scatter plot |
| `visualize_clustering_summary` | Multi-panel clustering summary |
| `visualize_clusters_in_focal_plane` | Focal plane projections |
| `visualize_foil_classification` | Foil classification histogram |
| `visualize_sieve_plane` | Sieve-plane 2D histogram |
| `visualize_benchmark_comparison` | Algorithm comparison plots |
| `plot_efficiency_map` | Efficiency map visualization |

### Calibration (`calibration`)

| Function | Description |
|----------|-------------|
| `build_grid_index_from_centers` | Build row/col grid from cluster centers |
| `get_grid_occupancy_table` | Create occupancy pivot table |
| `get_missing_holes` | Identify missing sieve holes |
| `estimate_hole_positions` | Estimate positions of missing holes |
| `build_full_grid_index` | Build grid for all foil positions |

### Evaluation (`evaluation`)

| Function | Description |
|----------|-------------|
| `calculate_cluster_metrics` | Compute efficiency and purity |
| `calculate_separability_metrics` | Compute 4D separability |
| `compare_algorithms` | Create algorithm comparison table |
| `get_low_performance_holes` | Find low-efficiency holes |
| `get_low_purity_clusters` | Find low-purity clusters |

## Configuration Classes

All configuration classes support dataclass features and can be customized:

| Config Class | Description |
|--------------|-------------|
| `DataLoadingConfig` | Data loading parameters |
| `TargetProjectionConfig` | Projection formula coefficients |
| `FoilClassificationConfig` | Foil classification parameters |
| `DBSCANConfig` | DBSCAN clustering parameters |
| `EdgeClusteringConfig` | Edge clustering parameters |
| `HDBSCANConfig` | HDBSCAN clustering parameters |
| `VisualizationConfig` | Plotting parameters |
| `GridIndexConfig` | Grid indexing parameters |
| `BenchmarkConfig` | Benchmark evaluation parameters |
| `SeparabilityConfig` | Separability analysis parameters |

Default configuration instances are available as `DEFAULT_*_CONFIG`.

## Calibration GUI: FP5D Flow and Z-space Lab

The Dash GUI includes an independent **FP5D / Z-space Lab** alongside the
existing sieve-plane labeling workflow. It never replaces legacy per-foil
sieve clustering: it uses the measured focal-plane variables `x_fp`, `y_fp`,
`x'_fp`, `y'_fp`, and `fr_ybpm` (ROOT aliases are recognised), applies smooth
raster conditioning, builds five whitened latent coordinates `flow_z1..flow_z5`,
and runs HDBSCAN in the complete 5D space.

The lab can then construct `z3_local` (smoothly blended local shrinkage-LDA),
`global_continuous_z3` (a single RBF-mixture chart), and
`global_flattened_z3` (the continuous chart with smooth within-foil trend
removal). Foil labels are a weak training signal for the Z field only; they are
not a cut on the FP5D clustering input. The 3D viewer supports event points,
opaque cluster centroids, or both, and exports its active view as a
self-contained Plotly HTML for sharing.

## Default Parameters

Key default parameters based on the original notebook:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `eps_range` | (0.01, 0.2) | DBSCAN eps search range |
| `target_clusters` | (50, 70) | Target cluster count range |
| `distance_threshold` | 1.0 cm | Min cluster center distance |
| `max_cluster_size` | 2.2 cm | Max cluster extent |
| `y_range` (foil) | (-5, 5) | P_gtr_y range for foil classification |
| `sigma_factor` | 2.5 | Foil classification width factor |

## Physics Background

The SHMS (Super High Momentum Spectrometer) is part of the experimental equipment at Jefferson Lab's Hall C. This package is designed for optics calibration using data from a sieve slit collimator.

### Key Variables

- **Focal Plane**: P_dc_x_fp, P_dc_y_fp, P_dc_xp_fp, P_dc_yp_fp
- **Target Variables**: P_gtr_x, P_gtr_y, P_gtr_th, P_gtr_ph, P_gtr_dp
- **Sieve Coordinates**: sieve_x, sieve_y (reconstructed sieve-plane pattern)

### Sieve-Plane Projection Formula

```
sieve_x = x + th * 253.0

sieve_y = (-0.019 * dp + 0.00019 * dp² + 213 * ph + y)
         + 40.0 * (-0.00052 * dp + 0.0000052 * dp² + ph)
```

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## License

This project is licensed under the MIT License.

## References

- Jefferson Lab Hall C: https://www.jlab.org/physics/hall-c
- DBSCAN: Ester et al. (1996)
- HDBSCAN: Campello et al. (2013)
- Slides for this :https://docs.google.com/presentation/d/1iP7oNQDBm0SIf55r50uZIg5BEsk-dZVPX9HUFhJIWe8/edit?usp=sharing
