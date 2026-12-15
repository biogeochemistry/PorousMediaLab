# PorousMediaLab Examples

The examples are plain Python scripts in [`gallery/`](gallery). The documentation site runs every script and shows its output and figures in the [example gallery](https://biogeochemistry.github.io/PorousMediaLab/gallery/index.html), where each example can also be downloaded as a script or as a Jupyter notebook.

## Running an example

From a clone of this repository:

```bash
pip install -e .
python examples/gallery/column/plot_sediment_diagenesis.py
```

Each script ends with assertions on mass balance and physical behaviour, so a run that finishes without an error has passed its checks. Set `PML_EXAMPLE_MODE=quick` for the shorter runs that the documentation build uses on pull requests.

## Example gallery

| Example | Source | Topic | API shown |
| --- | --- | --- | --- |
| [Calcite dissolution and gypsum precipitation in a limestone column](https://biogeochemistry.github.io/PorousMediaLab/gallery/column/plot_calcite_gypsum_column.html) | [`column/plot_calcite_gypsum_column.py`](gallery/column/plot_calcite_gypsum_column.py) | Acid sulfate water neutralised by calcite; gypsum precipitation | `add_acid(total=)`, `add_background_charge`, `add_reaction(per=)`, `plot.panel` |
| [Pore-water pH and calcite dissolution in a lake sediment](https://biogeochemistry.github.io/PorousMediaLab/gallery/column/plot_carbonate_ph_implicit.html) | [`column/plot_carbonate_ph_implicit.py`](gallery/column/plot_carbonate_ph_implicit.py) | Implicit pH coupling and carbonate speciation | `ph_coupling='implicit'`, `coupling='monolithic'`, `Recorder`, `plot.time_depth` |
| [Freeze-thaw cycles in a soil column](https://biogeochemistry.github.io/PorousMediaLab/gallery/column/plot_freeze_thaw.html) | [`column/plot_freeze_thaw.py`](gallery/column/plot_freeze_thaw.py) | Temperature-dependent respiration and CO2 release at thaw | `set_boundary` schedules, `add_partition_equilibrium`, `plot.boundary_fluxes` |
| [Sediment under a finite bottom-water reservoir](https://biogeochemistry.github.io/PorousMediaLab/gallery/column/plot_monolithic_reservoir_swi.html) | [`column/plot_monolithic_reservoir_swi.py`](gallery/column/plot_monolithic_reservoir_swi.py) | Benthic chamber: sediment and overlying water box | `Reservoir`, `coupling='monolithic'`, `plot.budget`, `plot.closure` |
| [Early diagenesis in a marine sediment](https://biogeochemistry.github.io/PorousMediaLab/gallery/column/plot_sediment_diagenesis.html) | [`column/plot_sediment_diagenesis.py`](gallery/column/plot_sediment_diagenesis.py) | Organic matter degradation, redox zonation, minerals | `add_reaction(per='solid')`, `kinetics`, `plot.panel`, `plot.pathways` |
| [Titration of phosphoric acid with a strong base](https://biogeochemistry.github.io/PorousMediaLab/gallery/batch/plot_phosphoric_acid_titration.html) | [`batch/plot_phosphoric_acid_titration.py`](gallery/batch/plot_phosphoric_acid_titration.py) | Titration curve and phosphate speciation | `Batch`, `add_acid(total=)`, `add_ion`, `plot.panel` |
| [Phenol degradation by a microbial community (Watson et al., 2003)](https://biogeochemistry.github.io/PorousMediaLab/gallery/batch/plot_watson_2003.html) | [`batch/plot_watson_2003.py`](gallery/batch/plot_watson_2003.py) | Microbial guilds and electron acceptors against measurements | `Batch`, `add_reaction`, `add_partition_equilibrium`, `plot.timeseries` |
| [Infiltration into an unsaturated soil and a solute tracer](https://biogeochemistry.github.io/PorousMediaLab/gallery/flow/plot_richards_infiltration.html) | [`flow/plot_richards_infiltration.py`](gallery/flow/plot_richards_infiltration.py) | Richards equation flow driving solute transport | `RichardsModel`, `to_column`, `set_water_flow`, `plot.time_depth` |
| [Calibrating a rate constant on Roden (2008) incubation data](https://biogeochemistry.github.io/PorousMediaLab/gallery/calibration/plot_roden_calibration.html) | [`calibration/plot_roden_calibration.py`](gallery/calibration/plot_roden_calibration.py) | Weighted least squares, uncertainty, sensitivity | `Calibrator`, `uncertainty`, `sensitivity`, `plot_final_results` |
| [Verification against analytical solutions](https://biogeochemistry.github.io/PorousMediaLab/gallery/verification/plot_analytical_benchmarks.html) | [`verification/plot_analytical_benchmarks.py`](gallery/verification/plot_analytical_benchmarks.py) | Ogata-Banks and first-order decay, convergence order | `analytical_solutions`, `check` |

## Retired notebooks

The Jupyter notebooks that were in this directory up to v4.30.0 have been replaced by the gallery. GitHub still shows them, with their outputs, at the v4.30.0 tag.

| Notebook at v4.30.0 | Status | Gallery example |
| --- | --- | --- |
| [Analytical Solutions.ipynb](https://github.com/biogeochemistry/PorousMediaLab/blob/v4.30.0/examples/Analytical%20Solutions.ipynb) | Merged | [Verification against analytical solutions](https://biogeochemistry.github.io/PorousMediaLab/gallery/verification/plot_analytical_benchmarks.html) |
| [Batch - Calcite-Gypsum Evaporation.ipynb](https://github.com/biogeochemistry/PorousMediaLab/blob/v4.30.0/examples/Batch%20-%20Calcite-Gypsum%20Evaporation.ipynb) | Retired (Python 3.7 outputs from 2020) | none |
| [Batch - Calibration - Roden 2008.ipynb](https://github.com/biogeochemistry/PorousMediaLab/blob/v4.30.0/examples/Batch%20-%20Calibration%20-%20Roden%202008.ipynb) | Merged | [Calibrating a rate constant on Roden (2008) incubation data](https://biogeochemistry.github.io/PorousMediaLab/gallery/calibration/plot_roden_calibration.html) |
| [Batch - Evaporation and Calcite Precipitation.ipynb](https://github.com/biogeochemistry/PorousMediaLab/blob/v4.30.0/examples/Batch%20-%20Evaporation%20and%20Calcite%20Precipitation.ipynb) | Retired (Python 3.7 outputs from 2020) | none |
| [Batch - Roden 2008.ipynb](https://github.com/biogeochemistry/PorousMediaLab/blob/v4.30.0/examples/Batch%20-%20Roden%202008.ipynb) | Merged; the forward model is the [Roden tutorial](https://biogeochemistry.github.io/PorousMediaLab/tutorials/batch-roden.html) | [Calibrating a rate constant on Roden (2008) incubation data](https://biogeochemistry.github.io/PorousMediaLab/gallery/calibration/plot_roden_calibration.html) |
| [Batch - Titration Curve NaOH.ipynb](https://github.com/biogeochemistry/PorousMediaLab/blob/v4.30.0/examples/Batch%20-%20Titration%20Curve%20NaOH.ipynb) | Merged | [Titration of phosphoric acid with a strong base](https://biogeochemistry.github.io/PorousMediaLab/gallery/batch/plot_phosphoric_acid_titration.html) |
| [Batch - Titration Curve.ipynb](https://github.com/biogeochemistry/PorousMediaLab/blob/v4.30.0/examples/Batch%20-%20Titration%20Curve.ipynb) | Merged | [Titration of phosphoric acid with a strong base](https://biogeochemistry.github.io/PorousMediaLab/gallery/batch/plot_phosphoric_acid_titration.html) |
| [Batch - Watson 2003.ipynb](https://github.com/biogeochemistry/PorousMediaLab/blob/v4.30.0/examples/Batch%20-%20Watson%202003.ipynb) | Ported | [Phenol degradation by a microbial community (Watson et al., 2003)](https://biogeochemistry.github.io/PorousMediaLab/gallery/batch/plot_watson_2003.html) |
| [Column - Calcite-Gypsum precipitation.ipynb](https://github.com/biogeochemistry/PorousMediaLab/blob/v4.30.0/examples/Column%20-%20Calcite-Gypsum%20precipitation.ipynb) | Reworked | [Calcite dissolution and gypsum precipitation in a limestone column](https://biogeochemistry.github.io/PorousMediaLab/gallery/column/plot_calcite_gypsum_column.html) |
| [Column - Freeze-Thaw.ipynb](https://github.com/biogeochemistry/PorousMediaLab/blob/v4.30.0/examples/Column%20-%20Freeze-Thaw.ipynb) | Ported | [Freeze-thaw cycles in a soil column](https://biogeochemistry.github.io/PorousMediaLab/gallery/column/plot_freeze_thaw.html) |
| [Column - Sediment.ipynb](https://github.com/biogeochemistry/PorousMediaLab/blob/v4.30.0/examples/Column%20-%20Sediment.ipynb) | Ported; explained step by step in the [sediment tutorial](https://biogeochemistry.github.io/PorousMediaLab/tutorials/sediment-column.html) | [Early diagenesis in a marine sediment](https://biogeochemistry.github.io/PorousMediaLab/gallery/column/plot_sediment_diagenesis.html) |
| [Plots in the paper.ipynb](https://github.com/biogeochemistry/PorousMediaLab/blob/v4.30.0/examples/Plots%20in%20the%20paper.ipynb) | Retired; the same comparison is in | [Verification against analytical solutions](https://biogeochemistry.github.io/PorousMediaLab/gallery/verification/plot_analytical_benchmarks.html) |
| [analytical_reactions.pdf](https://github.com/biogeochemistry/PorousMediaLab/blob/v4.30.0/examples/analytical_reactions.pdf) | Retired (figure exported by Analytical Solutions.ipynb) | none |
| [analytical_transport.pdf](https://github.com/biogeochemistry/PorousMediaLab/blob/v4.30.0/examples/analytical_transport.pdf) | Retired (figure exported by Plots in the paper.ipynb) | none |
