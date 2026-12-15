# PorousMediaLab Examples

This directory contains executable Sphinx-Gallery scripts and Jupyter notebooks demonstrating batch reactors, 1D reactive transport columns, acid-base equilibria, unsaturated flow, parameter calibration, and analytical benchmarks.

## Example gallery

| Example | Rendered page | Script | API shown |
| --- | --- | --- | --- |
| Sediment under a finite bottom-water reservoir | [HTML](https://biogeochemistry.github.io/PorousMediaLab/gallery/column/plot_monolithic_reservoir_swi.html) | [plot_monolithic_reservoir_swi.py](gallery/column/plot_monolithic_reservoir_swi.py) | `Column.from_grid`, `coupling="monolithic"`, `Reservoir`, `Recorder`, `plot` |
| Pore-water pH and calcite dissolution in a lake sediment | [HTML](https://biogeochemistry.github.io/PorousMediaLab/gallery/column/plot_carbonate_ph_implicit.html) | [plot_carbonate_ph_implicit.py](gallery/column/plot_carbonate_ph_implicit.py) | `coupling="monolithic"`, `ph_coupling="implicit"`, `add_acid`, `Recorder`, `plot.panel` |
| Infiltration into an unsaturated soil and a solute tracer | [HTML](https://biogeochemistry.github.io/PorousMediaLab/gallery/flow/plot_richards_infiltration.html) | [plot_richards_infiltration.py](gallery/flow/plot_richards_infiltration.py) | `RichardsModel`, `vg.SiltLoamGE3`, `to_column`, `set_water_flow`, `plot` |
| Calibrating a rate constant on Roden (2008) incubation data | [HTML](https://biogeochemistry.github.io/PorousMediaLab/gallery/calibration/plot_roden_calibration.html) | [plot_roden_calibration.py](gallery/calibration/plot_roden_calibration.py) | `Batch`, `Calibrator`, `uncertainty`, `sensitivity`, `plot_final_results` |
| Verification against analytical solutions | [HTML](https://biogeochemistry.github.io/PorousMediaLab/gallery/verification/plot_analytical_benchmarks.html) | [plot_analytical_benchmarks.py](gallery/verification/plot_analytical_benchmarks.py) | `ogata_banks`, `transport_equation_plot`, `reaction_equation_plot`, `Column`, `Batch` |

## Running the notebooks

Using Poetry (recommended for development):

```bash
poetry install --with notebooks
poetry run jupyter lab examples/
```

Using pip:

```bash
pip install porousmedialab jupyter
jupyter lab examples/
```

## Legacy notebooks

| Notebook | Topic | API shown | Notes |
| --- | --- | --- | --- |
| [Analytical Solutions.ipynb](Analytical%20Solutions.ipynb) | Analytical vs numerical transport and reaction benchmarks | `analytical_solutions`, `desolver.ode_integrate` | Fast (< 10 s); compares against closed-form solutions |
| [Batch - Roden 2008.ipynb](Batch%20-%20Roden%202008.ipynb) | Anaerobic redox sequence (NO3, Fe(III), SO4, CH4) | `Batch`, `rates`, `dcdt` | Fast (< 10 s); 40-day batch run |
| [Batch - Calibration - Roden 2008.ipynb](Batch%20-%20Calibration%20-%20Roden%202008.ipynb) | Parameter estimation against experimental redox data | `Batch`, `Calibrator`, `metrics.rmse`, `metrics.norm_rmse` | Moderate (~10 to 30 s); fits kinetic parameters |
| [Batch - Watson 2003.ipynb](Batch%20-%20Watson%202003.ipynb) | Multi-guild microbial degradation and biomass growth | `Batch`, `rates`, `dcdt`, `plot_rates` | Fast (< 15 s); 470-day multi-species batch |
| [Batch - Titration Curve.ipynb](Batch%20-%20Titration%20Curve.ipynb) | Acid-base speciation and titration curve | `Batch`, `add_acid`, `add_ion`, `plot_fractions` | Fast (< 10 s); includes narrative markdown |
| [Batch - Titration Curve NaOH.ipynb](Batch%20-%20Titration%20Curve%20NaOH.ipynb) | Carbonate/acid titration with NaOH | `Batch`, `add_acid`, `plot_fractions` | Fast (< 10 s); includes narrative markdown |
| [Batch - Calcite-Gypsum Evaporation.ipynb](Batch%20-%20Calcite-Gypsum%20Evaporation.ipynb) | Mineral precipitation during batch evaporation | `Batch`, `add_acid`, `add_ion`, `plot_profiles` | Legacy outputs from Python 3.7; evaporation chemistry |
| [Batch - Evaporation and Calcite Precipitation.ipynb](Batch%20-%20Evaporation%20and%20Calcite%20Precipitation.ipynb) | Calcite precipitation under evaporative concentration | `Batch`, `add_acid`, `add_ion`, `plot_profiles`, `plot_rates` | Legacy outputs from Python 3.7; code-only notebook |
| [Column - Calcite-Gypsum precipitation.ipynb](Column%20-%20Calcite-Gypsum%20precipitation.ipynb) | 1D advective-dispersive mineral precipitation | `Column`, `Fixed`, `add_acid`, `add_ion`, `plot_saturation_index` | Moderate (~15 to 30 s); includes narrative markdown |
| [Column - Freeze-Thaw.ipynb](Column%20-%20Freeze-Thaw.ipynb) | Coupled heat transport and biogeochemistry across freeze-thaw cycles | `Column`, `Fixed`, `Temperature`, `plot_contourplots`, `plot_depths` | Longer (~1 to 2 min); ~740 steps on 201 nodes |
| [Column - Sediment.ipynb](Column%20-%20Sediment.ipynb) | Full marine sediment early diagenesis network | `Column`, `Fixed`, `TotalFlux`, `plot_contourplots`, `plot_profiles` | Longer (~1 to 2 min); 10+ coupled aqueous and solid species |
| [Plots in the paper.ipynb](Plots%20in%20the%20paper.ipynb) | Reference figures comparing 1D transport to Ogata-Banks solution | `Column`, `scipy.special.erfc` | Fast (< 10 s); uses legacy `Column.add_species` BC keywords |

Reference analytical derivations exported as PDF are also stored alongside the notebooks: [analytical_reactions.pdf](analytical_reactions.pdf) and [analytical_transport.pdf](analytical_transport.pdf).
