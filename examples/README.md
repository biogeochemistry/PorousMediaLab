# PorousMediaLab Examples

This directory contains Jupyter notebooks demonstrating batch reactors, 1D reactive transport columns, acid-base equilibria, parameter calibration, and analytical benchmarks.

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

## Notebook inventory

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
