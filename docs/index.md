# PorousMediaLab

Batch and 1D reactive transport modelling of sediments, soils, and aquifers in Python. Define reaction networks and stoichiometry as readable expressions, then run operator-split or monolithic coupled transport-reaction-pH simulations on uniform or stretched grids with finite overlying reservoirs and closed discrete mass balances.

```{image} _static/readme/hero-light.png
:alt: Sediment column under a finite reservoir: pore-water O2 depth-time heatmap, final redox profiles, bottom-water reservoir O2 and SWI uptake
:class: only-light
:width: 100%
```

```{image} _static/readme/hero-dark.png
:alt: Sediment column under a finite reservoir: pore-water O2 depth-time heatmap, final redox profiles, bottom-water reservoir O2 and SWI uptake
:class: only-dark
:width: 100%
```

::::{grid} 1 2 3 3
:gutter: 3

:::{grid-item-card} Get started
:link: getting-started/quickstart
:link-type: doc

Install PorousMediaLab and run three verified quickstarts: a batch redox network, a stretched-grid sediment column, and a monolithic column with an overlying reservoir.
:::

:::{grid-item-card} Tutorials
:link: tutorials/index
:link-type: doc

Step-by-step biogeochemical modelling walkthroughs for sequential electron acceptors (Roden 2008) and marine sediment early diagenesis.
:::

:::{grid-item-card} How-to guides
:link: how-to/index
:link-type: doc

Task-focused guides covering reactions, boundaries, stretched grids, units, implicit pH, streaming checkpoints, monolithic and reservoir coupling, calibration, and Richards flow.
:::

:::{grid-item-card} Science and numerics
:link: science/index
:link-type: doc

Governing equations, finite-volume discretization, solver algorithms, canonical coordinate and flux sign conventions, and analytical verification.
:::

:::{grid-item-card} API reference
:link: reference/index
:link-type: doc

Complete Python API documentation generated from package docstrings, exact exception and warning import paths, and troubleshooting tips.
:::

:::{grid-item-card} Example gallery (preview)
:link: https://github.com/biogeochemistry/PorousMediaLab/blob/master/examples/README.md

An executable Sphinx-Gallery showcase is scheduled for an upcoming release. Browse the current example index and runnable Jupyter notebooks on GitHub.
:::

::::

## Citation

If you use PorousMediaLab in published work, cite the thesis and software release (machine-readable metadata in `CITATION.cff`):

- Igor Markelov (2020). *Modelling Biogeochemical Cycles Across Scales: From Whole-Lake Phosphorus Dynamics to Microbial Reaction Systems*. University of Waterloo, UWSpace: [hdl.handle.net/10012/15513](http://hdl.handle.net/10012/15513)
- Software archive on Zenodo: [zenodo.org/badge/latestdoi/78385496](https://zenodo.org/badge/latestdoi/78385496)

```{toctree}
:maxdepth: 2
:hidden:

getting-started/index
tutorials/index
how-to/index
science/index
reference/index
performance
changelog
contributing
```
