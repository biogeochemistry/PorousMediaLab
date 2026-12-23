# Installation

PorousMediaLab supports Python 3.11 to 3.13.

| Install target | Command | Includes |
| --- | --- | --- |
| Core | `pip install porousmedialab` | NumPy, SciPy, numexpr, Matplotlib, Seaborn, h5py |
| Compiled reactions | `pip install "porousmedialab[fast]"` | Optional Numba backend for `batched_stiff` and monolithic runs |
| Scientific export | `pip install "porousmedialab[export]"` | Optional `xarray` support for `to_xarray()` |
| Both extras | `pip install "porousmedialab[fast,export]"` | Numba compiled reactions and `xarray` export |
| Development | `poetry install --with notebooks` | Test suite, coverage, and Jupyter notebooks (Python 3.11.5 or later) |

## Verifying an installation

```python
import porousmedialab as pml

print(pml.__version__)
```

## Development install from source

```bash
git clone https://github.com/biogeochemistry/PorousMediaLab
cd PorousMediaLab
poetry install
```

Add optional extras or notebook dependencies with:

```bash
poetry install -E fast            # Optional Numba compiled reaction backend
poetry install -E export          # Optional xarray export support
poetry install --with notebooks   # Jupyter, to open notebooks downloaded from the gallery
```

See {doc}`../contributing` for testing, linting, and benchmark commands.
