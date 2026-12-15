.PHONY: test benchmark benchmark-ode build publish release clean install update docs readme-figures

# Python of the docs environment (Python 3.12+, see CONTRIBUTING.md)
PYTHON ?= python
# Gallery mode for make docs: quick (as pull requests) or full (as master)
PML_EXAMPLE_MODE ?= quick

# Run all tests
test:
	poetry run pytest tests/

# Run performance benchmarks
benchmark:
	poetry run python benchmarks/benchmark_optimizations.py

# Run ODE solver benchmark
benchmark-ode:
	poetry run python benchmarks/benchmark_ode_solver.py

# Build package
build:
	poetry build

# Show the GitHub Release publishing instructions
publish release:
	@echo 'Publish a matching version tag as a GitHub Release to trigger PyPI Trusted Publishing.'
	@echo 'See CONTRIBUTING.md for the one-time release setup.'

# Clean build artifacts
clean:
	rm -rf dist/ build/ *.egg-info/ docs/_build/ docs/gallery/ docs/sg_execution_times.rst
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true

# Build the documentation site with the executed gallery (docs environment)
docs:
	rm -rf docs/gallery docs/sg_execution_times.rst
	PML_BUILD_GALLERY=1 PML_EXAMPLE_MODE=$(PML_EXAMPLE_MODE) MPLBACKEND=Agg $(PYTHON) -m sphinx -W --keep-going -b html -d docs/_build/doctrees docs docs/_build/html

# Regenerate the README hero figures from the flagship example
readme-figures:
	MPLBACKEND=Agg poetry run python docs/scripts/readme_figures.py

# Install dependencies
install:
	poetry install

# Update dependencies
update:
	poetry update
