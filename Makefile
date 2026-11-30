.PHONY: test benchmark benchmark-ode build publish release clean install update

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
	@echo 'See the README release instructions for the one-time setup.'

# Clean build artifacts
clean:
	rm -rf dist/ build/ *.egg-info/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true

# Install dependencies
install:
	poetry install

# Update dependencies
update:
	poetry update
