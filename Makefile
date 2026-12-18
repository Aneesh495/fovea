# Makefile for Fovea MLIR Compiler and Image Signal Processor

.PHONY: all test verify-mlir bench demo lint clean

PYTHON ?= python3
MLIR_OPT ?= mlir-opt

all: test verify-mlir

test:
	$(PYTHON) -m unittest discover -s tests -p "test_*.py"

verify-mlir:
	@echo "Verifying generated MLIR suite with $(MLIR_OPT)..."
	@if command -v "$(MLIR_OPT)" >/dev/null 2>&1; then \
		modules=$$(find mlir -type f -name "*.mlir" -print) || exit 1; \
		if [ -z "$$modules" ]; then echo "No MLIR modules found under mlir/." >&2; exit 1; fi; \
		find mlir -type f -name "*.mlir" -exec sh -c 'tool=$$1; shift; for module do "$$tool" "$$module" --allow-unregistered-dialect -o /dev/null || exit 1; done' sh "$(MLIR_OPT)" {} + && \
		echo "All MLIR modules verified successfully."; \
	else \
		echo "MLIR verifier not found: $(MLIR_OPT). Install mlir-opt or set MLIR_OPT." >&2; exit 1; \
	fi

bench:
	$(PYTHON) benchmarks/run_all_benchmarks.py

demo:
	$(PYTHON) -m fovea.cli.main demo

lint:
	$(PYTHON) check_no_em_dash.py

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf artifacts/
	rm -rf *.ppm *.pfm *.raw
