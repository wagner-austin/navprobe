# navprobe verification for the root project (Stage 3B) and the stage4 and stage5 projects.
# `make check` runs every gate and writes nothing to the tree: no mypy or pytest cache, no
# bytecode, no ruff cache. `make format` is the one target that rewrites files.

UV := uv
NO_WRITES := PYTHONDONTWRITEBYTECODE=1

.PHONY: check lint check-root check-harness check-stage4 check-stage5 format

# The banner is the last line of a passing run; the fleet queue accepts a pass only after reading it.
check: lint check-root check-harness check-stage4 check-stage5
	@echo "=== ALL CHECKS PASSED ==="

lint:
	$(UV) run --locked ruff check --no-cache .

check-root:
	$(NO_WRITES) $(UV) run --locked mypy --cache-dir=/dev/null src tests tools
	$(NO_WRITES) $(UV) run --locked python tools/check_reachability.py reachability.toml
	$(NO_WRITES) $(UV) run --locked pytest -p no:cacheprovider

# The shared harness's reachability counts the stage entrypoints it declares as consumers.
check-harness:
	$(NO_WRITES) $(UV) --directory harness run --locked mypy --cache-dir=/dev/null src tests
	$(NO_WRITES) $(UV) --directory harness run --locked python ../tools/check_reachability.py reachability.toml
	$(NO_WRITES) $(UV) --directory harness run --locked pytest -p no:cacheprovider

check-stage4:
	$(NO_WRITES) $(UV) --directory stage4 run --locked mypy --cache-dir=/dev/null src tests
	$(NO_WRITES) $(UV) --directory stage4 run --locked python ../tools/check_reachability.py reachability.toml
	$(NO_WRITES) $(UV) --directory stage4 run --locked pytest -p no:cacheprovider

check-stage5:
	$(NO_WRITES) $(UV) --directory stage5 run --locked mypy --cache-dir=/dev/null src tests
	$(NO_WRITES) $(UV) --directory stage5 run --locked python ../tools/check_reachability.py reachability.toml
	$(NO_WRITES) $(UV) --directory stage5 run --locked pytest -p no:cacheprovider

format:
	$(UV) run --locked ruff check --no-cache --fix .
