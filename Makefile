CARGO ?= cargo
JOBS ?= 1
FEATURES ?=
FEATURE_FLAGS = $(if $(FEATURES),--features $(FEATURES),)
PYTHON ?= python3
TARGET_DIR ?= $(if $(CARGO_TARGET_DIR),$(CARGO_TARGET_DIR),target)

.PHONY: test check build docs package ffi-smoke

test:
	$(CARGO) test --locked -j$(JOBS) $(FEATURE_FLAGS)

check:
	$(CARGO) fmt --package hermiferro -- --check
	$(CARGO) clippy --locked -j$(JOBS) --all-targets $(FEATURE_FLAGS) -- -D warnings
	$(MAKE) test FEATURES="$(FEATURES)"

build:
	$(CARGO) build --release --locked -j$(JOBS) $(FEATURE_FLAGS)

docs:
	RUSTDOCFLAGS="-D warnings" $(CARGO) doc --locked -j$(JOBS) --no-deps $(FEATURE_FLAGS)

package:
	$(CARGO) package --locked -j$(JOBS) --allow-dirty

ffi-smoke:
	$(CARGO) build --lib --release --locked -j$(JOBS) --features "ffi $(FEATURES)"
	$(PYTHON) tools/test_ffi_library.py --library-dir "$(TARGET_DIR)/release" --backend $(if $(findstring native-lapack,$(FEATURES)),native,portable) --block-schur true
	$(PYTHON) tools/test_ffi_library.py --library-dir "$(TARGET_DIR)/release" --backend $(if $(findstring native-lapack,$(FEATURES)),native,portable) --block-schur false
