CARGO ?= cargo
JOBS ?= 1
FEATURES ?=
FEATURE_FLAGS = $(if $(FEATURES),--features $(FEATURES),)
PYTHON ?= python3
COMMA := ,
TARGET_DIR ?= $(if $(CARGO_TARGET_DIR),$(CARGO_TARGET_DIR),target)
DOCS_OUT ?= docs/build
TYPST ?= typst

.PHONY: test check check-all build docs pdfs manual tutorial note pages package ffi-smoke

test:
	$(CARGO) test --locked -j$(JOBS) $(FEATURE_FLAGS)

check:
	$(CARGO) fmt --package hermiferro -- --check
	$(CARGO) clippy --locked -j$(JOBS) --all-targets $(FEATURE_FLAGS) -- -D warnings
	$(MAKE) test FEATURES="$(FEATURES)"

check-all:
	$(MAKE) check FEATURES=
	$(MAKE) check FEATURES=native-lapack
	$(MAKE) check FEATURES=ffi
	$(MAKE) check FEATURES=ffi,native-lapack
	$(MAKE) check FEATURES=ffi,experimental-projection
	$(MAKE) check FEATURES=ffi,experimental-projection,native-lapack

build:
	$(CARGO) build --release --locked -j$(JOBS) $(FEATURE_FLAGS)

docs:
	RUSTDOCFLAGS="-D warnings" $(CARGO) doc --locked -j$(JOBS) --no-deps $(FEATURE_FLAGS)

manual:
	@mkdir -p $(DOCS_OUT)
	$(TYPST) compile --root . docs/manual.typ $(DOCS_OUT)/hermiferro-manual.pdf

tutorial:
	@mkdir -p $(DOCS_OUT)
	$(CARGO) build --release --locked -j$(JOBS) --bin hermiferro --features ffi,experimental-projection$(if $(findstring native-lapack,$(FEATURES)),$(COMMA)native-lapack,)
	$(PYTHON) tools/make_tutorial.py
	$(TYPST) compile --root . docs/tutorial.typ $(DOCS_OUT)/hermiferro-tutorial.pdf

note:
	@mkdir -p $(DOCS_OUT)
	$(PYTHON) tools/make_note_figs.py
	$(TYPST) compile --root . docs/note/note.typ $(DOCS_OUT)/hermiferro-note.pdf

pdfs: manual tutorial note

pages: pdfs
	$(PYTHON) pages/build.py --docs-dir $(DOCS_OUT) --out _site

package:
	$(CARGO) package --locked -j$(JOBS) --allow-dirty

# Load the exported shared library directly via Python ctypes.
ffi-smoke:
	$(CARGO) build --lib --release --locked -j$(JOBS) --features "ffi $(FEATURES)"
	$(PYTHON) tools/test_ffi_library.py --library-dir "$(TARGET_DIR)/release" --backend $(if $(findstring native-lapack,$(FEATURES)),native,portable) --block-schur true
	$(PYTHON) tools/test_ffi_library.py --library-dir "$(TARGET_DIR)/release" --backend $(if $(findstring native-lapack,$(FEATURES)),native,portable) --block-schur false
