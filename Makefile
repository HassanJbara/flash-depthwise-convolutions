# Build the installable package; setup.py regenerates slices before compiling.
#   make                # wheel only (python -m build --wheel)
#   make slices         # regenerate slices without building

PYTHON   ?= python3
K_MIN    ?= 2
K_MAX    ?= 128
K_BUCKET_SIZE ?= 8
C_MIN    ?= 32
C_STEP   ?= 32
C_MAX    ?= 256
S_VALUES ?= 1 2 3 4
ACTIVATIONS ?= none

export DW1D_K_MIN := $(K_MIN)
export DW1D_K_MAX := $(K_MAX)
export DW1D_K_BUCKET_SIZE := $(K_BUCKET_SIZE)
export DW1D_C_MIN := $(C_MIN)
export DW1D_C_STEP := $(C_STEP)
export DW1D_C_MAX := $(C_MAX)
export DW1D_S_VALUES := $(S_VALUES)
export DW1D_ACTIVATIONS := $(ACTIVATIONS)

.PHONY: all build slices clean clean-wheel

all: build

build:
	$(PYTHON) -m build --wheel

slices:
	$(PYTHON) gen_slices.py --k-min $(K_MIN) --k-max $(K_MAX) --k-bucket-size $(K_BUCKET_SIZE) --c-min $(C_MIN) --c-step $(C_STEP) --c-max $(C_MAX) --s-values $(S_VALUES) --activations $(ACTIVATIONS)

clean:
	rm -rf build

clean-wheel:
	rm -rf dist/ build/ *.egg-info flash_depthwise.egg-info