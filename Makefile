# Build for the CUDA depthwise-1D kernels.
#
#   make -j$(nproc)              # build the forward W-pass test harness (main.cu + forward slices)
#   make header                  # compile dw_1d.cuh on its own (syntax/type check, no main.cu)
#   make run ARGS="7 16 50 10"   # build then run the harness (K TX iters warmup)
#   make clean
#
# Use -jN: each slices/*.cu TU is compiled to its own .o in parallel (that's the point
# of slicing the K-range into separate TUs -- nvcc's cicc pass is single-threaded per TU).
# Override on the command line, e.g.  make ARCH=sm_80 NVAL=8

NVCC      ?= nvcc
ARCH      ?= sm_89
NVAL      ?= 64
K_MIN     ?= 3
K_MAX     ?= 127
C_STEP    ?= 32
C_MAX     ?= 128
NVCCFLAGS ?= -arch=$(ARCH) -O3 --use_fast_math -DNVAL=$(NVAL) -I$(CURDIR)

BUILD     := build
HEADER    := kernels/dw_1d.cuh kernels/dw_1d_config.gen.cuh

# main.cu (forward W harness) resolves its runtime K-routers to these slice TUs:
#   dispatch_smem_f32_mt     -> slice_f32_{0..3}.cu  (unified dw1d_f32 forward, f32)
#   dispatch_smem_pipe_h2_mt -> slice_h2_{0..3}.cu   (pipelined h2 forward)
MAIN_SLICES := $(wildcard slices/slice_f32_*.cu) $(wildcard slices/slice_h2_*.cu)
MAIN_SRCS   := csrc/main.cu $(MAIN_SLICES)
MAIN_OBJS   := $(patsubst %.cu,$(BUILD)/%.o,$(MAIN_SRCS))
MAIN_BIN    := $(BUILD)/dwtest

.PHONY: all main header run clean slices

# Regenerate slices/slice_*.cu + kernels/*_slices.gen.cuh + kernels/dw_1d_config.gen.cuh from gen_slices.py.
# Run this whenever K_BUCKETS/S_VALUES/FAMILIES change, or to adjust K_MAX/C_MAX bounds.
slices:
	python3 $(CURDIR)/gen_slices.py --k-min $(K_MIN) --k-max $(K_MAX) --c-step $(C_STEP) --c-max $(C_MAX)

all: main
main: $(MAIN_BIN)

# Compile each TU to its own .o so `make -jN` can parallelize the single-threaded
# nvcc/cicc front-end pass across cores (that's the whole point of slicing the
# K-range into separate translation units). Link is a fast final step.
$(BUILD)/%.o: %.cu $(HEADER) | $(BUILD)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(MAIN_BIN): $(MAIN_OBJS)
	$(NVCC) $(NVCCFLAGS) $(MAIN_OBJS) -o $@

# Compile the header as a standalone CUDA translation unit (no main.cu) to
# type-check the kernels/dispatchers on their own. The object is discarded.
header: $(HEADER) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -x cu -c kernels/dw_1d.cuh -o $(BUILD)/dw_1d.cuh.o

# Build + run:  make run ARGS="7 16 50 10"
run: $(MAIN_BIN)
	./$(MAIN_BIN) $(ARGS)

$(BUILD):
	mkdir -p $(BUILD)

clean:
	rm -rf $(BUILD)

clean-wheel:
	rm -rf dist/ build/ *.egg-info flash_depthwise.egg-info