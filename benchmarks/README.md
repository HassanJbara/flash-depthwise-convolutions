# Benchmarks

- `protocol_bench.py`: the paper protocol (L2 flush, CUDA events, best-PyTorch baseline, peak memory). See its docstring.
- `report.py`: writes `RESULTS.md` and figures from the CSVs in a results directory.
- `sb_sweep.py`: slab-size (`DW1D_FUSED_SB`) sweep for the fused W->H path against the separate path.
- `extras_bench.py`: roofline HBM utilization (`--mode roofline`), dense-vs-separable crossover (`--mode crossover`), spatial/channel sweeps (`--mode shapes`), and optional external baselines (`--mode external`).
- `profile_ncu.sh` / `ncu_target.py`: Nsight Compute (`ncu`) profiling sweep across K.

Results are kept per GPU in `benchmarks/results/<gpu>/` (e.g. `benchmarks/results/a100/`). Performance, the roofline ridge in K and whether the fused L2-slab path beats the separate path depend on the GPU.

## Running on a new GPU

Build only what the sweeps need (`TORCH_CUDA_ARCH_LIST`: 8.0 for A100, 8.9 for L4, 9.0 for H100):

```bash
TORCH_CUDA_ARCH_LIST=8.9 DW1D_K_VALUES="3 5 7 9 15 31 63 127" DW1D_C_MIN=64 DW1D_C_STEP=32 DW1D_C_MAX=64 \
DW1D_S_VALUES="1 2" DW1D_DTYPES="f32 fp16 bf16" DW1D_ACTIVATIONS=none DW1D_CAUSAL=0 \
pip install --no-build-isolation --no-deps -v .
```

Then, with `OUT=benchmarks/results/l4`:

```bash
python benchmarks/sb_sweep.py --out $OUT/sb_sweep.csv   # check the fused slab size first
python benchmarks/protocol_bench.py --out $OUT           # all sweeps; --sweep / --only to select
python benchmarks/report.py --results $OUT
```

The fused slab size is chosen automatically from the device's L2 size and HBM bandwidth:

- HBM > 1 TB/s (e.g. A100): SB=32, the whole-batch slab.
- Otherwise: the largest power of two whose W-pass intermediate fits in L2/6.

If `sb_sweep.py` shows a better slab size, set `DW1D_FUSED_SB` for the protocol run.

The 3D FP32 sweep with dense `nn.Conv3d` needs the most memory. On 24 GB GPUs, run it separately (`--sweep 3d_fp32`) if it runs out.
