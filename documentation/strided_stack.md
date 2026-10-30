# Strided / non-square depthwise stack — design, status, and what's left

Working notes for the effort to make the 1D depthwise kernels compose into a real downsampling
stack (and eventually a general-purpose library). Covers the design reasoning, what is
implemented and verified, the non-obvious lessons, and the remaining work.

Companion docs: [`dw_1d.md`](dw_1d.md) (forward), [`dw_1d_back.md`](dw_1d_back.md) (backward),
[`fused_dw_d1.md`](fused_dw_d1.md) (fused separable W→H).

---

## 1. The design question

We compose 1D depthwise passes (one per axis) plus a pointwise to approximate a dense conv. That
is trivial when `input_dim == output_dim` and `C_in == C_out`. The question was where to put
**spatial downsampling** and **channel change**.

### Conclusions

**Stride goes in every axis' own pass, applied as early as possible.** For rank-1 separable
kernels, per-axis striding is *exactly* the decimation of the full-resolution result — each pass
only evaluates the positions that are kept. So it is free accuracy-wise, and it shrinks the input
to every downstream pass. Striding only the last axis (the original intuition) is both
anisotropic and leaves the earlier passes doing full-resolution work.

**Bias-free axis order is free.** Linear passes along different axes commute even when
strided, so order is chosen for memory layout (contiguous axis first). Independent
per-axis biases make the composition affine and reordering need not preserve its
output. Biased execution keeps the same W->H->Z order in fused and unfused modules.

**Channel change stays in the pointwise, placed after the strided chain** (lowest resolution).
Exception: for a large channel *reduction* (`C_out << C_in`), running the 1×1 first can win,
because the depthwise passes are bandwidth-bound and linear in C. Worth measuring before
committing; on an L40S/L4-class GPU the depthwise chain often costs more wall clock than the
tensor-core pointwise, which inverts the usual "optimize around the FLOPs" instinct.

**Do not use an inverted bottleneck** (expand → depthwise → project) as the default: it runs the
bandwidth-bound op on the widest tensor. ConvNeXt ordering (depthwise on the narrow tensor, then
an MLP) fits these kernels far better.

### Anti-aliasing

Stride-`s` sampling can only represent frequencies below the new Nyquist limit; anything above
folds back as a false low frequency. Symptoms: shift instability (predictions jump under a 1-px
translation) and a structured nuisance signal later layers must suppress.

Crucially **support size ≠ low-pass**: a `K=3, s=2` conv can learn `[1, 0, -1]`, a pure high-pass.
Large K only grants the *capacity* to be anti-aliased.

The chosen approach is **weight-space reparameterization** (cheap because these kernels are flat
in K):

```python
w_eff = conv_taps(w_learned, blur)     # (K + Kb - 1, C); a length-K vector conv, negligible
y = dw_1d(x, w_eff, axis, use_3d, stride=s)   # ONE pass, effective K' = K + Kb - 1
```

Why this form:
- The effective spectrum is a *product* of the learned response and the blur's, so the learned
  part physically cannot reintroduce energy above the cutoff. A merely-large learned K has no
  such guarantee.
- It does not override the model's declared kernel size — `K` still means "number of learned
  taps"; the wider effective support is a property of the downsampling layer.
- Pick `Kb` **odd** so `K' = K + Kb - 1` stays odd whenever K is. This is why even-K support is
  *not* on the critical path.
- Mathematically identical to the separate-blur (BlurPool) formulation, but one pass instead of
  three.

Agreed default: **`antialias=0` (off)**, explicit opt-in — predictability matters more in a
general library.

### The rank-1 caveat (not yet implemented)

`DW_W ∘ DW_H` can only represent outer-product kernels `w_w · w_hᵀ` — a rank-1 slice of the K×K
depthwise space. Trained depthwise filters are typically not rank-1, and the gap widens under
stride (a rank-1 decimation filter is weak). Fix: sum `R` separable branches,
`W_eff = Σ w_w⁽ⁱ⁾ (w_h⁽ⁱ⁾)ᵀ`, costing `R`× the (cheap, bandwidth-bound) depthwise passes versus
`K/2`× for going fully dense. `R=2` captures most of the spectrum. Branches can share the input
read (one load, R accumulators), making `R=2` nearly free.

### Agreed API decisions

Bias support is now per individual convolution: functional calls default to
`bias=None`, while `DepthwiseConv1d` and `SeparableDepthwiseConv` default to
`bias=True`. Each axis owns its own parameter. Set `bias=False` to load an older
bias-free module state dictionary strictly. Antialiasing modifies only weights,
not bias; autocast casts both differentiably. Transposed bias remains deferred.

| Decision | Choice |
|---|---|
| Non-square scope | Forward first, backward after (both now done) |
| Fused stride | Per-axis `(stride_w, stride_h)`, scalar broadcasts |
| Transposed/upsample op | Deferred |
| `antialias` default | `0` / off, explicit opt-in |
| Module scope | Extends `DepthwiseConv1d` rather than adding a second class; optional pointwise via `nn.Linear`; NHWC canonical |

---

## 2. The core enabler: explicit extents

A composed strided stack *requires* non-square extents — after `DW_W(stride=2)` the tensor is
`[N][H][W/2][C]`, and the H pass must then run with working extent `H` but trailing extent `W/2`.
This was blocked in three places (square assertion in the op, `NLines` derived from a square `D`,
and `T` derived from the same `D`).

The replacement, in [`kernels/dw_1d.cuh`](../kernels/dw_1d.cuh):

```cpp
struct Dw1dExtents {
    int dwork;        // working-axis INPUT extent
    int dout;         // working-axis OUTPUT extent = (dwork-1)/S + 1
    int t;            // product of the spatial extents AFTER the working axis
    long long lines;  // folded non-working line count (batch included) = N * leading * t
};
Dw1dExtents dw1d_extents(const int *spatial, int rank, int axis, int S, int N);
```

`spatial[]` is in memory order (2D `{H, W}`, 3D `{Z, H, W}`); `axis` follows `Dw1dAxis`
(0=W, 1=H, 2=Z). Square + stride-1 reduces to the previous values exactly.

**The refactor was kept additive throughout**: kernels gained a trailing `int Targ`; the internal
leaf/`_c` dispatchers take `Dw1dExtents`; every `_cwalk` kept its original square signature as a
thin wrapper; new `_ext` entries were added alongside. Nothing downstream had to change until we
chose to change it, so no large rebuild ever happened during development.

---

## 3. What is implemented and verified

All of the following is committed.

| Area | Status | Evidence |
|---|---|---|
| Forward f32 explicit extents | done | 40/40 bit-identical to pre-refactor; 0 perf regressions |
| Forward h2 explicit extents | done | bit-identical; H-axis **+4…8.5% faster** |
| Fused forward, per-axis stride | done | 19/19 vs reference; 8/8 bit-identical to two standalone calls |
| Backward f32 + h2 explicit extents | done | dX bit-identical on 80 configs; rect/3D 52/52 |
| Fused backward, per-axis stride | done | 17/17 vs reference (anisotropic, rect, 3D, K=9/31/63) |
| `dW_r` grid.y over-launch fix | done | 1.20× @S=2, 1.26× @S=3, **1.49× @S=4** |
| Python/extension integration | runtime-verified | `tests/test_integration.py` |
| Module layer: antialias + pointwise | done | antialias vs blur reference passes @S=2,3; all `pw` placements shape-checked |
| Transposed / upsampling op | done | reuses the `dX` gather unchanged (no weight flip, zero new instantiations); 88/88 harness checks, f32+h2 × S=1–4 × rect/3D |
| `Dw1dAxis` → `bool TrivialT` | done | 544/544 dump hashes bit-identical; harness build ~2m36 → ~1m50 |
| Native even K | done | K=2..128; phased direct-kernel checks, 166 stride-1 and 60 stride-4 API checks; sampled odd-K packed assembly unchanged |

Coverage across the checks includes extreme anisotropy (128×7, 7×128), non-cubic 3D on all three
axes, odd extents, `Dwork < K`, and strides 1–4.

### Measured: fused per-axis stride

Forward, D=256, K=9: `1,1` 0.481 ms → `2,2` 0.312 ms → `4,4` 0.271 ms, with GB/s flat (~520–570),
i.e. the savings are real work reduction, not cache effects.

Backward speedup vs `sw=sh=1`, D=256:

| K | 2,1 | 1,2 | 2,2 | 4,4 |
|---|---|---|---|---|
| 9 | 1.63× | 1.11× | 1.83× | 2.38× |
| 31 | 1.21× | 0.97× | 1.18× | 1.88× |
| 63 | 1.17× | 0.96× | 1.18× | 1.78× |

**Striding W is worth far more than striding H in the backward**, and striding H alone buys
essentially nothing. Structural reason: `sw` shrinks `mid` and `dmid` (both `H*Wout`), which all
three backward passes touch, while `sh` only shrinks `dout` — a single pass's `v` input. `dx`
stays `H*W` and `dmid` stays `H*Wout` regardless of `sh`. The forward is much more symmetric
(1.36× vs 1.24×). Relevant if anisotropic decimation is ever considered: the contiguous axis is
the cheap direction, and the asymmetry is a *training-time* cost too.

---

## 4. Non-obvious lessons (please preserve these)

1. **`Targ` must be `int`, never `long long`.** As a `long long` the H pass regressed up to
   **−18%** (K=111, D=256): nvcc could no longer prove the divisor fits in 32 bits and emitted a
   full 64-bit `line / T`, `% T`. With `int` the previous strength reduction is retained. The W
   pass is immune because `T = 1` folds at compile time.
   (Side note: the old claim in `dw_1d.md` that `T = D = 128` strength-reduces to a shift/mask was
   never true — `T` has always been a runtime value.)

2. **`dW` is non-deterministic.** It is a cross-block `atomicAdd` reduction, so its bytes differ
   between two runs of the *same binary*. Never hash-compare `dW`. Verify `dX` bit-exactly and
   `dW` by relative error against the CPU reference. More broadly: **backward passes here are not
   bit-reproducible run to run**, which matters if deterministic training is ever a requirement.

3. **grid.y in the `dW_r` kernels indexes Dout-space, not D-space.** It was sized from `D`,
   launching S× the needed blocks; the surplus blocks still executed the per-chunk
   `atomicAdd(&dW[...], 0)` global atomics — the documented bottleneck of that reduction. The
   `dX`/fused kernels are different: their `base` genuinely *is* a D-space ipos, so they keep
   `ceil(D/DB)`. Do not "unify" these.

4. **Verification counting must be strict** — require exit code 0 **and** the expected `ok`
   suffix. A loose `case "$out" in *BAD*)` check once scored 8 hard-failing runs (a harness guard
   printing to stderr with exit 2) as passes, producing a bogus "48/48 pass". Never infer success
   from the absence of a failure string.

5. **Delete "not supported yet" harness guards the moment the feature lands**, or later sweeps
   silently skip exactly what you meant to verify (that is how lesson 4 happened).

6. **This GPU has several-percent run-to-run variance.** Re-run perf outliers alternating
   baseline/new before believing them; two apparent "regressions" this round were pure noise.

7. The machine is an **L40S**, not the L4 the older docs assume. At N=8, D=64/128 fit in L2 and
   report inflated GB/s — only D=256 is a true DRAM number.

8. **The venv holds a non-editable *copy* of the package**, so editing
   `flash_depthwise/*.py` in the tree changes nothing until you reinstall. Worse, `python -m pytest`
   puts the CWD first on `sys.path`, so the source tree shadows the installed one — and the source
   tree has no `_C*.so`, giving a bare `StopIteration` from the `glob` in `ops.py`. Either reinstall
   editable, or `cp flash_depthwise/*.py` into site-packages and run `python -P -m pytest` (`-P`
   keeps the CWD off `sys.path`). No CUDA rebuild is needed for Python-only edits; the `.so` is
   1.3 GB and takes far longer than the change deserves.

9. **A module-level test must `.to(DEV)` the module.** `nn.Module` builds its parameters on CPU, and
   `mod.weight.data.copy_(cuda_tensor)` copies *into* the CPU tensor rather than moving it. The
   failure surfaces as a `STD_TORCH_CHECK` on `w.device()` deep in `dw_1d_ext.cu`, which reads like
   a kernel bug. Only the antialias path exposed this, because it is the only one that feeds a
   module-owned weight to the extension.

---

## 5. What is left

See deferred

### Done — extension integration

```bash
TORCH_CUDA_ARCH_LIST="8.9" MAX_JOBS=$(nproc) pip install -e . --no-build-isolation
pytest tests/test_integration.py -q
```

[`tests/test_integration.py`](../tests/test_integration.py) compares against grouped PyTorch
convolution after explicit zero padding: `left=(K-1)//2`, `right=K-1-left`. This matches
`padding="same"` at stride 1 for either parity and keeps that fixed padding at stride >1.
Output remains `floor((D-1)/S)+1`. Odd K also matches numeric `padding=K//2` exactly;
even K does not. Transposed references use the adjoint's asymmetric crop.

Note `dw_1d_fused` output shape changed semantics: it used to be `empty_like(x)` and now shrinks
per axis. Unchanged at the default `stride_w = stride_h = 1`.

### Done — the module layer (Level 2)

The proposed `SeparableDepthwise` class was **dropped**: it would have been a second class
differing from `DepthwiseConv1d` only by constructor arguments. The features went onto the
existing class instead ([`flash_depthwise/modules.py`](../flash_depthwise/modules.py)):

```python
DepthwiseConv1d(channels, kernel_size,
                axis=0, use_3d=False, fused=False,
                stride=1,           # int, or (stride_w, stride_h) when fused=True
                pw="post",          # "post" | "pre" | None, via nn.Linear on the NHWC last dim
                antialias=False,    # False/0 = off; else odd Kb -> effective K + Kb - 1
                out_channels=None)
```

- NHWC canonical, no internal permutes; in NHWC a 1×1 conv *is* `nn.Linear` over the last dim.
- **`pw` placement determines the depthwise width.** `"post"` runs the depthwise at `c_in` then
  `Linear(c_in, c_out)`; `"pre"` runs `Linear(c_in, c_out)` first, so the depthwise weight is
  allocated at `c_out`. Getting this wrong is silent at construction and only explodes on the
  first forward. `pw=None` with an `out_channels` that differs now raises rather than quietly
  ignoring the argument.
- **Antialias is weight-space**, exactly as §1 specifies: binomial taps convolved into the learned
  weight with `padding = Kb - 1` (a *full* convolution, so `K_eff = K + Kb - 1`), one kernel pass.
  Applied to both `w` and `w2` in the fused path. Taps are rebuilt each forward rather than held
  in a registered buffer — they are `Kb` elements, and this keeps dtype/device tracking free under
  autocast.
- `Kb` must remain odd, so `K_eff = K + Kb - 1` preserves the learned kernel's parity.
  The extension validates `K_eff` against the compiled K range (normally [2,128]); a blur can
  exceed that range even if the learned K is supported. Working extents smaller than K are valid.
- Level 3 is documentation only: stride-1 blocks are the fused-path-eligible ones, so
  concentrating stride into one layer per stage keeps residuals shape-trivial. No enforcement.

### Then — deferred features
- **Rank-R separable branches** (§1).
- **`C` must be a positive multiple of 32 and ≤ 128.** Real models run 256/512/1024 channels.
  Channels are the fully-parallel tiled dimension (`grid.z = C/CB`), so this looks like a dispatch-
  table bound rather than an algorithmic one. Probably the single biggest blocker to general
  applicability. Note the *multiple of 32* half of the rule bites early and unhelpfully: a
  `C = 8` test tensor fails with a dispatch error that says nothing about the module under test.
- **Adaptive SB retune.** Thresholds still key on the spatial extent, but the L2-resident working
  set is the *mid* plane, which shrinks under stride — so larger SB may now be affordable.

---

## 6. How to work on this

### Single-TU harnesses (seconds to compile, no slices, no build files)
`K` and `C` are compile-time and pinned as both bounds of the dispatch walk, which collapses the
instantiation tree.

| Harness | Covers | Flags |
|---|---|---|
| [`csrc/main_rect.cu`](../csrc/main_rect.cu) | single-axis forward | `-DUSE_H2`, `-DUSE_SQUARE` |
| [`csrc/main_fused_rect.cu`](../csrc/main_fused_rect.cu) | fused fwd + bwd | modes `check\|chain\|bench\|backcheck\|backbench` |
| [`csrc/main_back_rect.cu`](../csrc/main_back_rect.cu) | single-axis backward | `-DUSE_H2`, `-DSPLIT` |

```bash
nvcc -arch=sm_89 -O3 --use_fast_math -I. -DNVAL=8 -DCVAL=64 -DKVAL=9 \
     csrc/main_rect.cu -o /tmp/rect
/tmp/rect check 128 64 0 1 2      # <mode> H W Z axis S   (Z=0 => 2D)
```

The shared host reference lives in [`csrc/dw1d_ref.cuh`](../csrc/dw1d_ref.cuh) (forward +
backward). Keep it single-sourced — do not re-duplicate it into a harness.

### Verification recipe for any kernel change
1. Record a baseline from the *pre-change* tree first (binaries + hashes + bench).
2. `dX` / forward outputs: bit-exact hash comparison (`dump` mode).
3. `dW`: relative error vs the CPU reference, never hashes (lesson 2).
4. Perf: re-run outliers alternating baseline/new (lesson 6).
5. `nvcc -c` compile probe for the deployed entry points that need slices to link.

### Known-stale files (pre-existing, do not fix)
[`csrc/main_back.cu`](../csrc/main_back.cu) and [`csrc/main_back_h2.cu`](../csrc/main_back_h2.cu)
were never updated after the stride change — they pass `RX` where the templates now expect `S`.
Superseded by `main_back_rect.cu`.
