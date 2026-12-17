# NKI kernels for AWS Trainium, checked in the CPU simulator

[![ci](https://github.com/code4161/trainium-nki-kernels/actions/workflows/ci.yml/badge.svg)](https://github.com/code4161/trainium-nki-kernels/actions/workflows/ci.yml)

Seventeen NKI kernels for AWS Trainium (element-wise, row and column reductions, softmax variants,
normalisation, matmul and fused MLP blocks, scan and argmax), each graded by NKI's CPU simulator
(nki.simulate) against a float64 NumPy oracle. A second suite of seventeen planted bugs shows that
the grader rejects realistic mistakes, so a pass carries weight.

The task set and the strict-v2 checker come from nki-repair-bench by Ivan Wang (MIT, vendored in
bench/ with its licence, upstream commit cef2e53). The kernels, the planted bugs, the test suite and
the audit notes are this repository's own.

## Results

Measured 2026-12-17 on nki 0.8.0 (simulator, linux/amd64 container):

| Check | Result |
|---|---:|
| Kernels passing strict-v2 (every shape, input profile and stress probe) | **17 of 17** |
| Planted bugs rejected by the same checker | **17 of 17** |
| Test suite | **35 passed** |

Per-task verdicts are in results.json. AUDIT.md lists every planted bug and the first check that
rejects it.

## Kernels

| Task | Approach |
|---|---|
| add, scaled_relu | 128-row partition tiles, tail tile handled |
| row_sum, softmax, softmax_wide, rms_norm | free-axis reductions per tile; softmax is max-shifted |
| layernorm | two-pass variance (centre, then square), so a large mean cannot erase a small variance |
| col_sum, col_l2_norm | partition-axis sums as a ones-vector contraction on the tensor engine |
| col_max | transposed loads, running max seeded from the first tile instead of a sentinel |
| matmul, linear_relu, swiglu | transposed a blocks, float32 accumulation over K tiles; bias added as a rank-1 matmul |
| matmul_tn | a already has K on partitions, so it feeds the tensor engine untransposed |
| cumsum | one vector-engine scan per tile (nisa.tensor_tensor_scan) |
| row_argmax | max8 then nc_find_index8, which returns the first index of the maximum |
| causal_softmax | GpSimd affine_select mask to negative infinity, so no finite sentinel can leak |

## Run it

Needs Docker. No Trainium hardware and no AWS account.

    ./tools/test.sh            # build the simulator image, run kernels and planted bugs
    python3 tools/grade_all.py # per-task verdicts, writes results.json
    ./tools/which_check.sh     # first check that rejects each planted bug

Every run uses a container with no network, a read-only filesystem and no capabilities.

## What the simulator does not cover

nki.simulate checks numerical correctness only. It does not report Trainium latency or throughput,
and it does not run the hardware compiler, so a kernel that passes here may still fail to compile
for a device. Performance work needs a trn1, trn2 or trn3 instance.

## Licence

MIT. The vendored files in bench/ keep their own MIT licence.
