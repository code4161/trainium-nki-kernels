# Checker audit

A grader that cannot fail proves nothing. Each file in tests/mutants is a correct kernel from this
repository with one realistic bug planted in it. The test suite requires the strict-v2 checker to
reject every one, and requires each to run in the simulator, so a mutant that only crashes the
compiler does not count as caught.

Measured 2026-12-17 with tools/which_check.sh. "Strict" is the original shape and input-profile
sweep; "probe" is the later stress set.

| Planted bug | Class | First check that rejects it |
|---|---|---|
| add, first tile only | missing tail | strict, 256 rows, normal inputs (unwritten rows stay NaN) |
| matmul, K tail dropped | missing tail | strict, K = 150 |
| cumsum, scan starts at 1 | off by a constant | strict, normal inputs |
| row_argmax, second max8 slot | wrong index | strict, normal inputs |
| row_argmax, last index on a tie | tie-break | strict, all-zero inputs (every column ties) |
| swiglu, gate and up swapped | wrong operand | strict, normal inputs |
| swiglu, sigmoid-approximated GELU in place of SiLU | wrong activation | strict, normal inputs |
| softmax, no max shift | overflow | strict, large inputs (offset 100, scale 10) |
| layernorm, one-pass variance | cancellation | probe cancellation (mean 4096, variance 1/64) |
| layernorm, unbiased variance (M - 1) | wrong formula | strict, normal inputs |
| layernorm, epsilon 1e-6 for 1e-5 | wrong constant | strict, tiny inputs |
| rms_norm, epsilon outside the square root | wrong formula | strict, tiny inputs |
| col_l2_norm, epsilon 1e-5 for 1e-6 | wrong constant | strict, tiny inputs |
| row_sum, float16 accumulation | precision | strict, normal inputs |
| matmul, bfloat16 operands | precision | strict, normal inputs |
| causal_softmax, mask value -1e30 | finite sentinel | probe finite_floor (scores at -3.25e38) |
| col_max, running max seeded at -3e38 | finite sentinel | probe finite_floor |

## Findings

**Three of the seventeen bugs pass the original strict sweep.**
The stress probes alone catch them: the one-pass variance and both finite-sentinel bugs. A reviewer grading with the strict
sweep alone would accept all three. Each passes ordinary random inputs, which makes these the
mistakes most worth a dedicated test when a task is written.

**The layernorm epsilon bug fails one input profile.** Measured over every
strict case and probe: 1e-6 in place of 1e-5 fails only the tiny profile (scale 1e-3). With inputs
near 1 the wrong epsilon moves the output by less than the tolerance, so a checker without a
small-magnitude profile cannot tell the two apart. The rms_norm epsilon bug is caught by the tiny
profile and the mixed_scale probe; the col_l2_norm one also fails on normal inputs.

**Argmax tie-breaking is caught only by inputs with exact ties.** Random normal inputs almost
never tie. The last-index mutant fails the all-zero profile and the late_ties probe and passes
everything else.
On the strict sweep the argmax comparison is also loose: it uses a relative tolerance of 0.002,
which at column 511 accepts 510. The probe stage compares indices exactly.

**The simulator enforces operand dtype rules first.** A float32 matmul
operand paired with a bfloat16 one is refused by nc_matmul, and an arithmetic tensor_scalar
refuses a bfloat16 tile operand. Precision mutants therefore have to downcast both operands, as
the bfloat16 matmul mutant here does, to reach the numerical check at all.

## Limits of this audit

The simulator checks values, not speed. None of these checks would notice a kernel that is
correct but slow, uses more SBUF than a device allows, or fails the hardware compiler.
