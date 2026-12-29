# Isolated prefill and context tests

RTX 3080 Ti, CUDA 13.5, sm_86. Run from the rewrite directory in PowerShell.

```powershell
.\tests\kv_boundary.cmd
.\trace\kv_boundary.exe
.\tests\parts.cmd
.\trace\parts.exe dense
.\trace\parts.exe experts
.\trace\parts.exe attention
.\trace\parts.exe hyper
.\trace\parts.exe scan
```

For CUDA memory checks, run each executable under
`compute-sanitizer --tool memcheck --error-exitcode 78`. Setting
`$env:PARTS_CHECK_ONLY='1'` runs two correctness rounds in parts.exe and skips
timing. Clear the variable before benchmarking.

## Context regression

Eight synthetic queries with disjoint learned selections and cutoff ties
needed 4,482 distinct KV groups at position 262,144. The old algorithm
pinned all of them to one epoch with only 4,096 slots. Once eviction ran out
of slots, resolve could consume an uninitialized slot index. The fix limits
each epoch to four queries and finishes reading them before reusing slots.
The trigger is selection overlap and window width. There is no special
threshold at 262,144.

The test compares windows of widths 1 through 8 to single-row attention,
using repeated synthetic KV segments. A separate flat prefill test checks
the selected groups, per-query masks and attention values against CPU
expectations for tied scores and constant values. Both paths passed at
262,143, 262,144, 262,145, 393,216, 524,288 and 1,048,576 tokens under
CUDA memcheck. These tests exercise kernels without loading a model.

## Paired timings

Each pair uses identical synthetic inputs. CUDA events measure the kernel
only. The harness alternates order, discards four warmups and reports
the median of 20 runs per variant. It compares output bytes on the first
and last rounds, including the final state for sweep. Negative percentages
mean less time.

| Kernel and change | First run, µs | Time change | Repeat |
|---|---:|---:|---:|
| tileMany, fixed K, QKV | 730.11 → 682.27 | −6.55% | −6.58% |
| tileMany, fixed K, attention projections | 451.58 → 421.89 | −6.58% | −6.62% |
| tileMany, fixed K, output | 236.54 → 229.87 | −2.82% | −2.99% |
| tileMany, fixed K, router | 116.74 → 114.69 | −1.75% | −1.77% |
| unpackExperts, IQ3_S only | 156.67 → 158.59 | +1.23% | −0.65% |
| expertIn, unroll 6 | 399.87 → 471.04 | +17.80% | +19.87% |
| expertOut, unroll 6 | 297.98 → 301.06 | +1.03% | 0.00% |
| attendMany, padded query, 1,024 groups | 1,001.47 → 999.94 | −0.15% | +0.10% |
| upMany, padded shared tiles, 960 rows | 116.74 → 101.38 | −13.16% | −13.69% |
| upMany, padded shared tiles, 1,280 rows | 157.70 → 136.56 | −13.40% | −13.11% |
| sweep, padded shared tiles, 127 rows | 58.37 → 55.30 | −5.26% | −6.12% |
| sweep, padded shared tiles, 1,280 rows | 518.14 → 468.99 | −9.49% | −7.89% |
| expertIn, full runs only | 404.48 → 407.55 | +0.76% | +0.14% |
| expertOut, full runs only | 295.94 → 313.34 | +5.88% | +5.90% |
| attendMany, relaxed launch bounds, 512 groups | 476.16 → 475.14 | −0.22% | +1.48% |
| attendMany, relaxed launch bounds, 1,024 groups | 880.13 → 880.64 | +0.06% | −0.10% |
| attendMany, relaxed launch bounds, 1,536 groups | 1,309.18 → 1,309.18 | 0.00% | −1.14% |

The hyperconnection result covers upMany alone. The expert cases use
16 experts with 8,192 routed entries in full 128-entry runs. The cost of
PCIe transfers, uneven routing and padded runs is outside these measurements.
Attention uses 480 queries and 512, 1,024 or 1,536 selected groups per list.
No end-to-end throughput result can be inferred from these timings alone.

## Combined build

The experimental path uses fixed K=2048 for large projections with 128-token
tiles and padded upMany and sweep kernels. The other experiments remain
test-only. Full-run variants assume all token IDs are valid and must
never receive padded input.

The comparison uses the cache-fixed build as baseline, standard MTP
with spec 4, a 262,144 context and no prefix reuse. Repeat from PowerShell
with the reserve set to 512 or 1536 for the test process.

```powershell
$env:SPEC='4'
$env:RES='512'
node tests/run.js HyperLLM.exe trace/combined.json --experimental --ctx 262144 prompt_code:64 prompt_chat:192 tokens_8000:192 long32768:192
```

Four alternating runs per build with the 512 MiB reserve gave these
median rates in tokens/s. All runs count, including a 5.1 s token gap
on the combined build during the third code fixture. Windows adjusted
the expert cache during these runs, so the differences include system load.

| Prompt length | Prefill baseline | Prefill combined | Decode baseline | Decode combined |
|---:|---:|---:|---:|---:|
| 1,651 | 1,757 | 1,884 | 60.8 | 76.9 |
| 8,000 | 5,014.5 | 5,221 | 122.9 | 148.8 |
| 32,768 | 5,445 | 5,360.5 | 129.5 | 129.4 |

With a 1,536 MiB test reserve, the order was baseline, combined,
combined, baseline. At 32,768 tokens, baseline prefill reached 5,847 and
5,463 tokens/s. The combined build reached **6,036** and **5,382** tokens/s
(5.429 and 6.089 s), with decode at 136.6 and 130.2 tokens/s. The combined
8,000-token runs reached 5,632 and 5,647 tokens/s. All 640 generated token
IDs per suite matched across the 12 runs. The monitor settings were unchanged.

## Runtime reserve regression

The comparisons above predate the runtime reserve fix. The engine now
uses the configured VRAM target while active and idle, including changes
from the live monitor. It releases at most eight 64 MiB blocks per check,
aiming one block past the target. Growth requires two seconds of spare
capacity and leaves at least two blocks above the target at the time of
the decision. Headroom can still dip while Windows changes its budget,
or when workspace requirements or the host RAM floor limit eviction.

Run `./tests/reserve.ps1` in PowerShell 7 with the GPU available. It starts
its own engine, raises the target from 512 to 2,048 MiB during an 8K
request, resets it, checks recovery and verifies every expert on exit.
In the live test, reported headroom reached 2,120 MiB, the 192 generated
tokens matched the baseline, and all 10,240 expert contents and locations
passed verification.

## Final opt-in build

With a 512 MiB reserve, a 262,144 context and standard MTP spec 4, one
pass per mode produced these rates in tokens/s. The experimental path
also overlaps the first draft with target expert exchange. Both modes
returned the same 1,920 token IDs and reused no prompt tokens.

| Fixture | Default prefill | Experimental prefill | Default decode | Experimental decode |
|---|---:|---:|---:|---:|
| prompt_code:512 | 187 | 196 | 183.6 | 184.3 |
| prompt_chat:512 | 2,598 | 2,539 | 166.9 | 169.7 |
| tokens_8000:512 | 5,489 | 5,404 | 156.0 | 156.3 |
| long32768:384 | 5,874 | 5,851 | 159.0 | 161.1 |

Expert fetches measured 18.66 and 18.17 MiB per token respectively. The
two runs had different available VRAM, so the small timing differences
cannot be attributed solely to the switch. During a busier earlier test
the combined path fell below 100 tokens/s on some fixtures.
