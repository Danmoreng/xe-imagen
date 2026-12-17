# EmbeddingGemma 2 CPU comparison

## Second CPU pass on the same host

The target is warm median latency below 7 ms for short text and below 1000 ms for the 1024×1024 pattern. These are batch-one measurements. No query or embedding cache is used. See the first pass below for inputs and measurement boundaries.

* Compare the previously deployed native worker (SHA-256 `2013449e111b55f04c9a2aa82cd3618f27db72190710c1566944cd3c30c35a8e`) at four threads with the new Release executable at four and six threads, in all six permutations of that order. Pin each driver and child to CPUs 2–5 or 0–5 respectively using Linux scheduling affinity, and set `OMP_NUM_THREADS` to match. These CPUs have distinct physical core IDs. Worker parallelism defaults to at most six threads and respects lower OpenMP and affinity limits at startup.
* Ryzen 5 7600, GCC 12.5, `amd-pstate-epp`, powersave governor, balance_performance preference. No fixed clock. DRAM configuration and effective bandwidth were not measured. llama.cpp vectors are frozen references from the previous comparison. No timing claims about newer upstream versions.
* Timings are median / p95 milliseconds, with one warm measurement per image per round. The p95 across six measurements is descriptive only. The first request includes launching a new worker with warm files and cached verification.

| Request | Count per build | Previous, 4 | New, 4 | New, 6 | Speedup vs previous |
|---|---:|---:|---:|---:|---:|
| Short text | 288 | 9.07 / 11.35 | 8.02 / 9.83 | 6.89 / 7.92 | 1.32× |
| Long text | 18 | 399.40 / 423.51 | 329.03 / 344.51 | 236.45 / 269.56 | 1.69× |
| Repeated space and a | 6 | 174.67 / 210.54 | 150.33 / 151.84 | 108.98 / 109.78 | 1.60× |
| Repeated !a | 6 | 414.66 / 435.60 | 343.12 / 344.79 | 254.54 / 266.11 | 1.63× |
| Digits | 6 | 399.40 / 409.59 | 329.03 / 330.87 | 236.45 / 262.11 | 1.69× |
| Six-image mix | 36 | 1350.11 / 1880.93 | 1035.37 / 1429.50 | 728.75 / 1009.09 | 1.85× |
| 384×384 | 6 | 375.03 / 415.15 | 301.13 / 305.57 | 211.68 / 228.38 | 1.77× |
| 768×512 | 6 | 980.24 / 991.84 | 775.12 / 782.78 | 538.26 / 550.04 | 1.82× |
| 512×768 | 6 | 978.91 / 1016.34 | 767.51 / 777.34 | 534.85 / 549.63 | 1.83× |
| 1024×1024 | 6 | 1696.46 / 1732.58 | 1297.48 / 1336.17 | 911.32 / 915.69 | 1.86× |
| 1023×643 | 6 | 1874.51 / 1893.03 | 1426.35 / 1446.67 | 1006.72 / 1032.10 | 1.86× |
| Gallery PNG | 6 | 1750.41 / 1766.54 | 1339.94 / 1352.22 | 943.87 / 986.91 | 1.85× |
| first query | 6 | 56.66 / 64.90 | 56.82 / 104.85 | 56.18 / 75.56 | 1.01× |
| first image | 6 | 434.26 / 456.06 | 375.22 / 379.58 | 284.87 / 300.56 | 1.52× |

The short list is unchanged. The long cases are 384 repetitions of `" a"`, 384 of `"!a"` and 76 of `"1234567890"` respectively. The private gallery case uses the first visible image by ID. The mix contains all six timed image cases.

### Implementation and quality contract

The CPU backend rounds the common input once for Q/K/V and once for the two feed-forward projections. Its BF16 kernel processes 64 input rows by 16 output channels in cache blocks. There is also an AVX2 projection path. Attention, GELU and patch acceleration dispatch on AVX-512F independently of AVX-512 BF16. The GPU backend inherits sequential projection dispatch.

The optimized attention kernel uses groups of eight queries and 16 keys, FP32 fused multiply-add, and vector softmax with range reduction and a degree-six polynomial. Local attention skips whole panels outside the union of the query windows and masks individual boundaries. The full network, learned BF16 weights, model input and pooling rules are unchanged. This pass evaluates numerical agreement and retrieval quality. It does not promise identical bytes to the first pass.

* On the original 30 text and 16 image inputs, all new four- and six-thread vectors agreed byte for byte. Against the previous native build, 23 text vectors and no image vectors were byte-identical. Minimum cosine was 0.999985 for text and 0.999980 for images. All 28 gallery queries retained their first result and top-ten membership. Maximum absolute score difference was below 0.000497. Re-encoding both sides of the separate 16-image corpus retained all first results and at least nine of ten matches per query.
* Minimum cosine against the pinned AVX2 llama.cpp build was 0.999959 for text and 0.999989 for images. Against the tuned build it was 0.999979 and 0.999991. Both comparisons retained all first results on the 69-entry gallery. The whitespace near tie described below remained for the AVX2 comparison on the 16-image corpus. Across both reference builds and both corpora the maximum score difference was below 0.000782.
* A separate check used 44 additional queries and 12 more gallery images. The 69-entry gallery retained all 44 first results and all top-ten sets, including when substituting the 12 re-encoded images in memory. Among those 12 images alone (eight distinct vectors), two groups of repeated images swapped places at the cutoff. Two queries retained nine and eight of ten entries respectively, with a maximum original score gap of 0.000164. No first result changed. These checks measure numerical and ranking agreement on this sample, not relevance on an independently labeled dataset.

A separate short-query A/B test rejected explicit weight prefetch. With 480 warm queries per variant and six pinned cores, the median increased from 6.98 to 7.29 ms. With six threads and the OS free to place them on all twelve logical CPUs it increased from 6.95 to 7.29 ms. The main six-round median meets the short-text target with little headroom. One round had a median of 7.02 ms and individual queries can exceed 7 ms.

The release and ASan/UBSan builds each passed the 26-test suite and the real-model CPU smoke test. Additional forced dispatch checks on the same host used AVX2 and AVX-512F without BF16 dot products on two text inputs and one 1024² image. Cosine to the pinned AVX2 llama.cpp build exceeded 0.99999 in each case. This does not constitute a performance measurement on older processors.

## First pass on four cores

The gallery worker uses four threads. This benchmark measures synchronous requests to a single worker on a Ryzen 5 7600. It covers tokenization or PNG decoding through receipt of all 768 FP32 components. It excludes HTTP, SQLite ranking and image generation.

### Reproducing the workload

* Use the pinned BF16 model pair from the [native embedding plan](../docs/NATIVE-EMBEDDING-PLAN.md). Compare Release builds of the old gallery worker (b12867a, llama.cpp ac8e1694d837b11ed0aab944a6a2eee34b9c4d80, GGML_NATIVE=OFF, AVX2/FMA, OpenMP off), the original native worker (b47ae27) and this revision. For the tuned comparison, rebuild ggml-cpu from the same llama.cpp tree with GGML_NATIVE=ON (verified -march=native) and GGML_OPENMP=OFF, then relink only that archive into the old worker. Use the same model directory, warm page cache and cached checksum verification.
* Pin the driver and its children to four physical cores (Linux CPUs 2–5 here). Start one process at a time with an AF_UNIX SOCK_SEQPACKET socket as stdin. Run `xe-imagen gallery-worker MODEL_DIR query` for text or replace `query` with `cpu` for PNGs. Send the UTF-8 bytes or absolute path as a single packet without a terminator. Time send through receive with a monotonic clock. Require exactly 3072 bytes. Close and wait for exit after each list.
* Run the original native worker once for parity and indicative timings. Use all six permutations of the three competing builds in lexicographic order of labels (llama, native, tuned), with fresh workers per modality. Time the first request separately from just before process launch (`cat` or the 384² pattern). Rotate each warm list left by the round number, starting at one. Use the same input order for all three builds. The first round also checks additional inputs after the timed list.
* Short text uses the following JSON array three times per round. Append three long queries consisting of 384 repetitions of `" a"`, 384 of `"!a"` and 76 of `"1234567890"`. This yields 288 short and 18 long requests per build.

```json
["cat","schwarzer Hund im Schnee","こんにちは世界 🏔️","  whitespace \t\n\n end   ","<bos><|image><eos>","▁foo Ä é Ночь","猫と赤い車","a red car","woman portrait","green landscape","forest","mountain","night sky","水彩画 海辺","في المدينة","🦄\u200d💫\udbff\udfff"]
```

* Use RGB8 PNGs with zero-based coordinates and channels `(x, y, floor(x/(i+1))*y) mod 256`. Sizes in index order are 384×384, 768×512, 512×768, 1024×1024, 257×489, 1×1, 980×350, 503×503, 640×320, 234×111, 1023×643 and 475×986. Append four real gallery PNGs ordered by ID. Time indices 0, 1, 2, 3, 10 and 12. The last case is private and can be replaced for a local paired run.
* Verify every repeated response against the first response for that build and input. Compare bytes against b47ae27, then compute norms, cosine similarities and dot products in FP64 against llama.cpp. Check all 16 images and 30 text inputs, including two worker-only stress cases (`" a"` repeated 560 and 1014 times). Exclude these two from the 28 gallery queries.

### Results on Ryzen 5 7600, GCC 12.5

Latency in milliseconds, warm unless marked first. Values are median / p95, with linear interpolation for percentiles. The original native build has only one round, so only its median is shown. Cold filesystem access was not measured.

| Workload | Original native | llama.cpp AVX2 | llama.cpp tuned | Optimized native |
|---|---:|---:|---:|---:|
| Short text | 27.41 | 18.86 / 22.98 | 13.89 / 15.93 | 9.14 / 11.18 |
| Long text | 1544.83 | 924.59 / 944.82 | 626.09 / 635.95 | 399.01 / 420.57 |
| Six-image mix | 5378.13 | 2542.62 / 3406.73 | 1427.18 / 2053.07 | 1333.25 / 1864.04 |
| 1024×1024 | 6982.50 | 3131.28 / 3140.01 | 1816.04 / 1833.94 | 1690.81 / 1694.27 |
| First text request | 88.52 | 248.17 / 287.07 | 246.90 / 249.60 | 58.00 / 60.20 |
| First image request | 1143.06 | 1237.46 / 1256.33 | 870.31 / 878.97 | 434.34 / 438.42 |

Total warm request times per round in seconds. Each row for a build contains 48 short queries, three long queries and six images. Timing the first request separately includes process startup.

| Round | Worker | Short | Long | Images |
|---|---|---:|---:|---:|
| 1 | llama | 0.978 | 2.262 | 14.459 |
| 1 | tuned | 0.668 | 1.511 | 8.331 |
| 1 | native | 0.453 | 1.020 | 7.645 |
| 2 | llama | 0.945 | 2.304 | 14.395 |
| 2 | tuned | 0.671 | 1.510 | 8.353 |
| 2 | native | 0.449 | 0.984 | 7.620 |
| 3 | llama | 0.905 | 2.253 | 14.475 |
| 3 | tuned | 0.666 | 1.508 | 8.364 |
| 3 | native | 0.450 | 0.987 | 7.618 |
| 4 | llama | 0.921 | 2.256 | 14.296 |
| 4 | tuned | 0.725 | 1.512 | 8.325 |
| 4 | native | 0.453 | 0.988 | 7.616 |
| 5 | llama | 0.904 | 2.259 | 14.469 |
| 5 | tuned | 0.669 | 1.507 | 8.227 |
| 5 | native | 0.450 | 0.981 | 7.629 |
| 6 | llama | 0.914 | 2.256 | 14.480 |
| 6 | tuned | 0.685 | 1.506 | 8.294 |
| 6 | native | 0.451 | 0.993 | 7.619 |

The warm image totals for AVX2, tuned and optimized native were 86.57 s, 49.89 s, 45.75 s.

### Numerical checks

All 30 text and 16 image vectors matched the original native worker byte for byte. Maximum unit norm error was below 1.4e-8. Minimum cosine to the shipped llama.cpp implementation was 0.99996085 for text and 0.99996921 for images. The 28 queries against 69 visible gallery entries retained all first results and at least nine of ten results per query. Maximum absolute score difference was 0.000580 or less.

On the separate 16-image corpus, 27 of 28 first results matched llama.cpp. A whitespace query (384 pairs of spaces) exchanged the 1×1 pattern and the 384² pattern, separated by 0.0000583 in the reference scores. This near tie was already present in b47ae27. Maximum score difference with both encoders replaced was below 0.000828 and minimum top-ten overlap was nine.

Against tuned llama.cpp, minimum cosines were 0.99997242 for text and 0.99997922 for images. All 28 first results agreed on both corpora. The maximum absolute score difference was below 0.000942.

The AVX-512 BF16 path packs attention keys by head, processes four queries at once and uses aligned BF16 inputs for projection. GELU reuses the scalar function at binary16 input values. The softmax exponent uses FP64 range reduction. Comparing 10,240,000 deterministic samples across the intervals [−16, 0] and [−104, 0] against local scalar expf gave zero differing FP32 outputs. This is a sample on one platform. Other processors, compilers and math libraries can produce different rounding and timings.
