# Real speed on ff2830c (no taskpolicy/nice) and main comparison [M]

Build A main 08b67cf: ix sha256 b375bb458641dbfd3ddaa76c675eec726780f01ba47cc693b6533acb4a772db5,
metallib 3217f349e4668ebc6de3f9074484ab1e7e4963cf9292e0c81f087347d7172251.
Build B ff2830c: ix sha256 55620bfbb42286349bafbf5aa535e819eeaf3b56df549bb4604444dea2592238,
metallib ed5195c59614f82a3e604bc92e1f1ef5c2f190c1402796cb3196357e287cae3b.
Both read the same Instruct head_table/packed/draft_head (hashes in build_info.json). No taskpolicy/nice
on engine runs; default ixprobe CPU limit; nominal preflight before every run.

## Greedy T=0 ABBA main 08b67cf vs ff2830c
14 prompts, RedHat, 128 requested (127 decode tokens/run), ABBA on even prompts/BAAB on odd prompts,
56/56 clean=1, same tokens all 4 runs of every prompt, encoding median 1.30 ms (min 1.20 max 2.50).
A: 3556 tokens / 26.270 s decode wall = 135.36 tok/s (GPU 25.061 s).
B: 3556 tokens / 26.265 s decode wall = 135.39 tok/s (GPU 25.048 s).
B vs A decode wall -0.02%, GPU -0.05%; PASS <= +2%. Evidence `probes/results/speed-abba-main/`.

## T=0.7 and T=1.0 on ff2830c, three seeds per prompt
14 prompts x 2 T x seeds 12345,12346,12347 (same seeds both T) = 84/84 clean=1; two unclean
default-CPU attempts (other_cpu 61.5%/68.9%) preserved and repeated same tag/order clean=1.
T=0.7: 5334 tokens / 42.319 s = 126.04 tok/s (GPU 40.237 s, enc med 1.30 ms).
T=1.0: 5334 tokens / 44.345 s = 120.29 tok/s (GPU 42.173 s, enc med 1.20 ms).
T=0 from ABBA B: 135.39 tok/s.
Per-prompt mean tok/s T0.7/T1.0: he0 134.6/159.7, he1 170.6/130.0, he2 128.3/101.5,
he3 140.1/131.2, mt121 118.9/113.5, mt122 121.8/124.7, mt123 107.0/116.2, mt124 180.5/182.2,
mt125 108.7/107.9, mt126 127.1/127.0, mt127 141.4/126.0, mt128 111.3/98.4, mt129 107.9/116.5,
mt130 124.1/105.7. Evidence `probes/results/sample-speed-noprio/`.
The earlier 108.3/98.7/95.8 series was run under taskpolicy/nice and is withdrawn as user speed.

To repeat it, use a fresh worktree: the scripts delete earlier results with the same names. Put both builds with their tables into
`probes/.bin/speed-main` and `probes/.bin/speed-cand`, then:

```sh
export MODEL=.../Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors IX_DRAFTER=.../Inkling-2-Mini-speculator.dflash2/model.safetensors  # RedHatAI
python3 probes/sample-dist/run_abba.py
python3 probes/sample-dist/run_speed_seeds.py
```

After the runs, only the local paths in these two scripts were changed.
