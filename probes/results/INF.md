# GAP-INF-01 / GAP-INF-02 — mbx and disk budget

Machine: Apple M4 Max, macOS 26.5.2, 926 GiB volume; scratch `/private/var/folders/.../T/opencode/ix-gaps`. Date: 2026-12-21. Tags [M]/[S]/[E].

## GAP-INF-01 — mbx (mr-boxington) on this workspace layout + many worktrees

Status: closed (works on macOS arm64; cache hits across 3 worktrees measured).

- Repo: https://github.com/jdx/mr-boxington ; licence MIT [S gh API]. Release tested: `v2.5.1` (2026-12-21), asset `mbx-aarch64-apple-darwin.tar.gz`, 7,433,142 bytes, sha256 `26b5f4472faa71fa61f31fe9757d246e66361fac634b9caeec91025d76e1a612` (matches `SHA256SUMS`) [M].
- Docs [S docs/installation.md]: release binaries cover Linux x86-64/ARM64, macOS Apple Silicon, Windows; restore via APFS reflink (fallback hardlink/copy); `cargo install mbx --locked` from source requires Rust 1.91+.
- `mbx --version` -> `mbx 2.5.1` [M]. `mbx doctor` with scratch `MBX_CACHE_DIR` and `MBX_TARGET_ROOT`: cargo/rustc 1.97.0 OK; cache writable; APFS cloning supported for managed targets and workspace target; `config: 45.0 GiB budget, automatic gc enabled, managed targets enabled`; warnings: (1) temp-volume atime not refreshed -> cleanup by last-use skipped (enable atime updates or rely on size/age rules; normal data volume likely fine), (2) plain Cargo not shimmed because explicit `mbx build` was used (`mbx setup`/mise shim installs wrapper) [M].
- Worktree test: 3-crate Cargo workspace `a <- b`, `a <- c` with external dep `itoa` (4 compile units: itoa, a, b, c); git repo + 3 detached worktrees (`mbx-test`, `mbx-wt2`, `mbx-wt3`), each built with `mbx build` (scratch cache) [M]:
  - first build (cold): `0 hits, 0 misses, 4 not looked up; 338.0 KiB stored locally`, wall 0.30 s
  - worktree 2: `4 hits, 0 misses; 0 B stored locally`, wall 0.16 s
  - worktree 3: `4 hits, 0 misses; 0 B stored locally`, wall 0.15 s
  - `mbx explain --last` in wt3: `results: 4 hit`, `no cache misses were recorded`
  - disk after test: cache 1.3 MiB, managed targets 1.7 MiB (reflinks share store objects) [M].
- Layout compatibility: workspace `target/` becomes a symlink to managed target dir; unchanged cross-worktree path keys; works with nested crate dirs and path deps; no daemon; 14 worktrees should simply add small target entries (mostly reflinks) with shared cache [M/E]. Use `mbx build` explicitly or install shims (`mbx setup`/mise option) so plain `cargo` wraps; explicit `mbx <cmd>` passes through Cargo args.
- Caveat for swarm: `mbx doctor` showed 45.0 GiB default budget on this machine; set explicit budget (e.g. `gc.max_total_size 50GiB`) and monitor `mbx gc --dry-run`; temp filesystem had atime limitation. `mbx` is not currently on PATH; release binary in scratch or install to `~/.cargo/bin`/mise when adopting. No repo changes made.

## GAP-INF-02 — Disk budget

Status: closed (budget table; actual per-project build artifacts still small because repo has no engine code yet).

Measurements [M]: at session start `df -h /System/Volumes/Data`: 926 GiB size, 565 GiB used, 322 GiB available. After all scratch downloads/builds (16 GiB scratch; Lean toolchain+Mathlib cache+partial build = 13.3 GiB; Kani rustup 1.1 GiB; Aeneas/Charon 0.76 GiB; Verus 0.17 GiB; rest `probes/results` etc.): 300 GiB available (587 GiB used). Free disk drop 322 -> 300 GiB is from scratch, not repo.

| Item | Size | Basis | Notes |
|---|---:|---|---|
| Free disk now / at start | 300 / 322 GiB | [M] df | 50 GiB reserve policy per plan => usable budget ~250 GiB |
| Base safetensors | 19.5 GB | [S spec] | HF Base `thinkingmachines/Inkling-2-Mini-Base` sha b733a3f...; deleted after repack decision D13 |
| Base packed weights | ~19 GB | [E] plan | 16 KB aligned repack; original deleted after hash verify |
| FAST packs | ~4 GB | [E] plan | |
| Instruct (D5) + pack (if downloaded) | ~20 GB + ~20 GB transient | [E] plan | optional; skip unless D5 |
| DSpark `mtp.safetensors` | 0.64 GB | [S plan] | HF-I |
| FineWeb pinned shard (`sample/10BT/000_00000.parquet`) | 2.15 GB (2,147,292,183 B) | [S] HF API LFS metadata | 2 shards 4.3 GB if needed |
| GF capture store | ~19 GB | [E] plan | cap/LRU; captures are measured later by ix-trace |
| Prefix snapshots | ~3.4 GB per 100K tokens | [E] plan | LRU evict; grows with context tier |
| Dictionary-learning activation buffers | 50–150 GB | [E] plan | largest risk; quota-cap; never overlap benchmark |
| Tuned-lens statistics | ~4 GB | [E] plan | |
| Lean 4.37.0 toolchain (shared) | 3.3 GiB | [M] du | scratch ELAN_HOME |
| FloatLib+Mathlib workspace (one project) | 10 GiB: Mathlib packages 7.6 GiB (mathlib 7.2 + deps 0.4) + FloatLib build 2.4 GiB at 92.5% | [M] du | `lake exe cache get` 1m58s; build >7 min; per extra clone of Mathlib 7.6 GiB if not shared |
| TorchLean extra workspace (if used) | ~8–12 GiB | [E] | same Mathlib rev b19a33db3379; could share packages/cache |
| Verus / Kani / Charon+Aeneas / Anneal tools | 0.17 + 0.46 + 1.1(optional rustup) + 0.76 + 0.12 GiB | [M] du scratch | optional host proof tooling |
| Rust cargo target per worktree (engine) | ~2–6 GB each [E], shared via mbx cache | [E] | mbx default budget 45 GiB [M]; set explicit `gc.max_total_size`; collect on checkout removal |

Projected steady-state (no activation buffers, one Lean workspace): 19.5+19+4+0.64+2.15+19+3.4+4 = 71.7 GB (call it ~72 GB) + Lean 3.3 GiB + 10 GiB + mbx 45 GiB budget = ~130 GB worst if mbx fills; with 50 GiB reserve => ~180 GB < 300 GiB free by ~120 GiB margin [E]. With 150 GB activation buffers peak: 72+150+13+45+50 = 330 GB > 300 GiB free -> must quota-cap activation buffers or evict captures/prefixes; set activation cap ≤ 60–80 GB (leaving ≥50 GiB free) and check `free - 50 GiB` before jobs. If TorchLean proof work runs in parallel, reserve another ~10–20 GiB per concurrent Lean worktree or share Mathlib [E].

Recommended quotas: `ix-jobs` pre-start check `projected <= free - 50 GiB`; capture store 25 GB LRU; activation buffers 80 GB cap; snapshots 15 GB LRU; mbx `gc.max_total_size=50GiB`; one shared `ELAN_HOME`/Mathlib clone; prune scratch 16 GiB after experiments (`rm -rf` scratch) [M/E].
