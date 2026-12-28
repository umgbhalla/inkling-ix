"""Make disposable kernel copies for cut-check from main engine/kernels.

Only build/kern/*.metal (and common.h for the chunk512 lab) copies are changed.
No engine sources are modified.
"""
import os
import pathlib
import shutil
import sys

src, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
if out.exists():
    shutil.rmtree(out)
out.mkdir(parents=True)
for f in sorted(src.glob("*.metal")):
    shutil.copy2(f, out / f.name)
# Include resolves beside the kernel copy first, so this also changes RING for the chunk512 lab.
shutil.copy2(src / "common.h", out / "common.h")

# Form 1 (prompt-tile64): same 16-chain template, new shape R=8 rows, T=64 tokens.
# Threadgroup partials: 16 * (8/8) * (64/8) * 32 * 8 B = 32,768 B.
with (out / "dense.metal").open("a") as f:
    f.write(
        "\ntemplate [[host_name(\"gemm_prompt8x64\")]] kernel void gemm_chains<8, 64>(\n"
        "    device const bfloat *, device const float *, device float *, constant GemmArgs &, uint2, uint, uint);\n"
    )

# Lab head and stay kernels.
head_matrix = pathlib.Path(__file__).resolve().parent / "head_matrix.metal"
if head_matrix.exists() and "head_screen_matrix" not in (out / "head_screen.metal").read_text():
    shutil.copy2(head_matrix, out / head_matrix.name)
stay = pathlib.Path(__file__).resolve().parent / "stay_controller.metal"
if stay.exists():
    with (out / "stream.metal").open("a") as f:
        f.write("\n" + stay.read_text())
attention_team = pathlib.Path(__file__).resolve().parent / "attention_team_variants.metal"
if attention_team.exists():
    shutil.copy2(attention_team, out / attention_team.name)

if os.environ.get("CUT_CHUNK512") == "1":
    common = (out / "common.h").read_text()
    old_ring = "constant uint RING = 1024 + 256;"
    assert common.count(old_ring) == 1
    (out / "common.h").write_text(common.replace(old_ring, "constant uint RING = 1024 + 512;"))

    old_setup = """    // The router picks distinct experts for each token. Each (token, expert)
    // therefore owns a nibble: a presence bit and the three-bit slot.
    // Pack eight tokens per word, up to 256 tokens in a chunk.
    threadgroup atomic_uint slots[32][128];
    uint blocks = (a.x + 7) / 8;
    for (uint b = 0; b < blocks; b++) atomic_store_explicit(&slots[b][e], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = e; i < a.x * 8; i += 128) {
        uint token = i / 8, slot = i % 8, expert = ids[token * a.y + slot];
        if (expert < 128) {
            uint bits = (8u | slot) << (4 * (token % 8));
            atomic_fetch_or_explicit(&slots[token / 8][expert], bits, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint users = 0;
    for (uint b = 0; b < blocks; b++) {
        uint choices = atomic_load_explicit(&slots[b][e], memory_order_relaxed);
        users += popcount(choices & 0x88888888u);
    }"""
    new_setup = """    // Presence bit per (token, expert): 512 tokens pack into 16 words/expert (8 KiB).
    threadgroup atomic_uint bits[16][128];
    uint blocks = (a.x + 31) / 32;
    for (uint b = 0; b < blocks; b++) atomic_store_explicit(&bits[b][e], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = e; i < a.x * 8; i += 128) {
        uint token = i / 8, slot = i % 8, expert = ids[token * a.y + slot];
        if (expert < 128)
            atomic_fetch_or_explicit(&bits[token / 32][expert], 1u << (token % 32), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint users = 0;
    for (uint b = 0; b < blocks; b++)
        users += popcount(atomic_load_explicit(&bits[b][e], memory_order_relaxed));"""
    old_consume = """    // Consume the lowest occupied nibble first to preserve token order.
    uint k = 0;
    for (uint b = 0; b < blocks; b++) {
        uint choices = atomic_load_explicit(&slots[b][e], memory_order_relaxed);
        while (choices) {
            uint shift = ctz(choices) & ~3u;
            uint token = b * 8 + shift / 4, slot = (choices >> shift) & 7;
            choices &= ~(15u << shift);"""
    new_consume = """    // Consume the lowest token first to preserve token order.
    uint k = 0;
    for (uint b = 0; b < blocks; b++) {
        uint choices = atomic_load_explicit(&bits[b][e], memory_order_relaxed);
        while (choices) {
            uint token = b * 32 + ctz(choices);
            choices &= choices - 1;
            uint slot = 0;
            for (uint s = 0; s < 8; s++) if (ids[token * a.y + s] == e) { slot = s; break; }"""
    for name in ("plan.metal", "moe.metal"):
        text = (out / name).read_text()
        assert text.count(old_setup) == 1, name
        assert text.count(old_consume) == 1, name
        text = text.replace(old_setup, new_setup).replace(old_consume, new_consume)
        (out / name).write_text(text)
