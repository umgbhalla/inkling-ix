// Offline: store a BF16 matrix in 12 bits per value where that loses nothing, and check every value (build_packed.py).
#include "../probes/weights/row-window/packing.h"
#include <cstring>

// Returns the number of packed rows, or -1 when a decoded value differs from its source.
extern "C" int pack_lossless(const uint16_t *x, unsigned rows, unsigned cols, uint16_t *store, Row *map) {
    if (rows % 2 || cols % 16) return -1;
    Layout plan(x, rows, cols);
    auto blocks = reinterpret_cast<Block *>(store);
    auto raw = reinterpret_cast<uint16_t *>(blocks + size_t(plan.packed) * (cols / 16));
    std::vector<bool> seen(rows);
    for (unsigned r = 0; r < rows; r++) {
        const Row info = plan.order.at(r);
        if (info.target >= rows || seen[info.target]) return -1;
        seen[info.target] = true;
        map[r] = info;
        const uint16_t *src = x + size_t(info.target) * cols;
        if (r >= plan.packed) {
            std::memcpy(raw + size_t(r - plan.packed) * cols, src, cols * 2);
            continue;
        }
        auto dest = blocks + size_t(r) * (cols / 16);
        encode(dest, src, cols, info.base);
        for (unsigned j = 0; j < cols; j++) {
            const Block b = dest[j / 16];
            const unsigned k = j % 4;
            const unsigned enc[] = {b.a[k] & 4095u, b.b[k] & 4095u, b.c[k] & 4095u,
                                    (b.a[k] >> 12) | ((b.b[k] >> 8) & 0xf0u) | ((b.c[k] >> 4) & 0xf00u)};
            const unsigned e = enc[j % 16 / 4];
            if ((e >> 1) + info.base + ((e & 1) << 15) != src[j]) return -1;
        }
    }
    return int(plan.packed);
}

// Lane records for the short verification GEMM. Each record holds adjacent
// output rows, then the rows one fragment below, for both halves of K.
// A whole group uses the same format. Even eligible rows in a partial
// final tile stay raw. See probes/weights/head-window/Fragment.lean.
extern "C" int pack_lanes(const uint16_t *x, unsigned rows, unsigned cols, uint16_t *store, Row *map) {
    if (!rows || !cols || rows % 16 || cols % 16) return -1;
    Layout plan(x, rows, cols);
    const unsigned packed = plan.packed / 16 * 16;
    std::vector<bool> seen(rows);
    for (unsigned i = 0; i < rows; ++i) {
        map[i] = plan.order[i];
        if (map[i].target >= rows || seen[map[i].target]) return -1;
        seen[map[i].target] = true;
    }
    uint16_t *dst = store;
    for (unsigned g = 0; g < rows; g += 16) {
        for (unsigned b = 0; b < cols; b += 16) {
            for (unsigned lane = 0; lane < 32; ++lane) {
                const unsigned k = b + lane % 8 / 2 + lane / 16 * 4;
                const unsigned r = g + lane % 2 * 2 + lane / 8 % 2 * 4;
                uint16_t words[8];
                for (unsigned i = 0; i < 8; ++i) {
                    Row row = map[r + i / 2 % 2 * 8 + i % 2];
                    uint16_t v = x[size_t(row.target) * cols + k + i / 4 * 8];
                    words[i] = g < packed ? code(v, row.base) : v;
                }
                if (g < packed) {
                    for (unsigned i = 0; i < 6; ++i) {
                        unsigned nibble = (words[6 + i % 2] >> (4 * (i / 2))) & 15;
                        dst[i] = uint16_t(words[i] | (nibble << 12));
                    }
                    dst += 6;
                } else {
                    std::memcpy(dst, words, sizeof(words));
                    dst += 8;
                }
            }
        }
    }
    // Invert the lane mapping independently. Visit every source column
    // in row order and check the final bytes, including the raw suffix.
    for (unsigned r = 0; r < rows; ++r) {
        const Row row = map[r];
        const uint16_t *src = x + size_t(row.target) * cols;
        for (unsigned c = 0; c < cols; ++c) {
            unsigned lane = (r % 4) / 2 + (c % 4) * 2 + (r % 8) / 4 * 8 + (c % 8) / 4 * 16;
            unsigned slot = r % 2 + (r % 16) / 8 * 2 + (c % 16) / 8 * 4;
            size_t record = (size_t(r / 16) * (cols / 16) + c / 16) * 32 + lane;
            if (r >= packed) {
                size_t prefix = size_t(packed) * (cols / 8);
                if (store[prefix * 6 + (record - prefix) * 8 + slot] != src[c]) return -1;
                continue;
            }
            const uint16_t *p = store + record * 6;
            unsigned j = slot % 2;
            unsigned v = slot < 6 ? p[slot] & 4095u :
                (p[j] >> 12) | ((p[j + 2] >> 8) & 240u) | ((p[j + 4] >> 4) & 3840u);
            if ((v >> 1) + row.base + ((v & 1) << 15) != src[c]) return -1;
        }
    }
    return int(packed);
}
