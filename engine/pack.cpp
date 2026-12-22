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
