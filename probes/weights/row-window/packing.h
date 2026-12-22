#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

struct Row { uint32_t target, base; };
struct Block { uint16_t a[4], b[4], c[4]; };
static_assert(sizeof(Row) == 8 && sizeof(Block) == 24);

struct Layout {
    std::vector<Row> order;
    uint32_t packed;

    Layout(const uint16_t *w, uint32_t rows, uint32_t cols) {
        std::vector<Row> raw;
        for (uint32_t i = 0; i < rows; ++i) {
            uint32_t first = 255, last = 0;
            for (uint32_t j = 0; j < cols; ++j) {
                uint32_t exp = (w[size_t(i) * cols + j] >> 7) & 255;
                first = std::min(first, exp);
                last = std::max(last, exp);
            }
            if (last - first <= 15) order.push_back({i, first << 7});
            else raw.push_back({i, 0});
        }
        // Both rows of a SIMD group must take the same branch.
        if (order.size() % 2) {
            raw.push_back(order.back());
            order.pop_back();
        }
        packed = uint32_t(order.size());
        order.insert(order.end(), raw.begin(), raw.end());
    }

    size_t bytes(size_t cols) const {
        return packed * (cols / 16) * sizeof(Block) + (order.size() - packed) * cols * sizeof(uint16_t);
    }
};

inline uint16_t code(uint16_t word, uint32_t base) {
    return uint16_t((((word & 0x7fff) - base) << 1) | (word >> 15));
}

// Put the first three vectors in the low 12 bits of each word. The
// remaining vector is split across the three unused high nibbles.
inline void encode(Block *dst, const uint16_t *row, size_t cols, uint32_t base) {
    for (size_t i = 0; i < cols; i += 16) {
        for (size_t j = 0; j < 4; ++j) {
            auto p = row + i + j;
            uint16_t d = code(p[12], base);
            dst->a[j] = uint16_t(code(p[0], base) | (d << 12));
            dst->b[j] = uint16_t(code(p[4], base) | ((d & 0xf0) << 8));
            dst->c[j] = uint16_t(code(p[8], base) | ((d & 0xf00) << 4));
        }
        ++dst;
    }
}
