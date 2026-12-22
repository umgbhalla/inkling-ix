// IxSpec.BlockCode.encode/decode, transposed into raw bytes and packed deltas.
// The caller supplies complete blocks. Never convert a BF16 word to a float.
#include <stdint.h>
#include <stddef.h>

#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "Blockpack requires a little-endian host"
#endif

enum { BLOCK = 64, GROUP = 65536 };

static unsigned exponent(uint16_t x) {
    return (x >> 7) & 255;
}

// Output: one descriptor per block, then the variable length payload.
// Reserve (4 + 128) bytes per block. Return the actual byte count.
size_t pack_group(const uint16_t *src, size_t blocks, uint32_t *out) {
    if (!blocks || blocks > GROUP) return 0;
    uint8_t *payload = (uint8_t *)(out + blocks);
    size_t used = 0;
    for (size_t b = 0; b < blocks; b++, src += BLOCK) {
        unsigned top = 0, bottom = 255;
        for (int i = 0; i < BLOCK; i++) {
            unsigned e = exponent(src[i]);
            if (e > top) top = e;
            if (e < bottom) bottom = e;
        }
        // top - e <= top - bottom < 2^width (including width zero).
        unsigned width = 0;
        for (unsigned range = top - bottom; range; range >>= 1) width++;
        out[b] = top | (width << 8) | ((uint32_t)(used / 8) << 12);

        uint8_t *raw = payload + used;
        uint8_t *deltas = raw + BLOCK;
        unsigned bits = 0, pending = 0;
        for (int i = 0; i < BLOCK; i++) {
            raw[i] = ((src[i] >> 8) & 128) | (src[i] & 127);
            bits |= (top - exponent(src[i])) << pending;
            pending += width;
            if (pending >= 8) {
                *deltas++ = (uint8_t)bits;
                bits >>= 8;
                pending -= 8;
            }
        }
        used += BLOCK + 8 * width;
    }
    return blocks * sizeof(*out) + used;
}

// Validate every offset and field before using it. Reject gaps and trailing bytes.
int unpack_group(const uint32_t *in, size_t size, size_t blocks, uint16_t *dst) {
    if (!blocks || blocks > GROUP || size < blocks * sizeof(*in)) return 0;
    const uint8_t *payload = (const uint8_t *)(in + blocks);
    size -= blocks * sizeof(*in);
    size_t used = 0;
    for (size_t b = 0; b < blocks; b++, dst += BLOCK) {
        unsigned top = in[b] & 255;
        unsigned width = (in[b] >> 8) & 15;
        size_t offset = (in[b] >> 12) * 8;
        size_t length = BLOCK + 8 * width;
        if (width > 8 || offset != used || length > size - used) return 0;

        const uint8_t *raw = payload + offset;
        const uint8_t *deltas = raw + BLOCK;
        unsigned bits = 0, pending = 0;
        for (int i = 0; i < BLOCK; i++) {
            if (pending < width) {
                bits |= (unsigned)*deltas++ << pending;
                pending += 8;
            }
            unsigned delta = bits & ((1u << width) - 1);
            if (delta > top) return 0;
            dst[i] = ((raw[i] & 128) << 8) | ((top - delta) << 7) | (raw[i] & 127);
            bits >>= width;
            pending -= width;
        }
        used += length;
    }
    return used == size;
}
