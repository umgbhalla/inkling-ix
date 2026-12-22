// Fixed-width CPU packer. Input and output use native little-endian BF16 words.
// Each payload slot is kept even when the block uses the raw side table.
struct FixedBlocks {
    Buffer data, exceptions;
    size_t exceptionCount = 0;

    void pack(const uint16_t *words, uint32_t count) {
        data = allocate(count * 100ul);
        auto desc = (uint32_t *)data.contents;
        auto payload = (uint8_t *)(desc + count);
        // Index zero is a shared dummy block for branchless regular loads.
        // One descriptor reserves the low byte for top and the rest for the index.
        check(count < (1u << 24), @"fixed exception index exceeds descriptor");
        std::vector<uint16_t> side(64, 0);
        for (uint32_t b = 0; b < count; b++, words += 64, payload += 96) {
            unsigned top = 0, bottom = 255;
            for (unsigned i = 0; i < 64; i++) {
                unsigned e = (words[i] >> 7) & 255;
                top = std::max(top, e);
                bottom = std::min(bottom, e);
            }
            if (top - bottom > 15) {
                desc[b] = (side.size() / 64) << 8;
                side.insert(side.end(), words, words + 64);
                memset(payload, 0, 96);
                continue;
            }
            desc[b] = top;
            for (unsigned i = 0; i < 64; i++)
                payload[i] = ((words[i] >> 8) & 128) | (words[i] & 127);
            for (unsigned i = 0; i < 32; i++) {
                unsigned lo = top - ((words[2 * i] >> 7) & 255);
                unsigned hi = top - ((words[2 * i + 1] >> 7) & 255);
                payload[64 + i] = lo | (hi << 4);
            }
        }
        exceptionCount = side.size() / 64 - 1;
        exceptions = allocate(side.size() * 2);
        memcpy(exceptions.contents, side.data(), side.size() * 2);
    }
};
