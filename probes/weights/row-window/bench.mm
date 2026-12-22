// Compare the shipping dense GEMV, a reordered raw control, and row windows.
// Run only via ixprobe with the CPU, GPU and memory leases.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <chrono>
#include <random>
#include "packing.h"

using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using Clock = std::chrono::steady_clock;
static id<MTLDevice> device;
static id<MTLCommandQueue> queue;

static void check(bool ok, NSString *why) {
    if (!ok) {
        NSLog(@"%@", why);
        exit(1);
    }
}

static Buffer buffer(size_t size) {
    Buffer b = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
    check(b != nil, @"buffer allocation failed");
    return b;
}

static Pipeline kernel(id<MTLLibrary> library, NSString *name) {
    NSError *error = nil;
    id<MTLFunction> f = [library newFunctionWithName:name];
    check(f != nil, name);
    Pipeline pipe = [device newComputePipelineStateWithFunction:f error:&error];
    check(pipe != nil && pipe.threadExecutionWidth == 32, error.localizedDescription ?: name);
    return pipe;
}

struct Time { double gpu, wall; };

static Time finish(id<MTLCommandBuffer> cmd, id<MTLComputeCommandEncoder> enc) {
    [enc endEncoding];
    auto start = Clock::now();
    [cmd commit];
    [cmd waitUntilCompleted];
    auto end = Clock::now();
    check(cmd.status == MTLCommandBufferStatusCompleted, cmd.error.localizedDescription ?: @"GPU failed");
    return {(cmd.GPUEndTime - cmd.GPUStartTime) * 1e6, std::chrono::duration<double, std::micro>(end-start).count()};
}

enum Path { Original, Mapped, Packed };
struct Args { uint32_t cols, round, packed; };

struct Matrix {
    uint32_t rows;
    Args args;
    Buffer weights[3], map, x, reference, output;

    Matrix(uint32_t n, uint32_t k, const uint16_t *source) : rows(n), args{k, 0, 0} {
        check(n > 0 && n % 2 == 0 && k > 0 && k % 256 == 0 && uint64_t(n)*k <= UINT32_MAX, @"bad shape");
        size_t bytes = size_t(n) * k * 2;
        weights[Original] = buffer(bytes);
        memcpy(weights[Original].contents, source, bytes);
        Layout layout(source, n, k);
        args.packed = layout.packed;
        map = buffer(n * sizeof(Row));
        memcpy(map.contents, layout.order.data(), map.length);
        weights[Mapped] = buffer(bytes);
        weights[Packed] = buffer(layout.bytes(k));
        auto reordered = static_cast<uint16_t *>(weights[Mapped].contents);
        auto blocks = static_cast<Block *>(weights[Packed].contents);
        auto raw = reinterpret_cast<uint16_t *>(blocks + size_t(args.packed) * (k / 16));
        for (uint32_t i = 0; i < n; ++i) {
            Row row = layout.order[i];
            auto w = source + size_t(row.target) * k;
            memcpy(reordered + size_t(i)*k, w, k*2);
            if (i < args.packed) encode(blocks + size_t(i)*(k/16), w, k, row.base);
            else memcpy(raw + size_t(i-args.packed)*k, w, k*2);
        }
        x = buffer(k * sizeof(float));
        std::mt19937 rng(42);
        for (uint32_t j = 0; j < k; ++j) {
            uint32_t bits = ((rng() & 0x807f) | ((119 + rng() % 10) << 7)) << 16;
            memcpy(static_cast<float *>(x.contents) + j, &bits, sizeof(bits));
        }
        reference = buffer(n * sizeof(float));
        output = buffer(reference.length);
    }

    void verifyWords(Pipeline decode) const {
        Buffer words = buffer(weights[Original].length);
        // Complement every word so even untouched zeros fail the comparison.
        auto original = static_cast<const uint16_t *>(weights[Original].contents);
        auto restored = static_cast<uint16_t *>(words.contents);
        for (size_t i = 0; i < words.length/2; ++i) restored[i] = ~original[i];
        auto cmd = [queue commandBuffer];
        auto enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:decode];
        [enc setBuffer:weights[Packed] offset:0 atIndex:0];
        [enc setBuffer:words offset:0 atIndex:1];
        [enc setBytes:&args length:sizeof(args) atIndex:2];
        [enc setBuffer:map offset:0 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(words.length / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        finish(cmd, enc);
        check(memcmp(original, restored, words.length) == 0, @"restored BF16 words differ");
    }

    void dispatch(id<MTLComputeCommandEncoder> enc, Pipeline pipeline, Path path, bool oracle) const {
        Buffer out = oracle ? reference : output;
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:weights[path] offset:0 atIndex:0];
        [enc setBuffer:x offset:0 atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2];
        [enc setBytes:&args length:(path == Original ? 8 : sizeof(args)) atIndex:3];
        if (path != Original) [enc setBuffer:map offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(rows / 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
};

using Pool = std::vector<Matrix>;
static Pipeline pipes[3], restore;

static Time pass(const Pool &pool, Path path, bool oracle = false) {
    @autoreleasepool {
        auto cmd = [queue commandBuffer];
        auto enc = [cmd computeCommandEncoder];
        for (const Matrix &m : pool) {
            // Poison outside the timing interval. A missing store cannot
            // be hidden by zeros or by an earlier correct dispatch.
            Buffer dest = oracle ? m.reference : m.output;
            memset(dest.contents, 0xff, dest.length);
            m.dispatch(enc, pipes[path], path, oracle);
        }
        Time time = finish(cmd, enc);
        for (const Matrix &m : pool) {
            if (oracle) {
                auto p = static_cast<const float *>(m.reference.contents);
                for (unsigned i = 0; i < m.rows; ++i) check(std::isfinite(p[i]), @"invalid original output");
            } else {
                check(memcmp(m.reference.contents, m.output.contents, m.output.length) == 0, @"GEMV output differs");
            }
        }
        return time;
    }
}

static void fixtures() {
    // Every BF16 word fits a narrow window in this ordering, including
    // signed zeros, subnormals, infinities and all NaN payloads.
    std::vector<uint16_t> words(65536);
    for (size_t i = 0; i < words.size(); ++i) words[i] = uint16_t(i);
    Matrix all(256, 256, words.data());
    check(all.args.packed == 256, @"exhaustive input did not use packed rows");
    all.verifyWords(restore);

    // Test spans 15 and 16, an odd count of compact rows, a fully raw
    // matrix, and an order-sensitive dot product with no NaNs.
    const unsigned cols = 2304;
    words.assign(6 * cols, 0x3f80);
    words[cols] = (127 - 15) << 7;
    for (unsigned row = 3; row < 6; ++row) words[row * cols] = (127 - 16) << 7;
    Pool pool;
    pool.emplace_back(6, cols, words.data());
    pool.emplace_back(2, cols, words.data() + 3 * cols);
    check(pool[0].args.packed == 2 && pool[1].args.packed == 0, @"row fallback failed");
    for (auto &m : pool) {
        m.verifyWords(restore);
        auto x = static_cast<float *>(m.x.contents);
        std::fill_n(x, cols, 0.0f);
        x[0] = 16777216.0f; x[256] = 1.0f; x[512] = -16777216.0f; x[16] = 1.0f;
    }
    pass(pool, Original, true);
    check(static_cast<float *>(pool.front().reference.contents)[0] == 1.0f, @"wrong sum order");
    pass(pool, Mapped);
    pass(pool, Packed);
    printf("fixtures=pass words=65536 mixed=pass raw=pass cancellation=pass [M]\n");
}

static void measure(NSFileHandle *file, NSDictionary *header, uint64_t offset, bool head, bool reverse) {
    Pool pool;
    size_t rows = 0, packed = 0, rawBytes = 0, storedBytes = 0;
    auto start = Clock::now();
    for (NSString *name in [header.allKeys sortedArrayUsingSelector:@selector(compare:)]) {
        @autoreleasepool {
            if (head ? ![name isEqual:@"model.llm.unembed.weight"] : ![name hasPrefix:@"model.llm.layers."]) continue;
            NSDictionary *t = header[name];
            if (![t[@"dtype"] isEqual:@"BF16"]) continue;
            uint64_t begin = [t[@"data_offsets"][0] unsignedLongLongValue];
            uint64_t end = [t[@"data_offsets"][1] unsignedLongLongValue];
            if (end - begin < 1000000) continue;
            check([t[@"shape"] count] == 2, name);
            unsigned n = [t[@"shape"][0] unsignedIntValue], k = [t[@"shape"][1] unsignedIntValue];
            check(end > begin && end - begin == size_t(n) * k * 2, name);
            [file seekToFileOffset:offset + begin];
            NSData *data = [file readDataOfLength:end - begin];
            check(data.length == end - begin, name);
            auto &m = pool.emplace_back(n, k, static_cast<const uint16_t *>(data.bytes));
            rows += n;
            packed += m.args.packed;
            rawBytes += m.weights[Original].length;
            storedBytes += m.weights[Packed].length + m.map.length;
        }
    }
    double setup = std::chrono::duration<double>(Clock::now() - start).count();
    check(head ? pool.size() == 1 && rows == 201024 : pool.size() == 144 && rows == 261120, @"wrong pool");
    printf("pool=%s matrices=%zu rows=%zu packed=%zu raw_bytes=%zu stored_bytes=%zu setup_s=%.3f [M]\n",
           head ? "head" : "dense", pool.size(), rows, packed, rawBytes, storedBytes, setup);
    for (const auto &m : pool) @autoreleasepool { m.verifyWords(restore); }
    // Compare both output modes. Time the stronger unrounded check.
    for (uint32_t round : {1u, 0u}) {
        for (auto &m : pool) m.args.round = round;
        pass(pool, Original, true);
        pass(pool, Mapped);
        pass(pool, Packed);
    }
    const char *names[] = {"engine", "mapped", "packed"};
    // Exercise all six orders twice. Each path occurs equally often in each slot.
    int orders[][3] = {{0,1,2}, {2,1,0}, {1,2,0}, {0,2,1}, {2,0,1}, {1,0,2}};
    for (int r = -2; r < 12; ++r) {
        int order = (r + 6) % 6;
        for (int j = 0; j < 3; ++j) {
            int i = orders[order][reverse ? 2 - j : j];
            Time t = pass(pool, Path(i));
            if (r >= 0) printf("round=%d path=%s gpu_us=%.3f wall_us=%.3f [M]\n", r, names[i], t.gpu, t.wall);
        }
    }
    printf("word_mismatches=0 gemv_mismatches=0 [M]\n");
}

int main(int argc, char **argv) {
    @autoreleasepool {
        check(argc == 5 && (!strcmp(argv[3],"head") || !strcmp(argv[3],"dense")) &&
              (!strcmp(argv[4],"forward") || !strcmp(argv[4],"reverse")),
              @"usage: rows LIBRARY SAFETENSORS dense|head forward|reverse");
        setbuf(stdout, nullptr);
        device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error];
        check(lib != nil, error.localizedDescription);
        pipes[Original] = kernel(lib, @"gemv");
        pipes[Mapped] = kernel(lib, @"mapped");
        pipes[Packed] = kernel(lib, @"windowed");
        restore = kernel(lib, @"restore_rows");
        fixtures();
        NSFileHandle *file = [NSFileHandle fileHandleForReadingAtPath:@(argv[2])];
        check(file != nil, @"missing checkpoint");
        uint64_t len;
        [[file readDataOfLength:8] getBytes:&len length:8];
        NSDictionary *header = [NSJSONSerialization JSONObjectWithData:[file readDataOfLength:len]
                                                               options:0 error:&error];
        check(header != nil, error.localizedDescription);
        measure(file, header, 8 + len, !strcmp(argv[3],"head"), !strcmp(argv[4],"reverse"));
    }
}
