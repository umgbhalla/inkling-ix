// One command buffer per vocabulary projection. See Engine.fullHeads.
// The model supplies both the original BF16 head and the measured activations.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <chrono>
#include <cmath>
#include "../row-window/packing.h"

using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using Clock = std::chrono::steady_clock;
static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static constexpr unsigned Vocab = 200058, Width = 2304, Tile = 16;
static constexpr unsigned Full = Vocab / Tile * Tile;
static constexpr unsigned Stride = 424064;  // Arena float stride at cap = 1359
static constexpr size_t RowSize = Width * sizeof(uint16_t);

static void check(bool ok, NSString *message) {
    if (!ok) {
        NSLog(@"%@", message);
        exit(1);
    }
}

static Buffer allocate(size_t bytes) {
    Buffer b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    check(b != nil, @"Metal allocation failed");
    return b;
}

static Pipeline pipeline(id<MTLLibrary> lib, NSString *name) {
    NSError *error = nil;
    auto fn = [lib newFunctionWithName:name];
    check(fn != nil, name);
    auto pipe = [device newComputePipelineStateWithFunction:fn error:&error];
    check(pipe != nil && pipe.threadExecutionWidth == 32, error.localizedDescription ?: name);
    return pipe;
}

// Use only the real vocabulary. The last ten rows always use the engine's GEMV.
static Buffer loadHead(NSString *path) {
    NSFileHandle *file = [NSFileHandle fileHandleForReadingAtPath:path];
    check(file != nil, @"cannot open checkpoint");
    uint64_t size;
    [[file readDataOfLength:8] getBytes:&size length:8];
    NSError *error = nil;
    NSDictionary *header = [NSJSONSerialization JSONObjectWithData:[file readDataOfLength:size] options:0 error:&error];
    check(header != nil, error.localizedDescription);
    NSDictionary *t = header[@"model.llm.unembed.weight"];
    check([t[@"dtype"] isEqual:@"BF16"] && [t[@"shape"] isEqual:@[@201024, @2304]], @"unexpected head");
    uint64_t start = [t[@"data_offsets"][0] unsignedLongLongValue];
    check([t[@"data_offsets"][1] unsignedLongLongValue] == start + 201024 * RowSize, @"invalid tensor size");
    [file seekToFileOffset:start + 8 + size];
    Buffer raw = allocate(Vocab * RowSize);
    [[file readDataOfLength:raw.length] getBytes:raw.contents length:raw.length];
    return raw;
}

enum Path { Engine, Linear, Mapped, Packed, Paths };
struct Values { uint16_t v[8]; };
struct Codes { uint16_t v[6]; };
static_assert(sizeof(Codes) == 12 && sizeof(Values) == 16);

struct Head {
    unsigned compact;
    Buffer data[Paths], map, input, oracle, output;
    Pipeline step[Paths], tail;

    Head(id<MTLLibrary> library, NSString *model, NSString *hidden) {
        @autoreleasepool { data[Engine] = loadHead(model); }
        step[Engine] = pipeline(library, @"gemm_step");
        step[Linear] = pipeline(library, @"linear_step");
        step[Mapped] = pipeline(library, @"mapped_step");
        step[Packed] = pipeline(library, @"packed_step");
        tail = pipeline(library, @"gemv");
        for (auto pipe : step) check(pipe.maxTotalThreadsPerThreadgroup >= 512, @"unsupported tile");
        // Use actual last hidden values. Each path sees the same strided inputs.
        NSData *x = [NSData dataWithContentsOfFile:hidden];
        check(x.length >= 8 * Width * 4 && x.length % (Width * 4) == 0, @"missing hidden rows");
        input = allocate(8 * Stride * 4);
        memset(input.contents, 0, input.length);
        for (unsigned t = 0; t < 8; ++t) {
            auto src = static_cast<const float *>(x.bytes) + x.length / 4 - (8 - t) * Width;
            memcpy(static_cast<float *>(input.contents) + t * Stride, src, Width * 4);
        }
        oracle = allocate(8 * Stride * 4);
        output = allocate(oracle.length);
        pack();
    }

    void pack() {
        const auto w = static_cast<const uint16_t *>(data[Engine].contents);
        Layout layout(w, Full, Width);
        compact = layout.packed / Tile * Tile;
        check(compact > 0 && compact < Full, @"test requires packed and raw tiles");
        const auto &rows = layout.order;
        map = allocate(Full * sizeof(Row));
        memcpy(map.contents, rows.data(), map.length);
        data[Linear] = allocate(Vocab * RowSize);
        data[Mapped] = allocate(Vocab * RowSize);
        data[Packed] = allocate(compact * (RowSize * 3 / 4) + (Vocab - compact) * RowSize);

        // A record is the fragment one SIMD lane consumes for two K steps,
        // first rows [0,8), then [8,16). Within each step it holds two
        // neighboring columns of the transposed weight matrix.
        auto linear = static_cast<Values *>(data[Linear].contents);
        auto raw = static_cast<Values *>(data[Mapped].contents);
        auto dst = static_cast<Codes *>(data[Packed].contents);
        size_t n = 0;
        for (unsigned g = 0; g < Full; g += Tile) {
            for (unsigned b = 0; b < Width; b += 16) {
                for (unsigned lane = 0; lane < 32; ++lane, ++n) {
                    unsigned k = b + lane % 8 / 2 + lane / 16 * 4;
                    unsigned r = g + lane % 2 * 2 + lane / 8 % 2 * 4;
                    uint16_t codes[8];
                    for (unsigned i = 0; i < 8; ++i) {
                        unsigned original = r + (i / 2 % 2) * 8 + i % 2;
                        linear[n].v[i] = w[size_t(original) * Width + k + i / 4 * 8];
                        Row row = rows[original];
                        uint16_t value = w[size_t(row.target) * Width + k + i / 4 * 8];
                        raw[n].v[i] = value;
                        if (g < compact) codes[i] = code(value, row.base);
                    }
                    if (g < compact) {
                        for (unsigned i = 0; i < 6; ++i) {
                            unsigned nibble = (codes[6 + i % 2] >> (4 * (i / 2))) & 15;
                            dst[n].v[i] = uint16_t(codes[i] | (nibble << 12));
                        }
                    }
                }
            }
        }
        check(n * sizeof(Values) == Full * RowSize, @"record count");
        size_t prefix = compact * (Width / 8);
        memcpy(dst + prefix, raw + prefix, (n - prefix) * sizeof(Values));
        for (Path path : {Linear, Mapped, Packed}) {
            size_t bytes = (Vocab - Full) * RowSize;
            memcpy(static_cast<char *>(data[path].contents) + data[path].length - bytes,
                   w + size_t(Full) * Width, bytes);
        }
        printf("packed_rows=%u tiled_rows=%u tail=%u original_bytes=%zu mapped_bytes=%zu packed_bytes=%zu [M]\n",
               compact, Full, Vocab - Full, size_t(data[Engine].length),
               size_t(data[Mapped].length + map.length), size_t(data[Packed].length + map.length));
    }

    // Persist the already checked weights only when explicitly requested.
    // The scratch directory is private. No files are overwritten.
    void save(NSString *dir) const {
        auto write = [dir](NSString *name, const void *bytes, size_t size) {
            NSError *error = nil;
            NSData *data = [NSData dataWithBytesNoCopy:const_cast<void *>(bytes) length:size freeWhenDone:NO];
            check([data writeToFile:[dir stringByAppendingPathComponent:name]
                             options:NSDataWritingWithoutOverwriting error:&error], error.localizedDescription ?: name);
        };
        write(@"rows", map.contents, map.length);
        write(@"compact", &compact, sizeof(compact));
        size_t tailSize = (Vocab - Full) * RowSize;
        write(@"linear", data[Linear].contents, data[Linear].length - tailSize);
        write(@"packed", data[Packed].contents, data[Packed].length - tailSize);
    }

    void encode(id<MTLComputeCommandEncoder> enc, Path path, unsigned tokens, Buffer y) const {
        uint32_t arg[] = {Width, path == Packed ? compact : 0, Stride, tokens};
        [enc setComputePipelineState:step[path]];
        [enc setBuffer:data[path] offset:0 atIndex:0];
        [enc setBuffer:input offset:0 atIndex:1];
        [enc setBuffer:y offset:0 atIndex:2];
        [enc setBytes:arg length:sizeof(arg) atIndex:3];
        if (path != Engine) [enc setBuffer:map offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(Full / Tile, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

        // Each tail writes its own disjoint ten logits. No barrier is
        // required until a consumer reads the complete output.
        uint32_t args[] = {Width, 0};
        [enc setComputePipelineState:tail];
        [enc setBuffer:data[path] offset:data[path].length - (Vocab - Full) * RowSize atIndex:0];
        [enc setBytes:args length:sizeof(args) atIndex:3];
        for (unsigned t = 0; t < tokens; ++t) {
            [enc setBuffer:input offset:t * Stride * 4 atIndex:1];
            [enc setBuffer:y offset:(t * Stride + Full) * 4 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((Vocab - Full)/2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    }

    void verify(Buffer y, unsigned tokens, bool establish) const {
        auto actual = static_cast<const float *>(y.contents);
        auto want = static_cast<const float *>(oracle.contents);
        if (establish) {
            for (unsigned t = 0; t < 8; ++t) {
                auto start = actual + t * Stride;
                unsigned live = t < tokens ? Vocab : 0;
                for (unsigned i = 0; i < live; ++i) check(std::isfinite(start[i]), @"missing or invalid logit");
                for (unsigned i = live; i < Stride; ++i) {
                    uint32_t bits;
                    memcpy(&bits, start+i, 4);
                    check(bits == UINT32_MAX, @"engine changed padding");
                }
            }
        } else if (memcmp(actual, want, y.length)) {
            for (size_t i = 0; i < y.length/4; ++i) {
                if (memcmp(actual+i, want+i, 4) != 0) {
                    fprintf(stderr, "word mismatch at token=%zu row=%zu actual=%g expected=%g\n",
                            i / Stride, i % Stride, actual[i], want[i]);
                    exit(1);
                }
            }
        }
        for (unsigned t = 0; t < tokens; ++t) {
            auto pick = [t](const float *p) {
                auto start = p + t * Stride;
                return std::max_element(start, start + Vocab) - start;
            };
            check(pick(actual) == pick(want), @"greedy token mismatch");
            if (establish) printf(" %td", pick(want));
        }
    }

    void run(Path path, unsigned tokens, int round, bool establish = false) const {
        @autoreleasepool {
            Buffer y = establish ? oracle : output;
            memset(y.contents, 0xff, y.length);
            auto cmd = [queue commandBuffer];
            auto pass = [MTLComputePassDescriptor computePassDescriptor];
            pass.dispatchType = MTLDispatchTypeConcurrent;
            auto enc = [cmd computeCommandEncoderWithDescriptor:pass];
            encode(enc, path, tokens, y);
            [enc endEncoding];
            auto t0 = Clock::now();
            [cmd commit];
            [cmd waitUntilCompleted];
            double wall = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
            check(cmd.status == MTLCommandBufferStatusCompleted, cmd.error.localizedDescription ?: @"GPU error");
            double gpu = (cmd.GPUEndTime - cmd.GPUStartTime) * 1e6;
            check(gpu > 0 && wall > 0, @"invalid timestamps");
            if (establish) printf("tokens=%u greedy IDs [M]", tokens);
            verify(y, tokens, establish);
            if (establish) printf("\n");
            const char *names[] = {"engine", "linear", "mapped", "packed"};
            if (round >= 0) printf("tokens=%u round=%d path=%s gpu_us=%.3f wall_us=%.3f [M]\n",
                                   tokens, round, names[path], gpu, wall);
        }
    }
};

int main(int argc, char **argv) {
    @autoreleasepool {
        check((argc == 5 || argc == 6) && (!strcmp(argv[4], "forward") || !strcmp(argv[4], "reverse")),
              @"usage: head LIBRARY SAFETENSORS HIDDEN forward|reverse [TABLES]");
        setbuf(stdout, nullptr);
        device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error];
        check(lib != nil, error.localizedDescription);
        Head head(lib, @(argv[2]), @(argv[3]));
        bool reverse = !strcmp(argv[4], "reverse");
        for (unsigned tokens : {reverse ? 8u : 4u, reverse ? 4u : 8u}) {
            head.run(Engine, tokens, -1, true);
            // Balanced positions and predecessor pairs, repeated three times.
            Path orders[][4] = {{Engine,Linear,Packed,Mapped}, {Linear,Mapped,Engine,Packed},
                                {Mapped,Packed,Linear,Engine}, {Packed,Engine,Mapped,Linear}};
            for (int r = -4; r < 12; ++r)
                for (int j = 0; j < 4; ++j)
                    head.run(orders[(r + 4) % 4][reverse ? 3 - j : j], tokens, r);
            printf("tokens=%u logits=%u guard_words=%u logits_ids_padding_match [M]\n",
                   tokens, tokens * Vocab, 8 * Stride - tokens * Vocab);
        }
        if (argc == 6) head.save(@(argv[5]));
    }
}
