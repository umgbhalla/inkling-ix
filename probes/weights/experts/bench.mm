// Cold expert benchmark. Run only under the shared ixprobe GPU lease.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <vector>

using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using Clock = std::chrono::steady_clock;
static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> library;
static NSString *directory;
constexpr unsigned visits = 8, experts = 8, rows = 2304;

static void require(bool ok, NSString *reason) {
    if (!ok) {
        NSLog(@"%@", reason);
        exit(1);
    }
}

static Buffer allocate(size_t count) {
    Buffer buffer = [device newBufferWithLength:count options:MTLResourceStorageModeShared];
    require(buffer != nil, @"buffer allocation failed");
    return buffer;
}

static Buffer load(NSString *file, size_t size) {
    @autoreleasepool {
        NSString *path = [directory stringByAppendingPathComponent:file];
        NSData *data = [NSData dataWithContentsOfFile:path];
        require(data.length == size, path);
        Buffer buffer = allocate(size);
        memcpy(buffer.contents, data.bytes, size);
        return buffer;
    }
}

static Pipeline kernel(NSString *name) {
    NSError *error = nil;
    id<MTLFunction> function = [library newFunctionWithName:name];
    require(function != nil, name);
    Pipeline pipeline = [device newComputePipelineStateWithFunction:function error:&error];
    require(pipeline != nil && pipeline.threadExecutionWidth == 32, error.localizedDescription);
    return pipeline;
}

// The final partial sum affects the output, so the read baseline cannot drop loads.
static void checksums(const uint32_t *words, uint32_t *dst, unsigned count) {
    for (unsigned i = 0; i < count; i++) {
        uint32_t sum = 0;
        for (unsigned j = 0; j < 1024; j++) sum += *words++;
        dst[i] = sum;
    }
}

static void compare(Buffer got, Buffer expected, NSString *name) {
    auto a = (const uint32_t *)got.contents;
    auto b = (const uint32_t *)expected.contents;
    for (size_t i = 0; i < expected.length / 4; i++) {
        if (a[i] != b[i]) {
            NSLog(@"%@ word %zu: GPU %08x CPU %08x", name, i, a[i], b[i]);
            exit(2);
        }
    }
}

static void benchmark(NSString *key, unsigned cols) {
    const unsigned codeBytes = experts * rows * cols / 2;
    const unsigned scaleBytes = codeBytes / 8;
    const unsigned pages = codeBytes / 4096;
    const unsigned totalPages = (codeBytes + scaleBytes) / 4096;
    require(codeBytes % 4096 == 0 && scaleBytes % 4096 == 0, @"partial checksum page");
    Buffer codes = load([key stringByAppendingString:@".codes"], visits * codeBytes);
    Buffer scales = load([key stringByAppendingString:@".scales"], visits * scaleBytes);
    Buffer input = load([key stringByAppendingString:@".input"], visits * experts * cols * 4);
    Buffer tables = load([key stringByAppendingString:@".table"], visits * experts * 256 * 4);
    Buffer pairs = load(@"pairs", 256 * 8);
    // All E2M1 pairs are exactly representable, including negative zero.
    Buffer compact = allocate(256 * 4);
    for (int j = 0; j < 512; j++) {
        float original = ((float *)pairs.contents)[j];
        _Float16 stored = original;
        float restored = stored;
        require(!memcmp(&original, &restored, 4), @"lossy pair conversion");
        ((_Float16 *)compact.contents)[j] = stored;
    }
    Buffer golden = load([key stringByAppendingString:@".expected"], visits * experts * rows * 4);
    Buffer sums = allocate(visits * totalPages * 4);
    auto dst = (uint32_t *)sums.contents;
    for (unsigned v = 0; v < visits; v++) {
        checksums((const uint32_t *)codes.contents + v * codeBytes / 4, dst, pages);
        checksums((const uint32_t *)scales.contents + v * scaleBytes / 4, dst + pages, totalPages - pages);
        dst += totalPages;
    }

    NSArray *names = @[@"read_weights", @"expert_pair", @"expert_eight"];
    std::vector<Pipeline> pipes;
    for (NSString *name in names) pipes.push_back(kernel(name));
    const int paths = int(pipes.size());
    std::vector<Buffer> outputs;
    for (int i = 0; i < paths; i++) outputs.push_back(allocate(i ? golden.length : sums.length));
    printf("%s visits=%u experts=%u rows=%u cols=%u bytes_per_visit=%u\n",
           key.UTF8String, visits, experts, rows, cols, codeBytes + scaleBytes);

    std::vector<std::vector<double>> gpu(paths), wall(paths);
    for (int round = -3; round < 12; round++) {
        for (int j = 0; j < paths; j++) {
            @autoreleasepool {
                int i = (round + 3 + j) % paths;
                Buffer output = outputs[i];
                memset(output.contents, 0x55 + round, output.length);
                id<MTLCommandBuffer> command = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [command computeCommandEncoder];
                [enc setComputePipelineState:pipes[i]];
                unsigned repeats = round < 0 ? 1 : 4;
                unsigned groups = i == 0 ? totalPages : experts * rows / (i == 2 ? 4 : 1);
                for (unsigned r = 0; r < repeats; r++) {
                    for (unsigned v = 0; v < visits; v++) {
                        [enc setBuffer:codes offset:v * codeBytes atIndex:0];
                        [enc setBuffer:scales offset:v * scaleBytes atIndex:1];
                        [enc setBuffer:output offset:v * (i ? experts * rows : totalPages) * 4 atIndex:2];
                        if (i == 0) {
                            [enc setBytes:&pages length:4 atIndex:3];
                        } else {
                            [enc setBytes:&cols length:4 atIndex:3];
                            [enc setBuffer:input offset:v * experts * cols * 4 atIndex:4];
                            [enc setBuffer:tables offset:v * experts * 256 * 4 atIndex:5];
                            [enc setBuffer:(i == 2 ? compact : pairs) offset:0 atIndex:6];
                        }
                        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                             threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                }
                [enc endEncoding];
                auto start = Clock::now();
                [command commit];
                [command waitUntilCompleted];
                double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
                require(command.status == MTLCommandBufferStatusCompleted, command.error.localizedDescription);
                compare(output, i ? golden : sums, names[i]);
                if (round >= 0) {
                    gpu[i].push_back((command.GPUEndTime - command.GPUStartTime) * 1e6 / (visits * repeats));
                    wall[i].push_back(elapsed * 1e6 / (visits * repeats));
                }
            }
        }
    }
    for (int i = 0; i < paths; i++) {
        std::sort(gpu[i].begin(), gpu[i].end());
        std::sort(wall[i].begin(), wall[i].end());
        double median = (gpu[i][5] + gpu[i][6]) / 2;
        printf("%s mismatches=0 gpu_min=%.2f gpu_us=%.2f gpu_max=%.2f wall_us=%.2f GBps=%.2f\n",
               [names[i] UTF8String], gpu[i].front(), median, gpu[i].back(),
               (wall[i][5] + wall[i][6]) / 2, (codeBytes + scaleBytes) / (median * 1000));
    }
}

int main(int argc, char **argv) {
    @autoreleasepool {
        require(argc == 3, @"usage: expert LIBRARY CAPTURE_DIRECTORY");
        setbuf(stdout, nullptr);
        device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        NSError *error = nil;
        library = [device newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error];
        require(library != nil, error.localizedDescription);
        directory = @(argv[2]);
        @autoreleasepool { benchmark(@"w13", 2304); }
        @autoreleasepool { benchmark(@"w2", 1152); }
    }
}
