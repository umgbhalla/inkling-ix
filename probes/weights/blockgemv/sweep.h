// Working set exceeds cache. Each command reads every selected matrix once.
// Use separate outputs for each matrix so no dispatch can mask a failure.
struct Projection {
    Matrix m;
    Buffer reference, result;
    Projection(unsigned rows, unsigned cols) : m(rows, cols) {
        reference = allocate(rows * 4);
        result = allocate(rows * 4);
    }
};

static void sweep(NSFileHandle *file, NSDictionary *header, uint64_t base, bool head) {
    std::vector<Projection> pool;
    size_t rawBytes = 0, packedBytes = 0, exceptions = 0, rows = 0;
    for (NSString *name in [header.allKeys sortedArrayUsingSelector:@selector(compare:)]) {
        @autoreleasepool {
            if (head ? ![name isEqual:@"model.llm.unembed.weight"]
                     : ![name hasPrefix:@"model.llm.layers."]) continue;
            NSDictionary *t = header[name];
            if (![t[@"dtype"] isEqual:@"BF16"]) continue;
            uint64_t start = [t[@"data_offsets"][0] unsignedLongLongValue];
            uint64_t end = [t[@"data_offsets"][1] unsignedLongLongValue];
            if (end - start < 1000000) continue;
            check([t[@"shape"] count] == 2, name);
            unsigned n = [t[@"shape"][0] unsignedIntValue];
            unsigned k = [t[@"shape"][1] unsignedIntValue];
            Matrix &m = pool.emplace_back(n, k).m;
            check(m.raw.length == end - start, name);
            [file seekToFileOffset:base + start];
            [[file readDataOfLength:m.raw.length] getBytes:m.raw.contents length:m.raw.length];
            m.fixed.pack((const uint16_t *)m.raw.contents, m.blocks);
            rawBytes += m.raw.length;
            packedBytes += m.fixed.data.length + m.fixed.exceptions.length;
            exceptions += m.fixed.exceptionCount;
            rows += m.rows;
        }
    }
    check(head ? pool.size() == 1 : rawBytes >= 1000000000, @"unexpected sweep scope");
    printf("pool=%s matrices=%zu rows=%zu raw=%zu fixed=%zu exceptions=%zu\n",
           head ? "head" : "dense", pool.size(), rows, rawBytes, packedBytes, exceptions);
    Path paths[] = {Raw, RawPair, FixedWidth};
    Pipeline pipes[] = {kernel(@"gemv_raw_bf16"), kernel(@"gemv_raw_pair"), kernel(@"gemv_fixed")};
    const char *names[] = {"raw", "raw_pair", "fixed"};
    for (int round = -4; round < 9; round++) {
        for (int j = 0; j < 3; j++) {
            @autoreleasepool {
                int i = (round == -4 ? j : (round + 3 + j) % 3);
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                for (auto &entry : pool) {
                    Buffer out = round == -4 && i == 0 ? entry.reference : entry.result;
                    encode(enc, entry.m, pipes[i], out, 1, paths[i], false);
                }
                Result r = finish(cmd, enc, 1);
                for (const auto &entry : pool) {
                    if (round == -4 && i == 0) continue;
                    check(!memcmp(entry.reference.contents, entry.result.contents, entry.result.length),
                          @"sweep bit mismatch");
                }
                printf("round=%d path=%s gpu_us=%.2f wall_us=%.2f\n", round, names[i], r.gpu, r.wall);
            }
        }
    }
    puts("sweep bitMism=0");
}
