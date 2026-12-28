// Verification attention projections. Tile geometry and byte layout from
// probes/weights/head-window. The vocabulary head is outside these timings.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../../../weights/row-window/packing.h"
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>

using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using Encoder = id<MTLComputeCommandEncoder>;
enum Path { Raw, Mapped, Packed, Paths };
static const char *names[] = {"raw","mapped","packed"};
static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static Pipeline pipes[Paths], thin4, thin8;
static double gpuSeconds = 0;
static constexpr unsigned H = 2304, Stride = 431424, Pitch = 11264, Tile = 16;
static_assert(24 * Pitch < Stride);
static void require(bool ok, const char *what) {
    if (!ok) { fprintf(stderr,"FAIL %s\n",what); exit(1); }
}
static Buffer buffer(size_t bytes) {
    Buffer b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    require(b != nil,"allocation");
    return b;
}
static Pipeline pipeline(id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    auto fn = [lib newFunctionWithName:name];
    require(fn != nil,name.UTF8String);
    auto p = [device newComputePipelineStateWithFunction:fn error:&err];
    require(p != nil && p.threadExecutionWidth == 32, name.UTF8String);
    return p;
}

struct Checkpoint {
    NSFileHandle *file;
    NSDictionary *header;
    uint64_t base;
    Checkpoint(NSString *path) {
        file = [NSFileHandle fileHandleForReadingAtPath:path];
        require(file != nil,"open checkpoint");
        uint64_t size;
        [[file readDataOfLength:8] getBytes:&size length:8];
        header = [NSJSONSerialization JSONObjectWithData:[file readDataOfLength:size] options:0 error:nullptr];
        require(header != nil,"checkpoint header");
        base = size + 8;
    }
    Buffer matrix(unsigned l, NSString *key, unsigned rows, unsigned cols) {
        NSString *name = [NSString stringWithFormat:@"model.llm.layers.%u.attn.%@",l,key];
        NSDictionary *t = header[name];
        require([t[@"dtype"] isEqual:@"BF16"] && [t[@"shape"] isEqual:@[@(rows),@(cols)]],name.UTF8String);
        const uint64_t offset = [t[@"data_offsets"][0] unsignedLongLongValue];
        Buffer raw = buffer(size_t(rows)*cols*2);
        require([t[@"data_offsets"][1] unsignedLongLongValue] == offset + raw.length,"tensor size");
        [file seekToFileOffset:base+offset];
        [[file readDataOfLength:raw.length] getBytes:raw.contents length:raw.length];
        return raw;
    }
};

struct Values { uint16_t v[8]; };
struct Codes { uint16_t v[6]; };
static_assert(sizeof(Codes)==12 && sizeof(Values)==16);
struct Matrix {
    Buffer data[Paths] = {}, map = nil;
    unsigned rows, cols, compact = 0;
    Matrix(Buffer raw, unsigned r, unsigned c, bool prepare) : rows(r), cols(c) {
        data[Raw] = raw;
        if (!prepare) return;
        const auto w = static_cast<const uint16_t *>(raw.contents);
        Layout layout(w,rows,cols);
        compact = layout.packed / Tile * Tile;
        map = buffer(rows * sizeof(Row));
        memcpy(map.contents,layout.order.data(),map.length);
        data[Mapped] = buffer(raw.length);
        data[Packed] = buffer(raw.length - size_t(compact)*cols/2);
        auto mapped = static_cast<Values *>(data[Mapped].contents);
        auto dst = static_cast<Codes *>(data[Packed].contents);
        size_t n = 0;
        for (unsigned g=0; g<rows; g+=Tile) {
            for (unsigned b=0; b<cols; b+=16) {
                for (unsigned lane=0; lane<32; ++lane,++n) {
                    unsigned k = b + lane%8/2 + lane/16*4;
                    unsigned r0 = g + lane%2*2 + lane/8%2*4;
                    uint16_t codes[8];
                    for (unsigned i=0; i<8; ++i) {
                        Row row = layout.order[r0 + (i/2%2)*8 + i%2];
                        uint16_t v = w[size_t(row.target)*cols + k + i/4*8];
                        mapped[n].v[i] = v;
                        if (g < compact) {
                            codes[i] = code(v,row.base);
                            require(codes[i] < 4096 && (codes[i]>>1)+row.base+((codes[i]&1)<<15) == v,"word restore");
                        }
                    }
                    if (g < compact) {
                        for (unsigned i=0; i<6; ++i) {
                            unsigned nibble = (codes[6+i%2] >> (4*(i/2))) & 15;
                            dst[n].v[i] = uint16_t(codes[i] | (nibble<<12));
                        }
                    }
                }
            }
        }
        require(n*sizeof(Values) == raw.length,"lane size");
        const size_t prefix = size_t(compact)*(cols/8);
        memcpy(dst+prefix,mapped+prefix,(n-prefix)*sizeof(Values));
    }
    void encode(Encoder enc, Path path, unsigned tokens, Buffer x, size_t input,
                Buffer y, size_t output) const {
        if (!map) path = Raw; // sink and dynamic convolution taps
        const bool thin = rows%Tile != 0;
        [enc setComputePipelineState:thin ? (tokens<=4 ? thin4 : thin8) : pipes[path]];
        [enc setBuffer:data[path] offset:0 atIndex:0];
        [enc setBuffer:x offset:input*4 atIndex:1];
        [enc setBuffer:y offset:output*4 atIndex:2];
        uint32_t args[] = {cols, path==Raw ? 1u : path==Mapped ? 0u : compact, Stride, tokens};
        [enc setBytes:args length:sizeof(args) atIndex:3];
        if (path != Raw) [enc setBuffer:map offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(rows/(thin ? 2 : Tile),1,1)
            threadsPerThreadgroup:MTLSizeMake(thin ? 32 : 512,1,1)];
    }
};

struct Probe {
    std::vector<Matrix> layers[24];
    Buffer x = buffer(8*Stride*4);
    Buffer outputs[Paths];
    size_t table = 0, rawBytes = 0, packedBytes = 0;
    Probe(Checkpoint &model) {
        uint32_t seed = 29;
        auto bits = static_cast<uint32_t *>(x.contents);
        for (size_t i=0;i<x.length/4;i++) {
            seed=seed*1664525+1013904223;
            float value = float(int32_t(seed))*0x1p-31f;
            uint32_t word;
            memcpy(&word,&value,4);
            bits[i] = word & 0xffff0000u;
        }
        for (unsigned i=0; i<Paths; ++i) outputs[i]=buffer(2*8*Stride*4);
        for (unsigned l=0; l<24; ++l) {
            auto add = [&](NSString *key, unsigned rows, unsigned cols=H, bool pack=true) {
                @autoreleasepool {
                    auto &m=layers[l].emplace_back(model.matrix(l,key,rows,cols),rows,cols,pack);
                    if (pack) {
                        const size_t bytes=m.data[Packed].length+m.map.length;
                        table+=bytes;
                        const unsigned times=l>=6 && l<18 ? 3 : 1;
                        rawBytes+=times*m.data[Raw].length;
                        packedBytes+=times*bytes;
                    }
                }
            };
            add(@"wq_du.weight",3072);
            add(@"wk_dv.weight",1024);
            add(@"wv_dv.weight",1024);
            add(@"wr_du.weight",384);
            add(@"gate_attn.weight",3072);
            add(@"attn_sink_proj.weight",24,H,false);
            if (l%6==5) {
                add(@"k_sconv.weight_proj",32,H,false);
                add(@"v_sconv.weight_proj",32,H,false);
            }
            add(@"wo_ud.weight",H,3072);
        }
        printf("[M] resident_table=%zu raw_six=%zu packed_six=%zu\n",table,rawBytes,packedBytes);
    }
    id<MTLCommandBuffer> commands(Path path, unsigned tokens) const {
        auto cb=[queue commandBuffer];
        auto pass=[MTLComputePassDescriptor computePassDescriptor];
        pass.dispatchType=MTLDispatchTypeConcurrent;
        auto enc=[cb computeCommandEncoderWithDescriptor:pass];
        for (unsigned v=0; v<48; ++v) {
            unsigned l=v<6 ? v : v<42 ? 6+(v-6)%12 : v-24;
            const auto &ms=layers[l];
            const size_t in=l*Pitch, out=(v/24)*8*Stride+(v%24)*Pitch;
            const bool separate=l%6==5 || (v>=18 && v<42);
            size_t offset=0;
            for (size_t i=0;i<ms.size();++i) {
                const bool wo = i+1==ms.size();
                if (wo) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                unsigned stream=wo ? 3 : separate && (i==1 || i==6) ? 1 : separate && (i==2 || i==7) ? 2 : 0;
                ms[i].encode(enc,path,tokens,x,in+stream*H,outputs[path],out+offset);
                offset+=ms[i].rows;
            }
            require(offset<Pitch,"visit stride");
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [enc endEncoding];
        return cb;
    }
    void clear() const {
        for (Buffer y : outputs) memset(y.contents,0xff,y.length);
    }
    void checkRaw(unsigned tokens) const {
        auto y=static_cast<const float *>(outputs[Raw].contents);
        for (unsigned section=0;section<2;section++) {
            for (unsigned t=0;t<8;t++) {
                const float *row=y+(section*8+t)*Stride;
                for (unsigned j=0;j<Stride;j++) {
                    const unsigned v=section*24+j/Pitch;
                    const unsigned l=v<6 ? v : v<42 ? 6+(v-6)%12 : v-24;
                    const unsigned live=10880+24+(l%6==5 ? 64 : 0);
                    uint32_t word;
                    memcpy(&word,row+j,4);
                    if (t<tokens && j<24*Pitch && j%Pitch<live) {
                        require(std::isfinite(row[j]) && (word&0xffff)==0,"raw missing or not BF16");
                    } else {
                        require(word==UINT32_MAX,"raw wrote padding");
                    }
                }
            }
        }
    }
    void verify() const {
        for (Path path : {Mapped,Packed}) {
            auto y=outputs[path], oracle=outputs[Raw];
            if (memcmp(y.contents,oracle.contents,y.length)==0) continue;
            auto p=static_cast<const uint32_t *>(y.contents);
            auto q=static_cast<const uint32_t *>(oracle.contents);
            for (unsigned j=0;j<y.length/4;j++) if (p[j]!=q[j]) {
                fprintf(stderr,"[M] %s mismatch token=%u visit=%u row=%u actual=%08x expected=%08x\n",
                        names[path],j/Stride%8,j/Stride/8*24+j%Stride/Pitch,j%Stride%Pitch,p[j],q[j]);
                exit(1);
            }
        }
    }
};
static double run(id<MTLCommandBuffer> cb) {
    require(gpuSeconds < 1.5,"GPU budget");
    [cb commit];
    [cb waitUntilCompleted];
    require(cb.status==MTLCommandBufferStatusCompleted,cb.error.localizedDescription.UTF8String ?: "GPU failure");
    double dt=cb.GPUEndTime-cb.GPUStartTime;
    require(dt>0 && dt<0.5,"unexpected duration");
    gpuSeconds+=dt;
    return dt*1000;
}
static double median(std::vector<double> values) {
    std::sort(values.begin(),values.end());
    return (values[(values.size()-1)/2]+values[values.size()/2])/2;
}
int main(int argc, char **argv) {
    @autoreleasepool {
        setbuf(stdout,nullptr);
        device=MTLCreateSystemDefaultDevice();
        queue=[device newCommandQueue];
        NSURL *file=[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[0]]];
        NSURL *url=[[file URLByDeletingLastPathComponent] URLByAppendingPathComponent:@"lanes.metallib"];
        NSError *error=nil;
        auto lib=[device newLibraryWithURL:url error:&error];
        require(lib!=nil,"load metallib");
        pipes[Raw]=pipeline(lib,@"gemm_step");
        pipes[Mapped]=pipeline(lib,@"mapped_step");
        pipes[Packed]=pipeline(lib,@"packed_step");
        thin4=pipeline(lib,@"gemm_thin4");
        thin8=pipeline(lib,@"gemm_thin8");
        for (auto p : pipes) require(p.maxTotalThreadsPerThreadgroup>=512,"tile unavailable");
        Checkpoint model([@"~/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors" stringByExpandingTildeInPath]);
        Probe probe(model);
        const Path orders[][3]={{Raw,Mapped,Packed},{Packed,Mapped,Raw},{Mapped,Packed,Raw},
                                {Raw,Packed,Mapped},{Packed,Raw,Mapped},{Mapped,Raw,Packed}};
        const bool reverse=argc>1 && strcmp(argv[1],"reverse")==0;
        for (unsigned i=0;i<12;i++) {
            @autoreleasepool {
                double ms=run(probe.commands(Path(i%3),8));
                printf("[M] warm=%u ms=%.4f\n",i,ms);
            }
        }
        for (unsigned n=4;n<=8;n++) {
            const unsigned tokens=reverse ? 12-n : n;
            std::vector<double> ab,ba,mapped,packedVsMapped;
            for (unsigned i=0;i<6;i++) {
                @autoreleasepool {
                    probe.clear();
                    double dt[Paths]={};
                    const Path *order=orders[reverse ? 5-i : i];
                    id<MTLCommandBuffer> commands[Paths];
                    for (auto path : {Raw,Mapped,Packed}) commands[path]=probe.commands(path,tokens);
                    for (unsigned j=0;j<3;j++) dt[order[j]]=run(commands[order[j]]);
                    if (i==0) probe.checkRaw(tokens);
                    probe.verify();
                    const bool rawFirst=order[0]==Raw || order[2]==Packed;
                    (rawFirst ? ab : ba).push_back(dt[Raw]-dt[Packed]);
                    mapped.push_back(dt[Raw]-dt[Mapped]);
                    packedVsMapped.push_back(dt[Mapped]-dt[Packed]);
                    printf("[M] n=%u order=%s,%s,%s raw=%.5f mapped=%.5f packed=%.5f bytes=equal\n",
                           tokens,names[order[0]],names[order[1]],names[order[2]],dt[Raw],dt[Mapped],dt[Packed]);
                }
            }
            printf("[M] n=%u raw_first_ms=%.5f packed_first_ms=%.5f raw_minus_mapped_ms=%.5f mapped_minus_packed_ms=%.5f %s\n",
                   tokens,median(ab),median(ba),median(mapped),median(packedVsMapped),
                   std::min(median(ab),median(ba))>=0.25 ? "KEEP" : "KILL");
        }
        printf("[M] gpu_s=%.6f\n",gpuSeconds);
    }
}
