"""Apply the candidate schedules to the disposable Cut host only."""
import sys
from pathlib import Path

path = Path(sys.argv[1])
s = path.read_text()


def sub(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a,b)


sub('_ queries: Int, _ out: Ref) {', '_ queries: Int, _ out: Ref, pair: Ref? = nil, duplicate: Bool = false) {')
sub('nq: UInt32(queries),', 'nq: UInt32(duplicate ? 3 : queries),')
sub('groups("attn_res", [at("R"), query, out], a, 1, by: 768)', '''if let pair {
            groups(queries == 2 ? "message_pair" : "attn_res_pair", [at("R"), query, out, pair], a, 1, by: 768)
        } else {
            groups("attn_res", [at("R"), query, out], a, 1, by: 768)
        }''')
sub('let p = UInt32(pos), A = 7', '''let p = UInt32(pos), A = 7
        let fold = (Cut.on("fold") || Cut.on("mlp-fold")) && owners == nil && active.count == 1 && bank != nil
            && (pipes["attn_res_pair"]?.maxTotalThreadsPerThreadgroup ?? 0) >= 768
            && (pipes["message_pair"]?.maxTotalThreadsPerThreadgroup ?? 0) >= 768
        let foldAttention = fold && !isGlobal && Cut.on("fold")''')
sub('isGlobal ? 3 : 1, at("s"))',
    'isGlobal ? 3 : 1, at("s"), pair: foldAttention ? at("pair") : nil, duplicate: foldAttention)')
sub('row), 2, at("msg"))', 'row), 2, at("msg"), pair: fold ? at("pair", H) : nil)')
sub('row), 2, at("msg", 2 * H))',
    'row), 2, at("msg", 2 * H), pair: foldAttention ? at("pair", 5*H) : nil)')
sub('("v", 3)], streams)', '("v", 3)], streams, normed: foldAttention)')
for mix in ['[partial, A]', '[partial], plus: A']:
    old = f'attnRes(blocks + {mix}, query, 1, at("u"))'
    sub(old,old[:-1]+', pair: fold ? at("pair", 2*H) : nil)')
sub('[("mlp", 1)], [at("u")])', '[("mlp", 1)], [at("u")], normed: fold)')
sub('_ streams: [Ref]) -> [Ref]', '_ streams: [Ref], normed: Bool) -> [Ref]')
sub('''        for (i, c) in which.enumerated() {
            acrossTokens("pair_norm", [streams[i], at("msg", c.message * H), at("pair", c.message * 2 * H)], 1, by: 256)
        }
        then()''', '''        if !normed {
            for (i, c) in which.enumerated() {
                acrossTokens("pair_norm", [streams[i], at("msg", c.message * H), at("pair", c.message * 2 * H)], 1, by: 256)
            }
            then()
        }''')

# The hot path only sees these candidate kernels when explicitly selected.
sub('groups(nv ? "expert_nvfp4" : "expert_mxfp8",', '''if nv && owners == nil {
            for variant in ["r2u3", "r2u4", "r2u6"] where Cut.on(variant) {
                precondition(pipes[variant]!.threadExecutionWidth == 32)
                return groups(variant, [weight(name), weight(name + "_scale")] + extra +
                              [at("ids"), x, y], SIMD2<UInt32>(UInt32(cols), perSlot ? 1 : 0), H, by: 32)
            }
        }
        groups(nv ? "expert_nvfp4" : "expert_mxfp8",''')
sub('else { acrossTokens("quant_mxfp8", [x, y], rows * cols / 32) }',
    '''else if Cut.on("mx") && active.count == 1 && owners == nil && pipes["mx_simd"]?.threadExecutionWidth == 32 {
            groups("mx_simd", [x, y], none, rows*cols/128, by:128)
        } else { acrossTokens("quant_mxfp8", [x, y], rows * cols / 32) }''')

# Extra safety pass only. Save the entire visit scratch prefix including
# all controller halves, both expert projections and both quantized inputs.
sub("private var enc: Cut!", """private var enc: Cut!
    var capture: MTLBuffer?
    var captureBytes: Int { arena.offsets["y"]! }""")
sub('            if l % 6 == 0 { blocks.append(partial) }', '''            if let capture {
                threads("save_words", [at("R"), (capture,v*captureBytes)], none, captureBytes/4, token:0)
                then()
            }
            if l % 6 == 0 { blocks.append(partial) }''')
path.write_text(s)
