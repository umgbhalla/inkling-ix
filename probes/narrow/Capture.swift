// The captured taps are also inputs to the next draft block.
extension Drafter {
    func snapshot(_ pos: Int, _ count: Int) -> Data {
        var out = Data()
        for i in pos..<pos+count {
            let ptr = feats.contents() + i % Self.featRows * rowFloats * 4
            out.append(Data(bytes:ptr,count:shape.parts*H*4))
        }
        return out
    }
}
