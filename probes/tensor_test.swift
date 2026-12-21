import Foundation
import Metal
setbuf(stdout, nil)
let dev = MTLCreateSystemDefaultDevice()!
print("supportsMetal4=\(dev.supportsFamily(.metal4))")
let desc = MTLTensorDescriptor()
print("MTLTensorDescriptor created: \(desc)")
