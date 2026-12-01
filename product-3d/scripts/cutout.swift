// Cuts the main object out of a picture with the Mac's built-in Vision framework (on this Mac, on the CPU; no API, no download).
// Usage: cutout IN OUT.png   → OUT is the mask (white = object), same size as IN. Exit 3 when nothing stands out.
import AppKit
import CoreImage
import Vision

let a = CommandLine.arguments
guard a.count == 3, let img = NSImage(contentsOfFile: a[1]), let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
  FileHandle.standardError.write("usage: cutout IN OUT.png\n".data(using: .utf8)!); exit(1)
}
let req = VNGenerateForegroundInstanceMaskRequest()
if let stages = try? req.supportedComputeStageDevices {
  for (stage, devices) in stages { if let cpu = devices.first(where: { if case .cpu = $0 { return true } else { return false } }) { req.setComputeDevice(cpu, for: stage) } }
}
let h = VNImageRequestHandler(cgImage: cg, options: [:])
try h.perform([req])
guard let o = req.results?.first, !o.allInstances.isEmpty else { exit(3) }
let buf = try o.generateScaledMaskForImage(forInstances: o.allInstances, from: h)
let ci = CIImage(cvPixelBuffer: buf)
let ctx = CIContext(options: [.useSoftwareRenderer: true])
let out = ctx.createCGImage(ci, from: ci.extent, format: .L8, colorSpace: CGColorSpaceCreateDeviceGray())!
let rep = NSBitmapImageRep(cgImage: out)
try rep.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: a[2]))
