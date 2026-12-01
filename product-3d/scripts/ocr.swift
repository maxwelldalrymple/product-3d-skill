// Reads the text in pictures with the Mac's built-in Vision framework (on this Mac, no API, no download).
// Usage: ocr IMAGE [IMAGE…]  → one JSON object per line: {"file","w","h","lines":[{"text","conf","x","y","w","h","words":[{"text","x","y","w","h"}]}]}
// Boxes are fractions of the picture, measured from the top-left.
import AppKit
import Vision

func box(_ r: CGRect) -> [String: Double] { ["x": r.minX, "y": 1 - r.maxY, "w": r.width, "h": r.height] }

for file in CommandLine.arguments.dropFirst() {
  guard let img = NSImage(contentsOfFile: file), let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
    FileHandle.standardError.write("can't read \(file)\n".data(using: .utf8)!); exit(1)
  }
  let req = VNRecognizeTextRequest()
  req.recognitionLevel = .accurate
  req.usesLanguageCorrection = false          // brand names must come out as printed, not "corrected"
  req.recognitionLanguages = ["en-US", "fr-FR"]
  req.minimumTextHeight = 0.004
  try VNImageRequestHandler(cgImage: cg, options: [:]).perform([req])
  var lines: [[String: Any]] = []
  for o in req.results ?? [] {
    guard let c = o.topCandidates(1).first else { continue }
    var words: [[String: Any]] = []
    c.string.enumerateSubstrings(in: c.string.startIndex..., options: .byWords) { w, range, _, _ in
      if let w, let b = try? c.boundingBox(for: range) { var d: [String: Any] = box(b.boundingBox); d["text"] = w; words.append(d) }
    }
    var d: [String: Any] = box(o.boundingBox)
    d["text"] = c.string; d["conf"] = Double(c.confidence); d["words"] = words
    lines.append(d)
  }
  let json = try JSONSerialization.data(withJSONObject: ["file": file, "w": cg.width, "h": cg.height, "lines": lines], options: [.sortedKeys])
  print(String(data: json, encoding: .utf8)!)
}
