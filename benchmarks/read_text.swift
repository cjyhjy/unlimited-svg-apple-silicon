// Read locally rendered labels, including labels drawn as paths.
import AppKit
import Foundation
import Vision

var result = [String: [String]]()
for path in CommandLine.arguments.dropFirst() {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["zh-Hans", "en-US"]
    request.usesLanguageCorrection = false
    try VNImageRequestHandler(url: URL(fileURLWithPath: path)).perform([request])
    result[path] = (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }
}
let json = try JSONSerialization.data(withJSONObject: result, options: [.prettyPrinted,.sortedKeys])
FileHandle.standardOutput.write(json)
