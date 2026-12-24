import Foundation
import Vision

struct Reading: Encodable {
    let patch: Int
    let rotation: String
    let number: String
    let confidence: Float
    let bounds: [Double]
}

let manifest = URL(fileURLWithPath: CommandLine.arguments[1])
let paths = try JSONDecoder().decode([String].self, from: Data(contentsOf: manifest))
let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.usesLanguageCorrection = false
request.minimumTextHeight = 0.15
if let devices = try? request.supportedComputeStageDevices,
   let cpu = devices[.main]?.first(where: { String(describing: $0).contains("CPU") }) {
    request.setComputeDevice(cpu, for: .main)
}
var readings: [Reading] = []
var processed = 0
for (patch, path) in paths.enumerated() {
    let handler = VNImageRequestHandler(url: URL(fileURLWithPath: path))
    do {
        try handler.perform([request])
        processed += 1
    } catch {
        if processed == 0 && patch == paths.count - 1 {
            let message = "Apple Vision could not read any of the jersey crops. \(error)\n"
            FileHandle.standardError.write(Data(message.utf8))
            exit(1)
        }
        continue
    }
    for result in request.results ?? [] {
        guard let candidate = result.topCandidates(1).first else { continue }
        let number = candidate.string.trimmingCharacters(in: .whitespaces)
        guard number.range(of: "^[0-9]{1,2}$", options: .regularExpression) != nil else { continue }
        let box = result.boundingBox
        readings.append(Reading(patch: patch, rotation: "native", number: number, confidence: candidate.confidence,
                                bounds: [box.minX, 1 - box.maxY, box.maxX, 1 - box.minY]))
    }
}
FileHandle.standardOutput.write(try JSONEncoder().encode(readings))
