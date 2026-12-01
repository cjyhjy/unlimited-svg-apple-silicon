// Offline rendering of an original SwiftUI software interface. macOS 13+.
import SwiftUI
import AppKit
import Foundation

struct RunHistory: View {
    let rows = [("Image encoder", "2.8 s"), ("Decoder baseline", "6.1 s"), ("Precision check", "4.3 s")]
    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            HStack { Text("Run history").font(.largeTitle.bold()); Spacer(); Button("Refresh") {} }
            Grid(alignment: .leading, horizontalSpacing: 35, verticalSpacing: 15) {
                GridRow { Text("Experiment"); Text("Duration"); Text("Status") }.bold()
                Divider()
                ForEach(rows.indices, id: \.self) { i in
                    GridRow { Text(rows[i].0); Text(rows[i].1); Label("Complete", systemImage: "checkmark.circle").foregroundColor(.green) }
                }
            }.padding(20).background(.white).cornerRadius(8)
        }.padding(26).frame(width: 520, height: 300)
         .background(Color(red: 0.93, green: 0.95, blue: 0.96))
         .environment(\.colorScheme, .light)
    }
}

@MainActor func exportScreen() throws {
    let renderer = ImageRenderer(content: RunHistory())
    renderer.scale = 1.5
    guard let cg = renderer.cgImage, let png = NSBitmapImageRep(cgImage: cg).representation(using: .png, properties: [:]) else {
        throw NSError(domain: "ImageRenderer", code: 1)
    }
    try png.write(to: URL(fileURLWithPath: "benchmarks/fixtures/interface.png"))
}
try MainActor.assumeIsolated { try exportScreen() }
