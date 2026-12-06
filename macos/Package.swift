// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "TonicMetalBar",
    platforms: [.macOS(.v13)],
    targets: [
        .executableTarget(name: "TonicMetalBar"),
        .testTarget(name: "TonicMetalBarTests", dependencies: ["TonicMetalBar"]),
    ]
)
