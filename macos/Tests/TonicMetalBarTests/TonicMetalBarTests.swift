import Darwin
import Foundation
import Testing
@testable import TonicMetalBar

@Test func parsesLsofHolder() {
    #expect(Net.parseHolder("p812\nccom.docker.backend\nf12\nn*:7789\n") == Holder(pid: 812, name: "com.docker.backend"))
    #expect(Net.parseHolder("") == nil)
}

@Test func everyStringIsTranslated() {
    #expect(Set(L10n.en.keys) == Set(L10n.lv.keys))
    // Same placeholders, so String(format:) never reads a missing argument.
    for (key, en) in L10n.en {
        #expect(en.components(separatedBy: "%@").count == L10n.lv[key]?.components(separatedBy: "%@").count, "\(key)")
    }
}

@Test func busyPortIsSkipped() throws {
    // Hold a port the way another server would (wildcard listener), then look for one.
    let s = socket(AF_INET, SOCK_STREAM, 0)
    defer { close(s) }
    var addr = sockaddr_in()
    addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
    addr.sin_family = sa_family_t(AF_INET)
    var len = socklen_t(MemoryLayout<sockaddr_in>.size)
    let ok = withUnsafeMutablePointer(to: &addr) {
        $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
            bind(s, $0, len) == 0 && listen(s, 1) == 0 && getsockname(s, $0, &len) == 0
        }
    }
    try #require(ok)
    let port = Int(UInt16(bigEndian: addr.sin_port))
    #expect(!Net.isFree(port: port, host: "127.0.0.1"))  // shadowing case: specific bind over wildcard
    #expect(!Net.isFree(port: port, host: "0.0.0.0"))
    // Nobody accepts: on macOS 15 (CI) the backlog fills and connects stop answering. Still busy, and fast
    // (a blocking connect took 75 s there and then counted the port as free).
    let start = Date()
    for _ in 0..<4 { #expect(!Net.isFree(port: port, host: "127.0.0.1")) }
    #expect(Date().timeIntervalSince(start) < 3)
    #expect(Net.freePort(after: port - 1, host: "127.0.0.1") != port)
    #expect(Net.holder(port: port)?.pid == getpid())
}

@Test func portsStayInRange() {
    #expect(Net.freePort(after: 65535, host: "127.0.0.1") == nil)  // an empty range, not a trap
    #expect(Launch.clampPort(70000) == 65535)
    #expect(Launch.clampPort(0) == 1024)
    #expect(Launch.clampPort(7789) == 7789)
}

@Test func logLevels() {
    #expect(LogStore.level("2026-12-06T09:33:35Z ERROR tonic_metal: port busy") == .error)
    #expect(LogStore.level("2026-12-06T09:33:35Z  WARN ort: slow") == .warn)
    #expect(LogStore.level("Error: database schema v3 is not supported") == .error)
    #expect(LogStore.level("2026-12-06T09:33:35Z  INFO tonic_studio: listening") == .info)
}

@Test func findsMissingModels() throws {
    let fm = FileManager.default
    let root = fm.temporaryDirectory.appendingPathComponent("tm-test-\(getpid())").path
    defer { try? fm.removeItem(atPath: root) }
    let models = root + "/models"
    try fm.createDirectory(atPath: models + "/coreml/VectorEstimator_fp16.mlmodelc", withIntermediateDirectories: true)
    let cfg = Launch(port: 7789, network: false, precision: "fp16", workDir: root, modelsDir: models)
    #expect(cfg.missingModel("fp16") == models + "/coreml/Vocoder_fp16.mlpackage")
    try fm.createDirectory(atPath: models + "/coreml/Vocoder_fp16.mlpackage", withIntermediateDirectories: true)
    #expect(cfg.missingModel("fp16") == nil)
    #expect(cfg.missingModel("fp32") != nil)
    // Picking the repo clone instead of its models/ still finds the models.
    #expect(Launch.modelsFolder(root) == models)
    #expect(Launch.modelsFolder(models) == models)
}

@Test func readsProcessEnvironment() {
    let env = Net.environment(pid: getpid())
    #expect(env["HOME"] == ProcessInfo.processInfo.environment["HOME"])
    #expect(env["PATH"] == ProcessInfo.processInfo.environment["PATH"])
}

@Test func installsDownloadedModels() async throws {
    let fm = FileManager.default
    let root = fm.temporaryDirectory.appendingPathComponent("tm-dl-\(getpid())")
    defer { try? fm.removeItem(at: root) }
    // A release-shaped zip: the two packages at its top level.
    let stage = root.appendingPathComponent("stage")
    for name in ["VectorEstimator_fp16.mlpackage", "Vocoder_fp16.mlpackage"] {
        try fm.createDirectory(at: stage.appendingPathComponent("\(name)/Data"), withIntermediateDirectories: true)
        try Data("w".utf8).write(to: stage.appendingPathComponent("\(name)/Data/weights.bin"))
    }
    let zip = root.appendingPathComponent("coreml-fp16.zip")
    let p = try Process.run(URL(fileURLWithPath: "/usr/bin/ditto"), arguments: ["-c", "-k", stage.path, zip.path])
    p.waitUntilExit()
    // Through the downloader too (file URL), as the app does with the release URL.
    let downloader = Downloader(progress: { _, _ in })
    let fetched = try await downloader.fetch(zip)
    let models = root.appendingPathComponent("models").path
    let cfg = Launch(port: 7789, network: false, precision: "fp16", workDir: root.path, modelsDir: models)
    #expect(cfg.missingModel("fp16") != nil)
    // A compiled model left from older packages must not outlive them.
    let stale = models + "/coreml/Vocoder_fp16.mlmodelc"
    try fm.createDirectory(atPath: stale, withIntermediateDirectories: true)
    try ModelStore.install(fetched, into: cfg)
    #expect(cfg.missingModel("fp16") == nil)
    #expect(!fm.fileExists(atPath: stale))
    #expect(!fm.fileExists(atPath: models + "/coreml/.unpacking"))
    // A zip without the chosen precision's models is an error, not a silent success.
    let fp32 = Launch(port: 7789, network: false, precision: "fp32", workDir: root.path, modelsDir: models)
    var threw = false
    do { try ModelStore.install(fetched, into: fp32) } catch { threw = true }
    #expect(threw)
}

@Test func comparesVersions() {
    #expect(Updates.isNewer("0.10.0", than: "0.9.0"))
    #expect(Updates.isNewer("1.0.0", than: "0.9.9"))
    #expect(!Updates.isNewer("0.2.0", than: "0.2.0"))
    #expect(!Updates.isNewer("0.1.9", than: "0.2.0"))
}

@Test func decodesModelsList() throws {
    let json = #"[{"engine":"supertonic","state":"ready","mode":"pinned","idle_minutes":10,"idle_left_s":null,"download_pct":null,"error":null,"text_rules":true},{"engine":"omnivoice","state":"downloading","mode":"idle","download_pct":42}]"#
    let m = try JSONDecoder().decode([EngineModel].self, from: Data(json.utf8))
    #expect(m.count == 2 && m[0].idleMinutes == 10 && m[0].error == nil)
    #expect(m[1].downloadPct == 42 && m[1].idleMinutes == nil)
}

@Test func decodesStatsWithTwoEngines() throws {
    let json = #"{"uptime_s":12,"server":{"cpu_pct":1.5,"footprint_mb":40.2},"engines":[{"name":"supertonic","child":null,"last":{"chars":30,"audio_s":2.1,"wall_s":0.3,"rtf":0.14,"steps":10}},{"name":"omnivoice","child":{"pid":123,"cpu_pct":0.1,"footprint_mb":880.0},"last":null}]}"#
    let s = try JSONDecoder().decode(EngineStats.self, from: Data(json.utf8))
    #expect(s.engines[0].child == nil && s.engines[0].last?.rtf == 0.14)
    #expect(s.engines[1].child?.footprintMb == 880.0 && s.engines[1].last == nil)
}

@Test func aDisabledEngineReadsOffInBothLanguages() throws {
    let json = #"[{"engine":"voxtream","state":"disabled","mode":"idle"}]"#
    let m = try JSONDecoder().decode([EngineModel].self, from: Data(json.utf8))
    #expect(m[0].state == "disabled")
    for table in [L10n.en, L10n.lv] {
        #expect(table["model.disabled"] != nil && table["turn_on"] != nil)
    }
    #expect(L10n.en["model.disabled"] == "Off")
}
