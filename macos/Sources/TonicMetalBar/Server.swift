import AppKit
import Darwin
import Foundation

enum Phase { case stopped, downloading, starting, loading, running, error }

struct Holder: Equatable {
    var pid: Int32
    var name: String
}

enum Problem: Equatable {
    case portBusy(port: Int, holder: Holder?, suggested: Int?)
    case engine(String)
    case crashed(reason: String, retryIn: Int?, gaveUp: Bool)
    case noModels(path: String, other: String?, error: String?)
    case noBinary
    case noDir(String)
}

struct Stats {
    var cpu: Double?
    var memory: UInt64
    var uptime: TimeInterval
}

/// The settings a server is started with (all passed as the env vars tonic-metal already reads).
struct Launch: Equatable {
    var port: Int
    var network: Bool
    var precision: String
    var workDir: String
    var modelsDir: String
    var host: String { network ? "0.0.0.0" : "127.0.0.1" }

    /// The CoreML package tonic-metal would fail on, if one is missing (either the package or the
    /// `.mlmodelc` it compiles to will do, as in src/coreml.rs).
    func missingModel(_ precision: String) -> String? {
        ["VectorEstimator", "Vocoder"].lazy
            .map { (modelsDir as NSString).appendingPathComponent("coreml/\($0)_\(precision)") }
            .first { !FileManager.default.fileExists(atPath: $0 + ".mlpackage")
                && !FileManager.default.fileExists(atPath: $0 + ".mlmodelc") }
            .map { $0 + ".mlpackage" }
    }

    /// What a tonic-metal started elsewhere runs with: its cwd and env, defaulted as main.rs does.
    static func of(pid: pid_t, port: Int) -> Launch {
        let env = Net.environment(pid: pid)
        let work = Net.cwd(pid: pid) ?? current.workDir
        let models = env["MODELS_DIR"].map { $0.hasPrefix("/") ? $0 : (work as NSString).appendingPathComponent($0) }
        return Launch(
            port: port, network: ["0.0.0.0", "::", ""].contains(env["HOST"] ?? "127.0.0.1"),
            precision: env["COREML_PRECISION"] == "fp16" ? "fp16" : "fp32", workDir: work,
            modelsDir: models ?? (work as NSString).appendingPathComponent("models"))
    }

    /// A chosen models folder; picking the folder that contains `models/` (a repo clone) means that one.
    static func modelsFolder(_ path: String) -> String {
        let inner = (path as NSString).appendingPathComponent("models")
        return FileManager.default.fileExists(atPath: (inner as NSString).appendingPathComponent("coreml")) ? inner : path
    }

    static let defaultWorkDir = FileManager.default
        .urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("Tonic Metal").path

    static func registerDefaults() {
        UserDefaults.standard.register(defaults: [
            "port": 7789, "network": false, "precision": "fp32", "workDir": defaultWorkDir,
            "modelsDir": "", "modelsURL": ModelStore.defaultURL, "autoStart": true, "autoRestart": true, "lang": "system",
        ])
    }

    /// Any stored port (`defaults write` included) into the range the server can use; UInt16(port) traps outside it.
    static func clampPort(_ port: Int) -> Int { min(max(port, 1024), 65535) }

    static var current: Launch {
        let d = UserDefaults.standard
        let work = ((d.string(forKey: "workDir") ?? defaultWorkDir) as NSString).expandingTildeInPath
        let models = (d.string(forKey: "modelsDir") ?? "").trimmingCharacters(in: .whitespaces)
        return Launch(
            port: clampPort(d.integer(forKey: "port")), network: d.bool(forKey: "network"),
            precision: d.string(forKey: "precision") == "fp16" ? "fp16" : "fp32", workDir: work,  // as main.rs
            modelsDir: models.isEmpty ? (work as NSString).appendingPathComponent("models")
                : (models as NSString).expandingTildeInPath)
    }
}

/// Starts, watches and stops one tonic-metal server, or watches one started elsewhere.
@MainActor final class Server: ObservableObject {
    static let shared = Server()

    @Published private(set) var phase: Phase = .stopped
    @Published private(set) var problem: Problem?
    @Published private(set) var pid: pid_t?
    @Published private(set) var port: Int?
    /// Settings the running server uses (read from its environment when attached).
    @Published private(set) var launched: Launch?
    @Published private(set) var voices: Int?
    @Published private(set) var stats: Stats?
    @Published private(set) var needsRestart = false
    /// Bytes done / expected of the CoreML models download.
    @Published private(set) var download: (done: Int64, total: Int64)?

    let logs = LogStore()
    var attached: Bool { pid != nil && proc == nil }
    /// Settings of the running server, else the ones the next start uses.
    var config: Launch { launched ?? Launch.current }
    var workDir: String { config.workDir }
    var modelsDir: String { config.modelsDir }

    /// Polls fast only while someone looks (or the engine is loading); process exit is an event.
    var popoverOpen = false {
        didSet {
            guard popoverOpen != oldValue else { return }
            reschedule()
            if popoverOpen { Task { await poll() } }
        }
    }

    private var proc: Process?
    private var exitWatch: DispatchSourceProcess?
    private var timer: Timer?
    private var timerInterval: TimeInterval?
    private var stopping = false
    private var startAfterStop = false
    private var crashes: [Date] = []
    /// Scheduled lifecycle work (a start's checks and download, a crash retry, waiting for a stopped holder).
    private var pending: Task<Void, Never>?
    private var downloader: Downloader?
    private var lastCPU: (cpu: UInt64, at: UInt64)?
    private let session: URLSession = {
        let c = URLSessionConfiguration.ephemeral
        c.timeoutIntervalForRequest = 2
        return URLSession(configuration: c)
    }()

    private init() {
        Launch.registerDefaults()
        NotificationCenter.default.addObserver(
            forName: UserDefaults.didChangeNotification, object: nil, queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self else { return }
                if self.proc != nil, let launched = self.launched {
                    self.needsRestart = launched != Launch.current
                } else {
                    self.objectWillChange.send()  // stopped: the popover shows the current settings
                }
            }
        }
        if UserDefaults.standard.bool(forKey: "autoStart") { start() }
    }

    // MARK: control

    func start() {
        guard pid == nil, phase != .starting, phase != .downloading else { return }
        pending?.cancel()
        problem = nil
        let cfg = Launch.current
        launched = cfg
        guard let bin = Self.binary() else { return fail(.noBinary) }
        try? FileManager.default.createDirectory(atPath: cfg.workDir, withIntermediateDirectories: true)
        guard FileManager.default.isWritableFile(atPath: cfg.workDir) else { return fail(.noDir(cfg.workDir)) }
        phase = .starting
        pending = Task {
            let (free, holder) = await Task.detached {
                (Net.isFree(port: cfg.port, host: cfg.host), Net.holder(port: cfg.port))
            }.value
            guard !Task.isCancelled else { return }
            if !free || holder != nil { return await portBusy(cfg.port, holder) }
            // First start: fetch the CoreML models (the server itself downloads the ONNX ones).
            if let missing = cfg.missingModel(cfg.precision) {
                logs.note("\(missing) is missing, downloading the \(cfg.precision) models")
                do { try await fetchModels(cfg) } catch {
                    guard !Task.isCancelled else { return }
                    let other = cfg.precision == "fp16" ? "fp32" : "fp16"
                    logs.note("models download failed: \(error.localizedDescription)")
                    return fail(.noModels(path: missing, other: cfg.missingModel(other) == nil ? other : nil,
                                          error: error.localizedDescription))
                }
                guard !Task.isCancelled else { return }  // stopped while unpacking
                phase = .starting
            }
            launch(bin, cfg)
        }
    }

    func stop() {
        pending?.cancel()
        startAfterStop = false
        if phase == .downloading {
            phase = .stopped
            downloader?.cancel()
            return
        }
        guard let pid else {
            phase = .stopped
            problem = nil
            return
        }
        stopping = true
        kill(pid, SIGTERM)
        logs.note("stopping PID \(pid)")
        Task {
            try? await Task.sleep(nanoseconds: 5_000_000_000)
            if self.pid == pid {
                logs.note("PID \(pid) did not stop in 5 s, killing it")
                kill(pid, SIGKILL)
            }
        }
    }

    func restart() {
        guard pid != nil else { return start() }
        stop()
        startAfterStop = true
    }

    /// Switches to the first free port after the busy one and starts there.
    func use(port: Int) {
        UserDefaults.standard.set(port, forKey: "port")
        start()
    }

    func killHolder(_ h: Holder) {
        guard kill(h.pid, SIGTERM) == 0 else {
            return logs.note("could not stop PID \(h.pid): \(String(cString: strerror(errno)))")
        }
        logs.note("sent SIGTERM to \(h.name) (PID \(h.pid))")
        problem = nil
        phase = .starting
        let cfg = Launch.current
        pending = Task {
            // Up to 5 s for it to let go of the port.
            for _ in 0..<20 {
                if await Task.detached(operation: { Net.isFree(port: cfg.port, host: cfg.host) }).value { break }
                do { try await Task.sleep(nanoseconds: 250_000_000) } catch { return }  // stopped
            }
            guard !Task.isCancelled else { return }
            phase = .stopped
            start()
        }
    }

    /// App quit: stop our own server (not an attached one), waiting up to 5 s.
    func shutdownBlocking() {
        guard let proc, proc.isRunning else { return }
        stopping = true
        proc.terminate()
        for _ in 0..<50 where proc.isRunning { usleep(100_000) }
        if proc.isRunning { kill(proc.processIdentifier, SIGKILL) }
    }

    // MARK: lifecycle

    private func launch(_ bin: URL, _ cfg: Launch) {
        let p = Process()
        p.executableURL = bin
        p.currentDirectoryURL = URL(fileURLWithPath: cfg.workDir)
        var env = ProcessInfo.processInfo.environment
        env["PORT"] = String(cfg.port)
        env["HOST"] = cfg.host
        env["COREML_PRECISION"] = cfg.precision
        env["MODELS_DIR"] = cfg.modelsDir
        p.environment = env
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = pipe
        p.terminationHandler = { [weak self] p in Task { @MainActor in self?.exited(p) } }
        do { try p.run() } catch {
            logs.note("could not start \(bin.path): \(error.localizedDescription)")
            return fail(.noBinary)
        }
        logs.beginRun()
        logs.read(pipe.fileHandleForReading)
        proc = p
        pid = p.processIdentifier
        port = cfg.port
        needsRestart = cfg != Launch.current  // settings changed during the port check or download
        logs.note("started tonic-metal PID \(p.processIdentifier): \(cfg.host):\(cfg.port), \(cfg.precision), \((cfg.workDir as NSString).abbreviatingWithTildeInPath)")
        reschedule()
        Task { await poll() }
    }

    private func exited(_ p: Process) {
        guard p === proc else { return }
        let signal = p.terminationReason == .uncaughtSignal, code = p.terminationStatus, port = launched?.port
        clearRun()
        logs.note("tonic-metal exited with \(signal ? "signal" : "code") \(code)")
        if stopping { return stoppedCleanly() }
        // Exit code 2: tonic-metal's own port check failed (a race with another server).
        if !signal && code == 2, let port {
            phase = .starting
            pending = Task { await portBusy(port, await Task.detached { Net.holder(port: port) }.value) }
            return
        }
        let reason = t(signal ? "crash.signal" : "crash.code", code)
        crashes = crashes.filter { $0.timeIntervalSinceNow > -60 } + [Date()]
        let auto = UserDefaults.standard.bool(forKey: "autoRestart")
        let retry = auto && crashes.count <= Self.backoff.count ? Self.backoff[crashes.count - 1] : nil
        fail(.crashed(reason: reason, retryIn: retry, gaveUp: auto && retry == nil))
        if let retry {
            pending = Task {
                do { try await Task.sleep(nanoseconds: UInt64(retry) * 1_000_000_000) } catch { return }
                start()
            }
        }
    }

    /// Seconds before each automatic restart within a minute; then it gives up (L10n `crash.gave_up`).
    private static let backoff = [1, 5, 15]

    private func fetchModels(_ cfg: Launch) async throws {
        phase = .downloading
        download = nil
        let url = try ModelStore.url(cfg.precision)
        logs.note("downloading \(url.absoluteString)")
        let d = Downloader { done, total in Task { @MainActor in self.download = (done, total) } }
        downloader = d
        defer { if downloader === d { downloader = nil; download = nil } }  // not a newer download's
        let zip = try await d.fetch(url)
        defer { try? FileManager.default.removeItem(at: zip) }
        try await Task.detached { try ModelStore.install(zip, into: cfg) }.value
        logs.note("\(cfg.precision) models installed in \(cfg.modelsDir)")
    }

    private func attach(_ h: Holder, port: Int) {
        let src = DispatchSource.makeProcessSource(identifier: h.pid, eventMask: .exit, queue: .main)
        src.setEventHandler { [weak self] in
            MainActor.assumeIsolated {
                guard let self, self.pid == h.pid else { return }
                self.clearRun()
                self.logs.note("attached server PID \(h.pid) exited")
                if self.stopping { self.stoppedCleanly() } else { self.phase = .stopped }
            }
        }
        src.resume()
        exitWatch = src
        pid = h.pid
        self.port = port
        launched = Launch.of(pid: h.pid, port: port)
        phase = .running
        problem = nil
        logs.note("port \(port) is served by tonic-metal PID \(h.pid) started elsewhere: watching it")
        reschedule()
        Task { await poll() }
    }

    private func portBusy(_ port: Int, _ holder: Holder?) async {
        // Our own server, started from a terminal or a previous app run: just watch it.
        if let holder, holder.name == "tonic-metal" { return attach(holder, port: port) }
        let host = Launch.current.host
        let suggested = await Task.detached { Net.freePort(after: port, host: host) }.value
        logs.note("port \(port) is in use by \(holder.map { "\($0.name) PID \($0.pid)" } ?? "an unknown process")")
        fail(.portBusy(port: port, holder: holder, suggested: suggested))
    }

    private func stoppedCleanly() {
        stopping = false
        phase = .stopped
        problem = nil
        if startAfterStop {
            startAfterStop = false
            start()
        }
    }

    private func clearRun() {
        proc = nil
        exitWatch?.cancel()
        exitWatch = nil
        pid = nil
        port = nil
        launched = nil
        stats = nil
        lastCPU = nil
        voices = nil
        needsRestart = false
        reschedule()
    }

    private func fail(_ p: Problem) {
        problem = p
        phase = .error
    }

    // MARK: status

    private func reschedule() {
        let interval: TimeInterval? =
            pid == nil ? nil : popoverOpen || phase == .starting || phase == .loading ? 2 : 60
        guard interval != timerInterval else { return }
        timer?.invalidate()
        timer = nil
        timerInterval = interval
        guard let interval else { return }
        let t = Timer(timeInterval: interval, repeats: true) { [weak self] _ in
            Task { @MainActor in await self?.poll() }
        }
        t.tolerance = interval / 5
        RunLoop.main.add(t, forMode: .common)
        timer = t
    }

    private func poll() async {
        guard let pid, let port else { return }
        stats = sample(pid)
        let health = await get(port, "/v1/health")
        guard self.pid == pid else { return }
        guard let health else { return reschedule() }  // not listening yet
        voices = health["voices_loaded"] as? Int
        switch health["status"] as? String {
        case "ok":
            phase = .running
            if case .engine = problem { problem = nil }
        case "loading":
            phase = .loading
        default:
            let cfg = await get(port, "/api/config")
            guard self.pid == pid else { return }
            fail(.engine(cfg?["engine_error"] as? String ?? "unknown error"))
        }
        reschedule()
    }

    private func get(_ port: Int, _ path: String) async -> [String: Any]? {
        guard let url = URL(string: "http://127.0.0.1:\(port)\(path)"),
              let (data, _) = try? await session.data(from: url)
        else { return nil }
        return (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
    }

    /// CPU % (of one core, like Activity Monitor), memory footprint and uptime.
    private func sample(_ pid: pid_t) -> Stats? {
        var info = rusage_info_v4()
        let rc = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) {
                proc_pid_rusage(pid, RUSAGE_INFO_V4, $0)
            }
        }
        guard rc == 0 else { return nil }
        // ri_*_time and ri_proc_start_abstime are mach ticks on Apple Silicon, like mach_absolute_time.
        let now = mach_absolute_time(), cpu = info.ri_user_time + info.ri_system_time
        var pct: Double?
        if let last = lastCPU, now > last.at, cpu >= last.cpu {
            pct = Double(cpu - last.cpu) / Double(now - last.at) * 100
        }
        lastCPU = (cpu, now)
        return Stats(cpu: pct, memory: info.ri_phys_footprint,
                     uptime: Net.seconds(ticks: now - info.ri_proc_start_abstime))
    }

    static func binary() -> URL? {
        let candidates = [
            ProcessInfo.processInfo.environment["TONIC_METAL_BIN"],
            Bundle.main.executableURL?.deletingLastPathComponent().appendingPathComponent("tonic-metal").path,
        ]
        return candidates.compactMap { $0 }
            .first { FileManager.default.isExecutableFile(atPath: $0) }
            .map { URL(fileURLWithPath: $0) }
    }
}

// MARK: - models download

/// CoreML models from the `models-v1` release (built by .github/workflows/models.yml), so the app
/// needs nothing but itself. `-modelsURL` (a setting) points elsewhere, e.g. for tests.
enum ModelStore {
    static let defaultURL = "https://github.com/gatisr/tonic-metal/releases/download/models-v1"

    nonisolated static func url(_ precision: String) throws -> URL {
        let base = UserDefaults.standard.string(forKey: "modelsURL") ?? defaultURL
        guard let url = URL(string: "\(base)/coreml-\(precision).zip") else { throw Failure("bad models URL: \(base)") }
        return url
    }

    /// Unpacks `coreml-<precision>.zip` (the two .mlpackage folders) into `<models>/coreml`: into a
    /// staging folder first, so an interrupted unpack never leaves a half package that looks installed.
    nonisolated static func install(_ zip: URL, into cfg: Launch) throws {
        let fm = FileManager.default
        let dest = URL(fileURLWithPath: cfg.modelsDir).appendingPathComponent("coreml")
        let stage = dest.appendingPathComponent(".unpacking")
        try? fm.removeItem(at: stage)
        try fm.createDirectory(at: stage, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: stage) }
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
        p.arguments = ["-x", "-k", zip.path, stage.path]
        try p.run()
        p.waitUntilExit()
        guard p.terminationStatus == 0 else { throw Failure("could not unpack \(zip.lastPathComponent)") }
        for name in try fm.contentsOfDirectory(atPath: stage.path) {
            let to = dest.appendingPathComponent(name)
            try? fm.removeItem(at: to)
            // The server compiles each package once into .mlmodelc and prefers it: drop the stale one.
            try? fm.removeItem(at: to.deletingPathExtension().appendingPathExtension("mlmodelc"))
            try fm.moveItem(at: stage.appendingPathComponent(name), to: to)
        }
        if let missing = cfg.missingModel(cfg.precision) { throw Failure("\(missing) is not in the download") }
    }
}

struct Failure: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

/// One file download with progress; `cancel()` makes `fetch` throw.
final class Downloader: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
    private let progress: @Sendable (Int64, Int64) -> Void
    private var continuation: CheckedContinuation<URL, Error>?
    private var task: URLSessionDownloadTask?
    private var result: Result<URL, Error>?

    init(progress: @escaping @Sendable (Int64, Int64) -> Void) { self.progress = progress }

    func fetch(_ url: URL) async throws -> URL {
        try await withCheckedThrowingContinuation { c in
            continuation = c
            let session = URLSession(configuration: .default, delegate: self, delegateQueue: nil)
            task = session.downloadTask(with: url)
            task?.resume()
        }
    }

    func cancel() { task?.cancel() }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didWriteData _: Int64,
                    totalBytesWritten done: Int64, totalBytesExpectedToWrite total: Int64) {
        progress(done, total)
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
        if let http = downloadTask.response as? HTTPURLResponse, http.statusCode != 200 {
            result = .failure(Failure("HTTP \(http.statusCode) for \(downloadTask.originalRequest?.url?.absoluteString ?? "")"))
            return
        }
        // The file is deleted when this returns: keep it.
        let keep = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".zip")
        result = Result { try FileManager.default.moveItem(at: location, to: keep); return keep }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        session.finishTasksAndInvalidate()  // the session holds its delegate
        continuation?.resume(with: error.map { .failure($0) } ?? result ?? .failure(Failure("empty download")))
        continuation = nil
    }
}

// MARK: - updates

/// A newer app release than this one, from the latest GitHub release (as install.sh takes it).
@MainActor final class Updates: ObservableObject {
    static let shared = Updates()
    /// nil when run outside the app bundle (`swift run`): then nothing is checked.
    static let current = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String

    @Published private(set) var newer: (version: String, page: URL)?

    private init() {
        guard let current = Self.current else { return }
        Task {
            while true {
                await check(current)
                try? await Task.sleep(nanoseconds: 24 * 3600 * 1_000_000_000)
            }
        }
    }

    private func check(_ current: String) async {
        guard let api = URL(string: "https://api.github.com/repos/gatisr/tonic-metal/releases/latest"),
              let (data, _) = try? await URLSession.shared.data(from: api),
              let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let tag = json["tag_name"] as? String,
              let page = (json["html_url"] as? String).flatMap(URL.init(string:))
        else { return }  // offline or rate-limited: try again tomorrow
        let latest = tag.hasPrefix("v") ? String(tag.dropFirst()) : tag
        newer = Self.isNewer(latest, than: current) ? (latest, page) : nil
    }

    nonisolated static func isNewer(_ latest: String, than current: String) -> Bool {
        latest.compare(current, options: .numeric) == .orderedDescending  // 0.10.0 > 0.9.0
    }
}

// MARK: - ports and processes

enum Net {
    /// Whether tonic-metal could serve `port`: binds like it does (SO_REUSEADDR), and also nothing
    /// answers on loopback, since that bind still succeeds over another process's wildcard listener.
    /// Only a refused connection counts as free: a listener too busy to answer in time is still there.
    nonisolated static func isFree(port: Int, host: String) -> Bool {
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = in_port_t(UInt16(port).bigEndian)
        addr.sin_addr.s_addr = host == "0.0.0.0" ? 0 : inet_addr("127.0.0.1")
        /// 0 on success, else the errno; non-blocking, so a connect waits at most 300 ms.
        func call(_ f: (Int32, UnsafePointer<sockaddr>, socklen_t) -> Int32) -> Int32 {
            let s = socket(AF_INET, SOCK_STREAM, 0)
            guard s >= 0 else { return errno }
            defer { close(s) }
            var one: Int32 = 1
            setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, socklen_t(MemoryLayout<Int32>.size))
            _ = fcntl(s, F_SETFL, O_NONBLOCK)
            let rc = withUnsafePointer(to: &addr) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                    f(s, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
                }
            }
            guard rc != 0 else { return 0 }
            guard errno == EINPROGRESS else { return errno }
            var p = pollfd(fd: s, events: Int16(POLLOUT), revents: 0)
            guard poll(&p, 1, 300) == 1 else { return ETIMEDOUT }
            var err: Int32 = 0, len = socklen_t(MemoryLayout<Int32>.size)
            getsockopt(s, SOL_SOCKET, SO_ERROR, &err, &len)
            return err
        }
        guard call(bind) == 0 else { return false }
        addr.sin_addr.s_addr = inet_addr("127.0.0.1")
        return call(connect) == ECONNREFUSED
    }

    nonisolated static func freePort(after port: Int, host: String) -> Int? {
        (port + 1..<min(port + 101, 65536)).first { isFree(port: $0, host: host) }
    }

    /// The process listening on `port` (only processes of this user are visible without root).
    nonisolated static func holder(port: Int) -> Holder? {
        parseHolder(run("/usr/sbin/lsof", ["-nP", "-iTCP:\(port)", "-sTCP:LISTEN", "-Fpc"]))
    }

    nonisolated static func parseHolder(_ lsof: String) -> Holder? {
        let lines = lsof.split(separator: "\n")
        guard let pid = lines.first(where: { $0.hasPrefix("p") }).flatMap({ Int32($0.dropFirst()) })
        else { return nil }
        let name = lines.first { $0.hasPrefix("c") }.map { String($0.dropFirst()) }
        return Holder(pid: pid, name: name ?? "?")
    }

    nonisolated static func cwd(pid: pid_t) -> String? {
        run("/usr/sbin/lsof", ["-a", "-p", "\(pid)", "-d", "cwd", "-Fn"])
            .split(separator: "\n").first { $0.hasPrefix("n") }.map { String($0.dropFirst()) }
    }

    /// Environment of a process of this user (KERN_PROCARGS2: argc, exec path, argv, then env).
    nonisolated static func environment(pid: pid_t) -> [String: String] {
        var mib = [CTL_KERN, KERN_PROCARGS2, pid]
        var size = 0
        guard sysctl(&mib, 3, nil, &size, nil, 0) == 0, size > 4 else { return [:] }
        var buf = [UInt8](repeating: 0, count: size)
        guard sysctl(&mib, 3, &buf, &size, nil, 0) == 0, size > 4 else { return [:] }
        let argc = buf.withUnsafeBytes { Int($0.load(as: Int32.self)) }
        let strings = buf[4..<size].split(separator: 0).map { String(decoding: $0, as: UTF8.self) }
        var env: [String: String] = [:]
        for s in strings.dropFirst(1 + argc) {
            guard let eq = s.firstIndex(of: "=") else { continue }
            env[String(s[..<eq])] = String(s[s.index(after: eq)...])
        }
        return env
    }

    nonisolated static func seconds(ticks: UInt64) -> TimeInterval {
        var tb = mach_timebase_info_data_t()
        mach_timebase_info(&tb)
        return Double(ticks) * Double(tb.numer) / Double(tb.denom) / 1e9
    }

    private nonisolated static func run(_ tool: String, _ args: [String]) -> String {
        let p = Process(), out = Pipe()
        p.executableURL = URL(fileURLWithPath: tool)
        p.arguments = args
        p.standardOutput = out
        p.standardError = FileHandle.nullDevice
        guard (try? p.run()) != nil else { return "" }
        let data = out.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        return String(decoding: data, as: UTF8.self)
    }
}

// MARK: - logs

enum Level { case info, warn, error }

struct LogLine: Identifiable {
    let id: Int
    let text: String
    let level: Level
}

/// Last 2000 lines in memory for the Logs window; everything in ~/Library/Logs/Tonic Metal.
@MainActor final class LogStore: ObservableObject {
    static let fileURL = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent("Library/Logs/Tonic Metal/tonic-metal.log")

    @Published private(set) var lines: [LogLine] = []
    private var nextID = 0
    private var runStart = 0
    private let file = LogFile(url: fileURL)

    /// Last warning or error of the current run, for the crash card.
    var lastProblem: String? { lines.last { $0.id >= runStart && $0.level != .info }?.text }

    func beginRun() { runStart = nextID }

    func read(_ handle: FileHandle) {
        let file = self.file, partial = Box()
        handle.readabilityHandler = { [weak self] h in
            let data = h.availableData
            if data.isEmpty {  // EOF: the process closed its output
                h.readabilityHandler = nil
                partial.data.append(0x0A)
            } else {
                file.write(data)
                partial.data.append(data)
            }
            guard let nl = partial.data.lastIndex(of: 0x0A) else { return }
            let text = String(decoding: partial.data[..<nl], as: UTF8.self)
            partial.data = Data(partial.data[(nl + 1)...])
            Task { @MainActor in self?.add(text.components(separatedBy: "\n")) }
        }
    }

    /// An event of the app itself, marked with ▸ so it stands out from the server's lines.
    func note(_ msg: String) {
        let line = "▸ \(ISO8601DateFormatter().string(from: Date())) \(msg)"
        file.write(Data((line + "\n").utf8))
        add([line])
    }

    func clear() { lines.removeAll() }

    private func add(_ texts: [String]) {
        for t in texts where !t.isEmpty {
            lines.append(LogLine(id: nextID, text: t, level: Self.level(t)))
            nextID += 1
        }
        if lines.count > 2200 { lines.removeFirst(lines.count - 2000) }
    }

    nonisolated static func level(_ line: String) -> Level {
        // ` ERROR ` from tracing; `Error:` is how main prints the error it exits with (anyhow).
        line.contains(" ERROR ") || line.hasPrefix("Error:") ? .error : line.contains(" WARN ") ? .warn : .info
    }
}

private final class Box: @unchecked Sendable { var data = Data() }

/// Appends on its own queue; rotates to `.1` at 5 MB.
private final class LogFile: @unchecked Sendable {
    private let url: URL
    private let queue = DispatchQueue(label: "tonic-metal.logfile")
    private var handle: FileHandle?
    private var size: UInt64 = 0

    init(url: URL) { self.url = url }

    func write(_ data: Data) {
        queue.async { [self] in
            if handle == nil { open() }
            if size > 5_000_000 {
                try? handle?.close()
                let old = url.appendingPathExtension("1")
                try? FileManager.default.removeItem(at: old)
                try? FileManager.default.moveItem(at: url, to: old)
                open()
            }
            try? handle?.write(contentsOf: data)
            size += UInt64(data.count)
        }
    }

    private func open() {
        let fm = FileManager.default
        try? fm.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        if !fm.fileExists(atPath: url.path) { fm.createFile(atPath: url.path, contents: nil) }
        handle = try? FileHandle(forWritingTo: url)
        size = (try? handle?.seekToEnd()) ?? 0
    }
}
