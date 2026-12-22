import SwiftUI

private let percentTotal = 100.0

/// `GET /api/models` entry: one engine's model lifecycle, as the server reports it.
struct EngineModel: Codable, Equatable, Identifiable {
    var engine: String
    var state: String
    var mode: String
    var idleMinutes: Int?
    var idleLeftS: Int?
    var downloadPct: Int?
    var error: String?
    var id: String { engine }
    enum CodingKeys: String, CodingKey {
        case engine, state, mode, error
        case idleMinutes = "idle_minutes", idleLeftS = "idle_left_s", downloadPct = "download_pct"
    }
}

/// `GET /api/stats`: the server's own load plus one worker per engine.
struct EngineStats: Codable, Equatable {
    struct Proc: Codable, Equatable {
        var pid: Int?
        var cpuPct: Double
        var footprintMb: Double
        enum CodingKeys: String, CodingKey { case pid, cpuPct = "cpu_pct", footprintMb = "footprint_mb" }
    }
    struct Last: Codable, Equatable { var rtf: Double? }
    struct Engine: Codable, Equatable {
        var name: String
        var child: Proc?
        var last: Last?
    }
    var server: Proc?
    var engines: [Engine]
}

@MainActor final class EnginesModel: ObservableObject {
    static let pollInterval: Duration = .seconds(3)
    static let requestTimeout: TimeInterval = 2
    static let modes = ["pinned", "idle", "on_demand"]
    @Published private(set) var models: [EngineModel] = []
    @Published private(set) var stats: EngineStats?
    private let session: URLSession = {
        let c = URLSessionConfiguration.ephemeral
        c.timeoutIntervalForRequest = EnginesModel.requestTimeout
        return URLSession(configuration: c)
    }()

    func poll(_ port: Int) async {
        models = await fetch(port, "/api/models", "GET", [EngineModel].self) ?? []
        stats = await fetch(port, "/api/stats", "GET", EngineStats.self)
    }

    /// Asks the server (it decides); then refreshes.
    func request(_ port: Int, _ engine: String, _ action: String? = nil, body: [String: Any]? = nil) {
        Task {
            _ = await fetch(port, "/api/models/\(engine)" + (action.map { "/" + $0 } ?? ""),
                            action == nil ? "PATCH" : "POST", EngineModel.self, body)
            await poll(port)
        }
    }

    private func fetch<T: Decodable>(_ port: Int, _ path: String, _ method: String, _ type: T.Type,
                                     _ body: [String: Any]? = nil) async -> T? {
        guard let url = URL(string: "http://127.0.0.1:\(port)\(path)") else { return nil }
        var r = URLRequest(url: url)
        r.httpMethod = method
        r.setValue("http://127.0.0.1:\(port)", forHTTPHeaderField: "Origin")
        if let body {
            r.setValue("application/json", forHTTPHeaderField: "Content-Type")
            r.httpBody = try? JSONSerialization.data(withJSONObject: body)
        }
        guard let (data, _) = try? await session.data(for: r) else { return nil }
        return try? JSONDecoder().decode(T.self, from: data)
    }
}

/// One row per engine: state, mode, Load / Unload, worker CPU / RAM, last RTF.
struct EnginesView: View {
    static let bytesPerMB: Double = 1_048_576
    let port: Int
    @StateObject private var m = EnginesModel()

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            ForEach(m.models) { e in engineRow(e) }
        }
        .font(.callout)
        .task(id: port) {
            while !Task.isCancelled {
                await m.poll(port)
                try? await Task.sleep(for: EnginesModel.pollInterval)
            }
        }
    }

    private func engineRow(_ e: EngineModel) -> some View {
        let st = m.stats?.engines.first { $0.name == e.engine }
        let busy = e.state == "downloading" || e.state == "loading"
        return VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 6) {
                Text(t("engine.\(e.engine)") + " · " + t("model.\(e.state)")).fontWeight(.semibold)
                if e.state == "downloading", let pct = e.downloadPct { Text("\(pct) %").monospacedDigit() }
                if e.state == "disabled" {
                    Button(t("turn_on")) { m.request(port, e.engine, body: ["enabled": true]) }
                        .buttonStyle(.borderless)
                } else {
                    controls(e, busy: busy)
                }
            }
            if e.state == "downloading", let pct = e.downloadPct { ProgressView(value: Double(pct), total: percentTotal) }
            if let err = e.error { Text(err).font(.caption).foregroundStyle(.red).lineLimit(2) }
            Text(workerLine(st)).font(.caption).foregroundStyle(.secondary)
        }
    }

    /// Mode menu and Load / Unload of a turned-on engine.
    @ViewBuilder private func controls(_ e: EngineModel, busy: Bool) -> some View {
        Menu(t("mode.\(e.mode)")) {
            ForEach(EnginesModel.modes, id: \.self) { mode in
                Button(t("mode.\(mode)")) { m.request(port, e.engine, body: ["mode": mode]) }
            }
        }
        .menuStyle(.borderlessButton).fixedSize()
        if e.state == "ready" || e.state == "busy" {
            Button(t("unload")) { m.request(port, e.engine, "unload") }.buttonStyle(.borderless)
        } else if busy {
            Button(t(e.state == "loading" ? "model.loading" : "model.downloading")) {}
                .buttonStyle(.borderless).disabled(true).help(t("engine.busy_help"))
        } else {
            Button(t("load_model")) { m.request(port, e.engine, "load") }.buttonStyle(.borderless)
        }
    }

    private func workerLine(_ st: EngineStats.Engine?) -> String {
        var parts: [String] = []
        if let c = st?.child {
            parts.append("CPU " + String(format: "%.0f %%", c.cpuPct) + " · RAM "
                + ByteCountFormatter.string(fromByteCount: Int64(c.footprintMb * EnginesView.bytesPerMB), countStyle: .memory))
        } else {
            parts.append(t("engine.no_worker"))
        }
        if let rtf = st?.last?.rtf { parts.append("RTF " + String(format: "%.2f", rtf)) }
        return parts.joined(separator: " · ")
    }
}
