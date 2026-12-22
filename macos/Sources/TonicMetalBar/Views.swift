import AppKit
import ServiceManagement
import SwiftUI

// MARK: - menu bar popover

struct PopoverView: View {
    @EnvironmentObject var s: Server
    @ObservedObject private var updates = Updates.shared
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            header
            if let p = s.problem { ProblemCard(problem: p, show: show) }
            if s.phase == .downloading { downloadCard }
            details
            if s.needsRestart { RestartToApply() }
            controls
            if let u = updates.newer {
                Button { NSWorkspace.shared.open(u.page) } label: {
                    Label(t("update.available", u.version), systemImage: "arrow.down.circle.fill")
                }
                .buttonStyle(.borderless)
                .help(t("update.help"))
            }
            Divider()
            HStack(spacing: 14) {
                Button { show("logs") } label: { Label(t("logs"), systemImage: "text.alignleft") }
                Button { show("settings") } label: { Label(t("settings"), systemImage: "gearshape") }
                    .keyboardShortcut(",")
                Spacer()
                Button { NSApp.terminate(nil) } label: { Label(t("quit"), systemImage: "power") }
                    .keyboardShortcut("q")
            }
            .buttonStyle(.borderless)
            .foregroundStyle(.secondary)
        }
        .padding(16)
        .frame(width: 360)
        .onAppear { s.popoverOpen = true }
        .onReceive(NotificationCenter.default.publisher(for: NSWindow.didBecomeKeyNotification)) {
            if isBarWindow($0) { s.popoverOpen = true }
        }
        .onReceive(NotificationCenter.default.publisher(for: NSWindow.didResignKeyNotification)) {
            if isBarWindow($0) { s.popoverOpen = false }
        }
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Circle().fill(s.phase.color).frame(width: 9, height: 9).accessibilityHidden(true)  // the text says it
            VStack(alignment: .leading, spacing: 2) {
                Text(t("phase.\(s.phase)")).font(.headline)
                if s.attached, let pid = s.pid {
                    Text(t("attached.note", pid)).font(.caption).foregroundStyle(.secondary)
                } else if s.phase == .starting || s.phase == .loading, let line = s.logs.lines.last {
                    // What the server is busy with, e.g. its first-start model download.
                    Text(line.text.replacingOccurrences(of: #"^\S+\s+[A-Z]+\s+[\w:]+:\s*"#, with: "", options: .regularExpression))
                        .font(.caption).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
                }
            }
            Spacer()
            Text([s.voices.map { t("voices", $0) }, Updates.current.map { "v\($0)" }].compactMap { $0 }.joined(separator: " · "))
                .font(.caption).foregroundStyle(.secondary)
        }
    }

    private var details: some View {
        let cfg = s.config
        return Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 6) {
            row(t("model")) {
                Text("supertonic-3 · " + t("precision.\(cfg.precision)"))
            }
            row(t("address")) {
                HStack(spacing: 4) {
                    Text(address).lineLimit(1).truncationMode(.middle).textSelection(.enabled)
                    Button { copy(address) } label: { Image(systemName: "doc.on.doc") }
                        .buttonStyle(.borderless).help(t("copy")).accessibilityLabel(t("copy"))
                }
            }
            row(t("folder")) {
                HStack(spacing: 2) {
                    // A plain truncating label: a Menu's label keeps its full width and stretches the popover.
                    Button { reveal(s.workDir) } label: {
                        Text((s.workDir as NSString).abbreviatingWithTildeInPath)
                            .lineLimit(1).truncationMode(.middle)
                    }
                    .buttonStyle(.borderless)
                    .help(s.workDir)
                    Menu {
                        Button(t("open_folder")) { reveal(s.workDir) }
                        Divider()
                        ForEach(["models", "data", "output"], id: \.self) { sub in
                            Button("\(sub)/") {
                                reveal(sub == "models" ? s.modelsDir : (s.workDir as NSString).appendingPathComponent(sub))
                            }
                        }
                        Divider()
                        Button(t("folder.logs")) { reveal(LogStore.fileURL.deletingLastPathComponent().path) }
                    } label: { Image(systemName: "chevron.down") }
                    .accessibilityLabel(t("open_folder"))
                    .menuStyle(.borderlessButton)
                    .menuIndicator(.hidden)
                    .fixedSize()
                }
            }
            if let st = s.stats {
                row(t("load")) {
                    Text("CPU \(st.cpu.map { String(format: "%.0f %%", $0) } ?? "–") · RAM \(ByteCountFormatter.string(fromByteCount: Int64(st.memory), countStyle: .memory))")
                }
                row(t("uptime")) { Text(Self.uptime.string(from: st.uptime) ?? "") }
            }
            if s.phase == .running { EnginesView(port: port) }
        }
        .font(.callout)
    }
    private var downloadCard: some View {
        let cfg = s.config, mb = { (b: Int64) in ByteCountFormatter.string(fromByteCount: b, countStyle: .file) }
        return VStack(alignment: .leading, spacing: 6) {
            Label(t("dl.title", t("precision.\(cfg.precision)")), systemImage: "arrow.down.circle.fill")
                .font(.callout.weight(.semibold))
            if let d = s.download, d.total > 0 {
                ProgressView(value: Double(d.done), total: Double(d.total))
                Text("\(Int(Double(d.done) / Double(d.total) * 100)) % · \(mb(d.done)) / \(mb(d.total))")
                    .font(.caption).foregroundStyle(.secondary).monospacedDigit()
            } else {
                ProgressView().progressViewStyle(.linear)
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.blue.opacity(0.1), in: RoundedRectangle(cornerRadius: 8))
    }

    /// Full-width buttons: one main action, the rest split evenly, so no language truncates them.
    @ViewBuilder private var controls: some View {
        if s.phase == .downloading {
            Button { s.stop() } label: { Label(t("cancel"), systemImage: "xmark").frame(maxWidth: .infinity) }
                .controlSize(.large)
        } else if s.pid == nil {
            Button { s.start() } label: { Label(t("start"), systemImage: "play.fill").frame(maxWidth: .infinity) }
                .buttonStyle(.borderedProminent)
                .controlSize(.large)
                .disabled(s.phase == .starting)
        } else {
            VStack(spacing: 8) {
                Button { NSWorkspace.shared.open(URL(string: "http://127.0.0.1:\(port)")!) } label: {
                    Label(t("open_studio"), systemImage: "safari").frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .disabled(s.phase == .starting || s.phase == .error)  // not listening yet, or no engine
                HStack(spacing: 8) {
                    Button {
                        // Started elsewhere, maybe still in use there: ask, as for any other process.
                        if let pid = s.pid, !s.attached || confirmStop(Holder(pid: pid, name: "tonic-metal")) { s.stop() }
                    } label: { Label(t("stop"), systemImage: "stop.fill").frame(maxWidth: .infinity) }
                    // An attached server was started elsewhere with its own settings: stop only.
                    if !s.attached {
                        Button { s.restart() } label: {
                            Label(t("restart"), systemImage: "arrow.clockwise").frame(maxWidth: .infinity)
                        }
                    }
                }
            }
            .controlSize(.large)
        }
    }

    private var port: Int { s.port ?? Launch.current.port }

    private var address: String {
        let network = s.config.network
        return "http://\(network ? ProcessInfo.processInfo.hostName : "127.0.0.1"):\(port)"
    }

    private func row(_ label: String, @ViewBuilder _ value: () -> some View) -> some View {
        GridRow {
            Text(label).foregroundStyle(.secondary).gridColumnAlignment(.trailing)
            value()
        }
    }

    private func show(_ id: String) {
        openWindow(id: id)
        NSApp.activate(ignoringOtherApps: true)
    }

    private func isBarWindow(_ n: Notification) -> Bool {
        (n.object as? NSWindow).map { String(describing: type(of: $0)).contains("MenuBarExtra") } ?? false
    }

    static let uptime: DateComponentsFormatter = {
        let f = DateComponentsFormatter()
        f.unitsStyle = .abbreviated
        f.maximumUnitCount = 2
        f.allowedUnits = [.day, .hour, .minute, .second]
        return f
    }()
}

/// Settings changed while our server runs: one click applies them (popover and Settings window).
struct RestartToApply: View {
    var body: some View {
        Button { Server.shared.restart() } label: {
            Label(t("restart_to_apply"), systemImage: "arrow.clockwise.circle.fill").frame(maxWidth: .infinity)
        }
        .controlSize(.large)
        .tint(.orange)
        .buttonStyle(.borderedProminent)
    }
}

struct ProblemCard: View {
    @EnvironmentObject var s: Server
    @EnvironmentObject var logs: LogStore
    let problem: Problem
    let show: (String) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Label(title, systemImage: "exclamationmark.triangle.fill")
                .font(.callout.weight(.semibold))
                .foregroundStyle(.red)
            content
        }
        .font(.callout)
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.red.opacity(0.1), in: RoundedRectangle(cornerRadius: 8))
    }

    private var title: String {
        switch problem {
        case let .portBusy(port, _, _): t("busy.title", port)
        case .engine: t("engine.title")
        case let .crashed(reason, _, _): t("crash.title", reason)
        case .noModels: t("nomodels.title")
        case .noBinary: t("nobin.title")
        case .noDir: t("nodir.title")
        }
    }

    @ViewBuilder private var content: some View {
        switch problem {
        case let .portBusy(_, holder, suggested):
            Text(holder.map { t("busy.by", $0.name, $0.pid) } ?? t("busy.unknown")).foregroundStyle(.secondary)
            actions {
                if let suggested { Button(t("busy.use", suggested)) { s.use(port: suggested) } }
                if let holder { Button(t("busy.kill")) { if confirmStop(holder) { s.killHolder(holder) } } }
                Button(t("settings")) { show("settings") }
            }
        case let .engine(error):
            code(error)
            Text(t("engine.hint")).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            actions {
                Button(t("show_logs")) { show("logs") }
                Button(t("settings")) { show("settings") }
                if !s.attached { Button(t("restart")) { s.restart() } }  // started elsewhere: not ours to restart
            }
        case let .crashed(_, retryIn, gaveUp):
            // Read live: the server's last lines can arrive just after its exit.
            if let line = logs.lastProblem { code(line) }
            if let retryIn { Text(t("crash.retry", retryIn)).foregroundStyle(.secondary) }
            if gaveUp { Text(t("crash.gave_up")).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true) }
            actions {
                Button(t("show_logs")) { show("logs") }
                Button(t("start")) { s.start() }
            }
        case let .noModels(path, other, error):
            code((path as NSString).abbreviatingWithTildeInPath)
            if let error { code(error) }
            Text(t("nomodels.hint")).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            actions {
                Button(t("dl.retry")) { s.start() }
                Button(t("nomodels.choose")) {
                    if let dir = chooseFolder(Launch.current.modelsDir) {
                        UserDefaults.standard.set(Launch.modelsFolder(dir), forKey: "modelsDir")
                        s.start()
                    }
                }
                if let other {
                    Button(t("nomodels.use", other)) {
                        UserDefaults.standard.set(other, forKey: "precision")
                        s.start()
                    }
                }
            }
        case .noBinary:
            Text(t("nobin.hint")).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        case let .noDir(path):
            code(path)
            Button(t("settings")) { show("settings") }
        }
    }

    /// Buttons in a row, or stacked when the row does not fit (long Latvian labels).
    private func actions(@ViewBuilder _ buttons: () -> some View) -> some View {
        let b = buttons()
        return ViewThatFits(in: .horizontal) {
            HStack { b }
            VStack(alignment: .leading) { b }
        }
    }

    private func code(_ text: String) -> some View {
        Text(text)
            .font(.system(.caption, design: .monospaced))
            .lineLimit(4)
            .textSelection(.enabled)
            .fixedSize(horizontal: false, vertical: true)
    }

}

extension Phase {
    var color: Color {
        switch self {
        case .running: .green
        case .downloading, .starting, .loading: .orange
        case .stopped: .secondary
        case .error: .red
        }
    }

    var icon: String {
        switch self {
        case .running: "waveform"
        case .downloading: "arrow.down.circle"
        case .starting, .loading: "waveform.circle"
        case .stopped: "waveform.slash"
        case .error: "waveform.badge.exclamationmark"
        }
    }
}

// MARK: - logs window

struct LogsView: View {
    @EnvironmentObject var logs: LogStore
    // AppStorage, not State: the Command Line Tools have no SwiftUI macro plugin for @State.
    @AppStorage("logFilter") private var filter = ""
    @AppStorage("logFollow") private var follow = true

    private var shown: [LogLine] {
        filter.isEmpty ? logs.lines : logs.lines.filter { $0.text.localizedCaseInsensitiveContains(filter) }
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                TextField(t("logs.filter"), text: $filter).textFieldStyle(.roundedBorder).frame(maxWidth: 260)
                Toggle(t("logs.follow"), isOn: $follow).toggleStyle(.checkbox)
                Spacer()
                Button(t("logs.copy")) { copy(shown.map(\.text).joined(separator: "\n")) }
                Button(t("logs.clear")) { logs.clear() }
                Button(t("logs.console")) {
                    NSWorkspace.shared.open(
                        [LogStore.fileURL],
                        withApplicationAt: URL(fileURLWithPath: "/System/Applications/Utilities/Console.app"),
                        configuration: .init())
                }
            }
            .padding(8)
            Divider()
            if shown.isEmpty {
                Text(t(logs.lines.isEmpty ? "logs.empty" : "logs.no_match"))
                    .foregroundStyle(.secondary).frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 1) {
                            ForEach(shown) { line in
                                Text(line.text)
                                    .font(.system(size: 11, design: .monospaced))
                                    .foregroundStyle(line.level == .error ? .red : line.level == .warn ? .orange : .primary)
                                    .textSelection(.enabled)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .id(line.id)
                            }
                        }
                        .padding(8)
                    }
                    .onChange(of: shown.last?.id) { id in
                        if follow, let id { proxy.scrollTo(id, anchor: .bottom) }
                    }
                    .onAppear { if let id = shown.last?.id { proxy.scrollTo(id, anchor: .bottom) } }
                }
            }
        }
        .frame(minWidth: 620, minHeight: 320)
    }
}

// MARK: - settings window

struct SettingsView: View {
    @AppStorage("port") private var port = 7789
    @AppStorage("network") private var network = false
    @AppStorage("precision") private var precision = "fp32"
    @AppStorage("workDir") private var workDir = Launch.defaultWorkDir
    @AppStorage("modelsDir") private var modelsDir = ""
    @AppStorage("lang") private var lang = "system"
    @AppStorage("autoStart") private var autoStart = true
    @AppStorage("autoRestart") private var autoRestart = true
    @StateObject private var login = LoginItem()
    @ObservedObject private var server = Server.shared
    @FocusState private var portFocused: Bool

    var body: some View {
        Form {
            Section {
                // Into range once typed (Return, leaving the field or closing the window), not on every keystroke.
                TextField(t("set.port"), value: $port, format: .number.grouping(.never))
                    .focused($portFocused)
                    .onSubmit { port = Launch.clampPort(port) }
                    .onChange(of: portFocused) { f in if !f { port = Launch.clampPort(port) } }
                    .onDisappear { port = Launch.clampPort(port) }
                help("set.port_help")
                Toggle(t("set.network"), isOn: $network)
                help("set.network_help")
                Picker(t("set.precision"), selection: $precision) {
                    Text(t("precision.fp32")).tag("fp32")
                    Text(t("precision.fp16")).tag("fp16")
                }
                help("set.precision_help")
                LabeledContent(t("set.folder")) {
                    HStack {
                        Text((workDir as NSString).abbreviatingWithTildeInPath).lineLimit(1).truncationMode(.middle)
                        Button(t("set.choose")) { if let d = chooseFolder(workDir) { workDir = d } }
                    }
                }
                help("set.folder_help")
                LabeledContent(t("set.models")) {
                    HStack {
                        Text(modelsDir.isEmpty ? t("set.models_default") : (modelsDir as NSString).abbreviatingWithTildeInPath)
                            .lineLimit(1).truncationMode(.middle)
                        if !modelsDir.isEmpty { Button(t("set.reset")) { modelsDir = "" } }
                        Button(t("set.choose")) {
                            if let d = chooseFolder(Launch.current.modelsDir) { modelsDir = Launch.modelsFolder(d) }
                        }
                    }
                }
                help("set.models_help")
                if server.needsRestart { RestartToApply() }
            } header: { Text(t("set.server")) } footer: { note("set.server_note") }
            Section {
                Picker(t("set.language"), selection: $lang) {
                    Text(t("set.lang.system")).tag("system")
                    Text("English").tag("en")
                    Text("Latviešu").tag("lv")
                }
                Toggle(t("set.login"), isOn: Binding(get: { login.enabled }, set: login.set))
                if let e = login.error { Text(t("set.login_error", e)).font(.caption).foregroundStyle(.red) }
                if login.status == .requiresApproval {
                    Button(t("set.login_approve")) { SMAppService.openSystemSettingsLoginItems() }
                }
                Toggle(t("set.autostart"), isOn: $autoStart)
                Toggle(t("set.autorestart"), isOn: $autoRestart)
            } header: { Text(t("set.general")) } footer: { note("set.general_note") }
        }
        .formStyle(.grouped)
        .frame(width: 480)
        .fixedSize(horizontal: false, vertical: true)
    }

    private func help(_ key: String) -> some View {
        Text(t(key)).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
    }

    /// Under a section, aligned with the help texts (macOS puts footers on the right).
    private func note(_ key: String) -> some View {
        help(key).frame(maxWidth: .infinity, alignment: .leading)
    }

}

/// Open at login (needs the app bundle; `swift run` gets an error, shown under the toggle).
final class LoginItem: ObservableObject {
    /// `.requiresApproval` once the user turned it off in System Settings: only they can turn it back on there.
    @Published var status = SMAppService.mainApp.status
    @Published var error: String?
    var enabled: Bool { status == .enabled }

    func set(_ on: Bool) {
        do {
            try on ? SMAppService.mainApp.register() : SMAppService.mainApp.unregister()
            error = nil
        } catch { self.error = error.localizedDescription }
        status = SMAppService.mainApp.status
    }
}

// MARK: - helpers

func chooseFolder(_ start: String) -> String? {
    let panel = NSOpenPanel()
    panel.canChooseDirectories = true
    panel.canChooseFiles = false
    panel.canCreateDirectories = true
    panel.directoryURL = URL(fileURLWithPath: start)
    NSApp.activate(ignoringOtherApps: true)
    return panel.runModal() == .OK ? panel.url?.path : nil
}

/// Asks before sending SIGTERM to a process the app did not start.
func confirmStop(_ h: Holder) -> Bool {
    let alert = NSAlert()
    alert.messageText = t("busy.kill_confirm", h.name, h.pid)
    alert.informativeText = t("busy.kill_info")
    alert.alertStyle = .warning
    alert.addButton(withTitle: t("busy.kill"))
    alert.addButton(withTitle: t("cancel"))
    NSApp.activate(ignoringOtherApps: true)
    return alert.runModal() == .alertFirstButtonReturn
}

func copy(_ text: String) {
    NSPasteboard.general.clearContents()
    NSPasteboard.general.setString(text, forType: .string)
}

func reveal(_ path: String) {
    try? FileManager.default.createDirectory(atPath: path, withIntermediateDirectories: true)
    NSWorkspace.shared.open(URL(fileURLWithPath: path))
}
