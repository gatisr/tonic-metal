import AppKit
import SwiftUI

@main
struct TonicMetalApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @StateObject private var server = Server.shared
    @AppStorage("lang") private var lang = "system"

    var body: some Scene {
        MenuBarExtra {
            PopoverView().environmentObject(server).environmentObject(server.logs).id(lang)
        } label: {
            Image(systemName: server.phase.icon).accessibilityLabel(t("phase.\(server.phase)"))
        }
        .menuBarExtraStyle(.window)

        Window(t("logs.title"), id: "logs") {
            LogsView().environmentObject(server.logs).id(lang)
        }
        Window(t("settings").replacingOccurrences(of: "…", with: ""), id: "settings") {
            SettingsView().id(lang)
        }
        .windowResizability(.contentSize)
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        MainActor.assumeIsolated { _ = Updates.shared }  // first update check now, not at the first popover open
        let args = CommandLine.arguments
        if let i = args.firstIndex(of: "--snapshot"), i + 2 < args.count {
            MainActor.assumeIsolated { Snapshot.run(dir: args[i + 1], name: args[i + 2]) }
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        MainActor.assumeIsolated { Server.shared.shutdownBlocking() }
    }
}

/// `--snapshot DIR NAME`: once the server has settled, draws the popover, logs and settings into
/// DIR/NAME-*.png and quits. Makes the README screenshots without screen-recording permission;
/// settings come from the command line (`-port 7790 -lang lv`), which is not saved.
@MainActor enum Snapshot {
    static func run(dir: String, name: String) {
        let s = Server.shared
        s.popoverOpen = true
        Task {
            for _ in 0..<600 where s.phase == .starting || s.phase == .loading || s.phase == .downloading || (s.pid != nil && s.stats?.cpu == nil) {
                try? await Task.sleep(nanoseconds: 500_000_000)
            }
            try? await Task.sleep(nanoseconds: 2_500_000_000)
            save(PopoverView().environmentObject(s).environmentObject(s.logs), nil, "\(dir)/\(name)-popover.png")
            save(LogsView().environmentObject(s.logs), NSSize(width: 820, height: 320), "\(dir)/\(name)-logs.png")
            save(SettingsView(), nil, "\(dir)/\(name)-settings.png")
            NSApp.terminate(nil)
        }
    }

    private static func save(_ view: some View, _ size: NSSize?, _ path: String) {
        let host = NSHostingView(rootView: view.background(Color(nsColor: .windowBackgroundColor)))
        host.frame.size = size ?? host.fittingSize
        let window = NSWindow(contentRect: host.frame, styleMask: .borderless, backing: .buffered, defer: false)
        window.contentView = host
        host.layoutSubtreeIfNeeded()
        // 2x pixels whatever screen (if any) the hidden window is on.
        guard let rep = NSBitmapImageRep(
            bitmapDataPlanes: nil, pixelsWide: Int(host.bounds.width * 2), pixelsHigh: Int(host.bounds.height * 2),
            bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
            colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)
        else { return }
        rep.size = host.bounds.size
        host.cacheDisplay(in: host.bounds, to: rep)
        try? rep.representation(using: .png, properties: [:])?.write(to: URL(fileURLWithPath: path))
    }
}

