use super::*;

#[test]
fn setuptools_is_pinned_torch_needs_it_on_3_12_and_later() {
    assert!(CONSTRAINTS.lines().any(|l| l.starts_with("setuptools==")));
}

#[test]
fn constraints_pin_every_spec() {
    for s in SPECS {
        assert!(CONSTRAINTS.lines().any(|l| l == s), "{s} not pinned");
    }
}

/// A clone env whose python is a script answering `--version` and, otherwise, `run`.
fn fake_env(dir: &Path, marker: &str, run: &str) {
    let bin = dir.join(VENV).join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    let py = bin.join("python");
    let script =
        format!("#!/bin/sh\n[ \"$1\" = --version ] && echo Python 3.12.4 && exit 0\n{run}\n");
    std::fs::write(&py, script).unwrap();
    std::fs::set_permissions(&py, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
    std::fs::write(dir.join(MARKER), marker).unwrap();
}

#[test]
fn a_stale_clone_env_is_not_current() {
    let tmp = tempfile::tempdir().unwrap();
    assert!(!env_is_current(tmp.path()));
    fake_env(tmp.path(), "old pins", "exit 0");
    assert!(!env_is_current(tmp.path()), "another set of pins");
}

#[test]
fn a_clone_env_built_from_these_pins_is_current() {
    let tmp = tempfile::tempdir().unwrap();
    fake_env(tmp.path(), CONSTRAINTS, "exit 0");
    assert!(env_is_current(tmp.path()));
}

#[test]
fn an_import_error_in_the_exporter_drops_the_marker_so_the_next_clone_rebuilds() {
    let tmp = tempfile::tempdir().unwrap();
    let run = r#"echo '{"ok": false, "error": "ImportError: torch", "damaged": true}'"#;
    fake_env(tmp.path(), CONSTRAINTS, run);
    let err = Cloner::Real(tmp.path().into())
        .export(
            &tmp.path().join("in.wav"),
            &tmp.path().join("out"),
            &CancellationToken::new(),
        )
        .unwrap_err();
    assert!(err.to_string().contains("ImportError"), "{err:#}");
    assert!(!tmp.path().join(MARKER).exists());
    assert!(!env_is_current(tmp.path()));
}

#[test]
fn an_exporter_error_that_is_not_a_damaged_env_keeps_the_marker() {
    let tmp = tempfile::tempdir().unwrap();
    fake_env(
        tmp.path(),
        CONSTRAINTS,
        r#"echo '{"ok": false, "error": "too quiet"}'"#,
    );
    let r = Cloner::Real(tmp.path().into()).export(
        &tmp.path().join("in.wav"),
        &tmp.path().join("out"),
        &CancellationToken::new(),
    );
    assert!(r.is_err() && tmp.path().join(MARKER).exists());
}

#[test]
fn the_exporter_gets_the_clip_limit_from_the_one_constant() {
    let tmp = tempfile::tempdir().unwrap();
    let seen = tmp.path().join("args");
    let run = format!("echo \"$@\" > {}\necho '{{\"ok\": true}}'", seen.display());
    fake_env(tmp.path(), CONSTRAINTS, &run);
    Cloner::Real(tmp.path().into())
        .export(
            &tmp.path().join("in.wav"),
            &tmp.path().join("out"),
            &CancellationToken::new(),
        )
        .unwrap();
    let args = std::fs::read_to_string(seen).unwrap();
    assert!(
        args.split(' ').any(|a| a == MAX_REF_SECONDS.to_string()),
        "{args}"
    );
}
