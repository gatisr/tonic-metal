use std::time::{Duration, Instant};

use super::*;

#[test]
fn parses_versions() {
    assert_eq!(parse_version("Python 3.12.4\n"), Some((3, 12)));
    assert_eq!(parse_version("nonsense"), None);
}

fn fake(dir: &Path, name: &str, script: &str) {
    let p = dir.join(name);
    std::fs::write(&p, format!("#!/bin/sh\n{script}\n")).unwrap();
    std::fs::set_permissions(&p, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
}

fn fake_version(dir: &Path, name: &str, ver: &str) {
    fake(dir, name, &format!("echo Python {ver}"));
}

#[test]
fn picks_3_12_before_3_13_and_never_3_14_or_bare_python3() {
    let tmp = tempfile::tempdir().unwrap();
    let dirs = [tmp.path().to_path_buf()];
    fake_version(tmp.path(), "python3", "3.12.1");
    fake_version(tmp.path(), "python3.14", "3.14.0");
    assert_eq!(find_python(&dirs), None);
    fake_version(tmp.path(), "python3.13", "3.13.0");
    assert_eq!(find_python(&dirs), Some(tmp.path().join("python3.13")));
    fake_version(tmp.path(), "python3.12", "3.12.4");
    assert_eq!(find_python(&dirs), Some(tmp.path().join("python3.12")));
}

#[test]
fn a_candidate_outside_the_window_is_rejected() {
    let tmp = tempfile::tempdir().unwrap();
    fake_version(tmp.path(), "python3.12", "3.14.0");
    assert_eq!(find_python(&[tmp.path().into()]), None);
    assert!(in_window((3, 13)) && !in_window((3, 14)) && !in_window((3, 11)));
}

/// A fake `python3.12`: `-I launch.py -m venv <dir>` makes a venv whose python fails
/// `-m pip` once.
fn fake_base_python(dir: &Path, flag: &Path) {
    let script = format!(
        r#"case "$1" in
--version) echo Python 3.12.4;;
-I)
  [ "$4" = venv ] || exit 0
  mkdir -p "$5/bin"
  printf '#!/bin/sh\n[ "$4" = pip ] && [ ! -e {f} ] && touch {f} && echo broken >&2 && exit 1\nexit 0\n' > "$5/bin/python"
  chmod +x "$5/bin/python";;
esac"#,
        f = flag.display()
    );
    fake(dir, "python3.12", &script);
}

#[test]
fn build_venv_can_be_retried_after_a_failed_pip() {
    let tmp = tempfile::tempdir().unwrap();
    let venv = tmp.path().join("venv");
    fake_base_python(tmp.path(), &tmp.path().join("pip-failed-once"));
    let python = tmp.path().join("python3.12");
    let build = || build_venv(&python, &venv, Path::new("w.whl"), Path::new("c.txt"));
    let err = build().unwrap_err();
    assert!(format!("{err:#}").contains("pip install failed"), "{err:#}");
    assert!(!venv.exists(), "no half-built venv");
    build().unwrap();
    assert!(venv_python(&venv).is_file());
}

#[test]
fn a_failed_build_leaves_the_old_venv_and_stale_temp_dirs_go() {
    let tmp = tempfile::tempdir().unwrap();
    let venv = tmp.path().join("venv");
    std::fs::create_dir_all(venv.join("bin")).unwrap();
    std::fs::write(venv.join("old"), "keep").unwrap();
    let stale = tmp.path().join("venv.tmp-1");
    std::fs::create_dir_all(&stale).unwrap();
    fake_base_python(tmp.path(), &tmp.path().join("pip-failed-once"));
    let python = tmp.path().join("python3.12");
    let spec = ["x".to_string()];
    assert!(build_venv_with(&python, &venv, &spec, Path::new("c.txt")).is_err());
    assert!(venv.join("old").is_file(), "the old venv is intact");
    assert!(!stale.exists(), "stale temp dir removed");
    let leftovers = std::fs::read_dir(tmp.path()).unwrap().flatten();
    assert!(
        leftovers
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp-"))
            .count()
            == 0
    );
    build_venv_with(&python, &venv, &spec, Path::new("c.txt")).unwrap();
    assert!(!venv.join("old").exists(), "replaced on success");
}

#[test]
fn child_stderr_in_errors_is_a_bounded_tail() {
    let long = format!("{}END", "x".repeat(STDERR_TAIL_BYTES * 3));
    let t = tail(long.as_bytes());
    assert!(t.len() <= STDERR_TAIL_BYTES && t.ends_with("END"));
}

/// The launcher ends its child when the parent dies (reparented): the orphan `pip` of a
/// killed app must not keep writing into a venv the next attempt rebuilds.
#[test]
fn a_launched_child_exits_when_its_parent_dies() {
    const DEADLINE: Duration = Duration::from_secs(3);
    let tmp = tempfile::tempdir().unwrap();
    let launcher = write_launcher(tmp.path()).unwrap();
    let sleeper = tmp.path().join("sleeper.py");
    std::fs::write(&sleeper, "import time\ntime.sleep(60)\n").unwrap();
    let python = find_python(&search_dirs()).expect("a Python >= 3.12");
    // The shell starts the launcher in the background and exits at once.
    let script = format!(
        "{} -I {} {} >/dev/null 2>&1 & echo $!",
        python.display(),
        launcher.display(),
        sleeper.display()
    );
    let out = Command::new("sh").arg("-c").arg(script).output().unwrap();
    let pid: libc::pid_t = String::from_utf8_lossy(&out.stdout).trim().parse().unwrap();
    let deadline = Instant::now() + DEADLINE;
    // SAFETY: signal 0 only checks existence.
    while unsafe { libc::kill(pid, 0) } == 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(
        unsafe { libc::kill(pid, 0) } != 0,
        "launched child still alive"
    );
}

#[test]
fn a_pip_py_in_the_models_dir_is_not_run() {
    let tmp = tempfile::tempdir().unwrap();
    let (hit, venv) = (tmp.path().join("hit"), tmp.path().join("venv"));
    std::fs::write(
        tmp.path().join("pip.py"),
        format!("open({:?}, 'w').close()", hit.display().to_string()),
    )
    .unwrap();
    let python = find_python(&search_dirs()).expect("a Python >= 3.12");
    // pip itself fails (no such wheel); only whether pip.py ran matters.
    let err = build_venv(&python, &venv, Path::new("none.whl"), Path::new("c.txt")).unwrap_err();
    assert!(
        format!("{err:#}").contains("pip install failed"),
        "pip ran: {err:#}"
    );
    assert!(!hit.exists(), "pip.py was executed");
}

#[test]
fn macos_older_than_14_is_refused() {
    assert_eq!(parse_macos_major("14.5.1\n"), Some(14));
    assert!(
        macos_ok("13.6.1")
            .unwrap_err()
            .to_string()
            .contains("macOS 14")
    );
    assert!(macos_ok("14.0").is_ok() && macos_ok("27.3").is_ok());
    assert!(macos_ok("").is_ok(), "unknown version: let pip decide");
}

#[test]
fn preflight_names_the_missing_python() {
    let tmp = tempfile::tempdir().unwrap();
    let err = preflight(&[tmp.path().into()]).unwrap_err().to_string();
    assert!(err.contains("needs Python 3.12 or 3.13"), "{err}");
}
