//! Builds the vendored omnivoice.cpp (static, Metal) and links it.
use std::path::{Path, PathBuf};

const LIBS: [&str; 5] = [
    "omnivoice-core",
    "ggml",
    "ggml-base",
    "ggml-cpu",
    "ggml-metal",
];
const FRAMEWORKS: [&str; 5] = [
    "Metal",
    "MetalKit",
    "Foundation",
    "Accelerate",
    "CoreFoundation",
];
const SRC: &str = "vendor/omnivoice.cpp";

/// Directory under `dir` that holds `file`.
fn find(dir: &Path, file: &str) -> Option<PathBuf> {
    for e in std::fs::read_dir(dir).ok()?.flatten() {
        let p = e.path();
        if p.is_dir() {
            if let Some(d) = find(&p, file) {
                return Some(d);
            }
        } else if p.file_name().is_some_and(|n| n == file) {
            return p.parent().map(Path::to_path_buf);
        }
    }
    None
}

fn main() {
    let dst = cmake::Config::new(SRC)
        .generator("Ninja")
        .profile("Release")
        .define("BUILD_SHARED_LIBS", "OFF")
        .define("GGML_METAL", "ON")
        .define("GGML_METAL_EMBED_LIBRARY", "ON")
        .define("GGML_BLAS", "OFF")
        .define("GGML_NATIVE", "OFF") // portable across Apple Silicon generations
        .build_target("omnivoice-core")
        .build();
    for lib in LIBS {
        let dir = find(&dst.join("build"), &format!("lib{lib}.a"))
            .unwrap_or_else(|| panic!("lib{lib}.a not found in the cmake build"));
        println!("cargo:rustc-link-search=native={}", dir.display());
        println!("cargo:rustc-link-lib=static={lib}");
    }
    for f in FRAMEWORKS {
        println!("cargo:rustc-link-lib=framework={f}");
    }
    println!("cargo:rustc-link-lib=c++");
    // `.cargo/config.toml` sets the macOS deployment target the C/C++ build must follow.
    println!("cargo:rerun-if-env-changed=MACOSX_DEPLOYMENT_TARGET");
    println!("cargo:rerun-if-changed={SRC}/src");
    println!("cargo:rerun-if-changed={SRC}/CMakeLists.txt");
    println!("cargo:rerun-if-changed={SRC}/ggml");
}
