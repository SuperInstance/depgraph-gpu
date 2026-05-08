// build.rs
use std::path::PathBuf;
use std::process::Command;

fn main() {
    // Only compile CUDA kernels when gpu feature is active
    if std::env::var("CARGO_FEATURE_GPU").is_err() {
        return;
    }

    let kernel_dir = PathBuf::from("kernels");
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());

    for kernel in &["topsort", "bfs", "hash"] {
        let src = kernel_dir.join(format!("{}.cu", kernel));
        let ptx = out_dir.join(format!("{}.ptx", kernel));

        println!("cargo:rerun-if-changed={}", src.display());

        let status = Command::new("nvcc")
            .args([
                "--ptx",
                "-arch=sm_86",          // RTX 4050 Ada Lovelace
                "--std=c++14",
                "-O3",
                "-o", ptx.to_str().unwrap(),
                src.to_str().unwrap(),
            ])
            .status()
            .expect("nvcc not found — install CUDA 11.5 toolkit");

        if !status.success() {
            panic!("Failed to compile kernel: {}", kernel);
        }
    }
}
