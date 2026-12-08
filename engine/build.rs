use std::env;
use std::path::PathBuf;
use std::process;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if env::var_os("CARGO_FEATURE_EMBED_NET").is_none() {
        return;
    }
    let manifest_dir =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let net = manifest_dir.join("..").join("nets").join("net-001.bin");
    println!("cargo:rerun-if-changed={}", net.display());
    if !net.is_file() {
        eprintln!(
            "error: feature `embed-net` needs the network file {} (copy net-001.bin into the repository's nets/ folder, or build with --no-default-features)",
            net.display()
        );
        process::exit(1);
    }
}
