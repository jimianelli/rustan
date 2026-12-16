// The optional comparison reads a locally supplied fisheries kernel.
// The public sampler and the test fixtures have no dependency on it.
fn main() {
    println!("cargo:rerun-if-env-changed=FISHERIES_NUTS");
    if std::env::var_os("CARGO_FEATURE_EXTERNAL_KERNEL").is_some() {
        let path = std::fs::canonicalize(
            std::env::var_os("FISHERIES_NUTS")
                .expect("Set FISHERIES_NUTS to the existing nuts_kernel.rs source"),
        )
        .unwrap();
        println!("cargo:rerun-if-changed={}", path.display());
        let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
        std::fs::write(
            out.join("local.rs"),
            format!("#[path = {path:?}] mod nuts_kernel;"),
        )
        .unwrap();
    }
}
