use std::{env, path::PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=wrapper.h");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");

    let cuda_home =
        PathBuf::from(env::var_os("CUDA_HOME").expect("CUDA_HOME must point to the CUDA toolkit"));
    let out = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR is set by Cargo"));
    let wrappers = out.join("nvtx_wrappers.c");
    let include = cuda_home.join("include");

    bindgen::Builder::default()
        .header("wrapper.h")
        .clang_arg(format!("-I{}", include.display()))
        .allowlist_function("nvtx.*")
        .allowlist_type("nvtx.*")
        .layout_tests(false)
        .wrap_static_fns(true)
        .wrap_static_fns_path(&wrappers)
        .generate()
        .expect("failed to generate NVTX bindings")
        .write_to_file(out.join("nvtx_bindings.rs"))
        .expect("failed to write NVTX bindings");

    cc::Build::new()
        .file(wrappers)
        .include(".")
        .include(include)
        .compile("__nvtx");
}
