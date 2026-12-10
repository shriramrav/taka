use std::{
    env,
    path::{Path, PathBuf},
};

fn main() {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
        panic!("Taka only supports Linux targets");
    }

    let ggml = PathBuf::from("vendor/ggml");
    if !ggml.join("CMakeLists.txt").exists() {
        panic!("ggml submodule is missing");
    }

    println!("cargo:rerun-if-changed=wrappers/ggml.h");
    println!("cargo:rerun-if-changed=vendor/ggml/CMakeLists.txt");
    println!("cargo:rerun-if-changed=vendor/ggml/include");
    println!("cargo:rerun-if-changed=vendor/ggml/src");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=TAKA_CUDA_ARCH");

    let dst = build_ggml(&ggml);
    let cuda_home =
        PathBuf::from(env::var_os("CUDA_HOME").expect("CUDA_HOME must point to the CUDA toolkit"));
    let out = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR is set by Cargo"));

    generate_ggml_bindings(&ggml, &out);

    #[cfg(feature = "profiling")]
    generate_nvtx_bindings(&cuda_home, &out);

    link_ggml(&dst, &cuda_home);
}

fn build_ggml(ggml: &Path) -> PathBuf {
    let arch = env::var("TAKA_CUDA_ARCH").unwrap_or_else(|_| "native".to_owned());

    cmake::Config::new(ggml)
        .generator("Ninja")
        .define("BUILD_SHARED_LIBS", "OFF")
        .define("GGML_STATIC", "OFF")
        .define("GGML_BUILD_TESTS", "OFF")
        .define("GGML_BUILD_EXAMPLES", "OFF")
        .define("GGML_OPENMP", "OFF")
        .define("GGML_NATIVE", "OFF")
        .define("GGML_CUDA_NCCL", "OFF")
        .define("GGML_CUDA", "ON")
        .define("CMAKE_CUDA_ARCHITECTURES", arch)
        .build()
}

fn generate_ggml_bindings(ggml: &Path, out: &Path) {
    bindgen::Builder::default()
        .header("wrappers/ggml.h")
        .clang_arg(format!("-I{}", ggml.join("include").display()))
        .allowlist_function("ggml_.*")
        .allowlist_function("gguf_.*")
        .allowlist_type("ggml_.*")
        .allowlist_type("gguf_.*")
        .allowlist_var("GGML_.*")
        .allowlist_var("GGUF_.*")
        .layout_tests(false)
        .generate()
        .expect("failed to generate ggml bindings")
        .write_to_file(out.join("ggml_bindings.rs"))
        .expect("failed to write ggml bindings");
}

#[cfg(feature = "profiling")]
fn generate_nvtx_bindings(cuda_home: &Path, out: &Path) {
    println!("cargo:rerun-if-changed=wrappers/nvtx.h");
    let wrappers = out.join("nvtx_wrappers.c");
    let include = cuda_home.join("include");

    bindgen::Builder::default()
        .header("wrappers/nvtx.h")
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

fn link_ggml(dst: &Path, cuda_home: &Path) {
    println!(
        "cargo:rustc-link-search=native={}",
        dst.join("lib").display()
    );

    println!(
        "cargo:rustc-link-search=native={}",
        cuda_home.join("lib64").display()
    );

    for lib in ["ggml", "ggml-cpu", "ggml-cuda", "ggml-base"] {
        println!("cargo:rustc-link-lib=static={lib}");
    }

    for lib in ["cudart", "cublas", "cublasLt", "cuda", "m", "stdc++", "dl"] {
        println!("cargo:rustc-link-lib=dylib={lib}");
    }
}
