mod ffi;
mod gguf;


fn main() {
    unsafe { run() }
}

unsafe fn run() {

    let path = std::env::args_os().nth(1).expect("missing GGUF file path");

    let ctx = gguf::GgufContext::open(
        std::path::Path::new(&path)
    ).unwrap();

    gguf::dump(&ctx).unwrap();

}
