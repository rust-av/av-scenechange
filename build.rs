//! Build script for av-scenechange

#![allow(clippy::unwrap_used, reason = "build script")]

use std::env;
#[cfg(feature = "asm")]
use std::path::Path;

#[cfg(feature = "asm")]
fn build_nasm_files() {
    let mut config = "
%pragma preproc sane_empty_expansion true
%define private_prefix avsc
%define ARCH_X86_32 0
%define ARCH_X86_64 1
%define PIC 1
%define STACK_ALIGNMENT 16
%define HAVE_AVX512ICL 1
"
    .to_owned();

    if env::var("CARGO_CFG_TARGET_VENDOR").unwrap() == "apple" {
        config += "%define PREFIX 1\n";
    }

    let out_dir = env::var("OUT_DIR").unwrap();
    let dest_path = Path::new(&out_dir).join("config.asm");
    std::fs::write(&dest_path, config).expect("can write config.asm");

    let asm_files = &[
        // "src/asm/x86/cdef_avx2.asm",
        // "src/asm/x86/cdef_avx512.asm",
        // "src/asm/x86/cdef_dist.asm",
        // "src/asm/x86/cdef_rav1e.asm",
        // "src/asm/x86/cdef_sse.asm",
        // "src/asm/x86/cdef16_avx2.asm",
        // "src/asm/x86/cdef16_avx512.asm",
        // "src/asm/x86/cdef16_sse.asm",
        "src/asm/x86/ipred_avx2.asm",
        "src/asm/x86/ipred_avx512.asm",
        "src/asm/x86/ipred_sse.asm",
        "src/asm/x86/ipred16_avx2.asm",
        "src/asm/x86/ipred16_avx512.asm",
        "src/asm/x86/ipred16_sse.asm",
        // "src/asm/x86/itx_avx2.asm",
        // "src/asm/x86/itx_avx512.asm",
        // "src/asm/x86/itx_sse.asm",
        // "src/asm/x86/itx16_avx2.asm",
        // "src/asm/x86/itx16_avx512.asm",
        // "src/asm/x86/itx16_sse.asm",
        // "src/asm/x86/looprestoration_avx2.asm",
        // "src/asm/x86/looprestoration_avx512.asm",
        // "src/asm/x86/looprestoration_sse.asm",
        // "src/asm/x86/looprestoration16_avx2.asm",
        // "src/asm/x86/looprestoration16_avx512.asm",
        // "src/asm/x86/looprestoration16_sse.asm",
        // "src/asm/x86/me.asm",
        "src/asm/x86/sad_plane.asm",
        "src/asm/x86/satd.asm",
        "src/asm/x86/satd16_avx2.asm",
        // "src/asm/x86/sse.asm",
        "src/asm/x86/tables.asm",
    ];

    println!("cargo:rerun-if-changed=src/asm/x86");

    let obj = nasm_rs::Build::new()
        .min_version(2, 15, 0)
        .include(&out_dir)
        .include("src")
        .files(asm_files)
        .compile_objects()
        .unwrap_or_else(|e| {
            panic!("NASM build failed. Make sure you have nasm installed or disable the \"asm\" feature.\n\
                    You can get NASM from https://nasm.us or your system's package manager.\n\
                    \n\
                    error: {e}");
        });

    let mut cc = cc::Build::new();
    for o in obj {
        cc.object(o);
    }
    cc.compile("avscasm");
}

/// The aarch64 assembly uses GNU syntax, which MSVC's `cl.exe` can't
/// assemble. Honor the `cc` override or its selected Clang driver before
/// falling back to the "C++ Clang tools for Windows" component.
#[cfg(feature = "asm")]
fn msvc_assembler(build: &mut cc::Build) {
    let target = env::var("TARGET").unwrap();
    let cc_kind = if env::var("HOST").unwrap() == target {
        "HOST_CC"
    } else {
        "TARGET_CC"
    };
    let cc_vars = [
        format!("CC_{target}"),
        format!("CC_{}", target.replace(['-', '.'], "_")),
        cc_kind.to_owned(),
        "CC".into(),
    ];
    for var in &cc_vars {
        println!("cargo:rerun-if-env-changed={var}");
    }
    // Match cc's first-present lookup: a blank override masks lower-priority ones.
    if cc_vars
        .iter()
        .find_map(env::var_os)
        .is_some_and(|value| !value.to_string_lossy().trim().is_empty())
    {
        return;
    }

    println!("cargo:rerun-if-env-changed=CC_PREFER_CLANG_CL_OVER_MSVC");
    println!("cargo:rerun-if-env-changed=PATH");

    // cc can infer the family from the executable name even if it is missing.
    if let Ok(tool) = build.try_get_compiler()
        && (tool.is_like_clang() || tool.is_like_clang_cl())
        && std::process::Command::new(tool.path())
            .arg("--version")
            .output()
            .is_ok_and(|output| output.status.success())
    {
        return;
    }

    match cc::windows_registry::find_tool(&target, "clang.exe") {
        Some(clang) => {
            build.compiler(clang.path());
        }
        None => panic!(
            "Building the aarch64 assembly with MSVC needs clang. Install the \
             \"C++ Clang tools for Windows\" component of Visual Studio, set CC \
             to a clang executable, or disable the \"asm\" feature."
        ),
    }
}

#[cfg(feature = "asm")]
fn build_neon_asm_files() {
    let mut config = "
#define PRIVATE_PREFIX avsc_
#define ARCH_AARCH64 1
#define ARCH_ARM 0
#define CONFIG_LOG 1
#define HAVE_ASM 1
"
    .to_owned();

    if env::var("CARGO_CFG_TARGET_VENDOR").unwrap() == "apple" {
        config += "#define PREFIX 1\n";
    }
    let out_dir = env::var("OUT_DIR").unwrap();
    let dest_path = Path::new(&out_dir).join("config.h");
    std::fs::write(&dest_path, config).expect("can write config.h");

    let asm_files = &[
        // "src/asm/arm/64/cdef.S",
        // "src/asm/arm/64/cdef16.S",
        // "src/asm/arm/64/cdef_dist.S",
        // "src/asm/arm/64/itx.S",
        // "src/asm/arm/64/itx16.S",
        "src/asm/arm/64/ipred.S",
        "src/asm/arm/64/ipred16.S",
        // "src/asm/arm/64/sad.S",
        "src/asm/arm/64/satd.S",
        // "src/asm/arm/64/sse.S",
        "src/asm/arm/tables.S",
    ];

    println!("cargo:rerun-if-changed=src/asm/arm");

    let mut build = cc::Build::new();
    if env::var("CARGO_CFG_TARGET_ENV").unwrap() == "msvc" {
        msvc_assembler(&mut build);
    }
    build
        .files(asm_files)
        .include(".")
        .include(&out_dir)
        .compile("avsc-aarch64");
}

#[allow(unused_variables)]
fn main() {
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    // let env = env::var("CARGO_CFG_TARGET_ENV").unwrap();

    #[cfg(feature = "asm")]
    {
        if arch == "x86_64" {
            println!("cargo:rustc-cfg=asm_x86_64");
            build_nasm_files();
        }
        if arch == "aarch64" {
            println!("cargo:rustc-cfg=asm_neon");
            build_neon_asm_files();
        }
    }

    println!("cargo:rustc-env=PROFILE={}", env::var("PROFILE").unwrap());
    if let Ok(value) = env::var("CARGO_CFG_TARGET_FEATURE") {
        println!("cargo:rustc-env=CARGO_CFG_TARGET_FEATURE={value}");
    }
    println!(
        "cargo:rustc-env=CARGO_ENCODED_RUSTFLAGS={}",
        env::var("CARGO_ENCODED_RUSTFLAGS").unwrap()
    );
}
