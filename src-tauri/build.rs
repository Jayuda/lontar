fn main() {
    tauri_build::build();

    // On macOS, embed Info.plist directly into the binary via the __TEXT,__info_plist
    // linker section. This is required so that even when running as a raw binary (tauri dev,
    // no .app bundle), macOS can read NSMicrophoneUsageDescription and show the permission
    // dialog instead of silently denying mediaDevices access.
    #[cfg(target_os = "macos")]
    {
        let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
        let plist_path = format!("{manifest_dir}/Info.plist");
        if std::path::Path::new(&plist_path).exists() {
            println!("cargo:rerun-if-changed={plist_path}");
            println!("cargo:rustc-link-arg=-sectcreate");
            println!("cargo:rustc-link-arg=__TEXT");
            println!("cargo:rustc-link-arg=__info_plist");
            println!("cargo:rustc-link-arg={plist_path}");
        }
    }
}
