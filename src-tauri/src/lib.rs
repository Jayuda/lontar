use std::io::Read;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::collections::HashSet;

use base64::{engine::general_purpose, Engine};
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, State};

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Config {
    pub whisper_path: String,
    pub whisper_model: String,
    pub llama_path: String,
    pub llama_model: String,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            whisper_path: "whisper-cli".to_string(),
            whisper_model: String::new(),
            llama_path: "llama-cli".to_string(),
            llama_model: String::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// App state  (inner Arcs so we can move clones into threads)
// ---------------------------------------------------------------------------

pub struct AppState {
    pub config: Arc<Mutex<Config>>,
    pub transcript: Arc<Mutex<String>>,
    /// Prevents concurrent whisper-cli invocations (Metal residency-set conflict on macOS).
    /// Chunks received while busy are queued rather than dropped.
    pub whisper_busy: Arc<Mutex<bool>>,
    /// Pending audio chunks (base64 WAV) waiting to be processed.
    pub chunk_queue: Arc<Mutex<std::collections::VecDeque<(String, bool)>>>,
}

impl Default for AppState {
    fn default() -> Self {
        AppState {
            config: Arc::new(Mutex::new(load_config_from_disk())),
            transcript: Arc::new(Mutex::new(String::new())),
            whisper_busy: Arc::new(Mutex::new(false)),
            chunk_queue: Arc::new(Mutex::new(std::collections::VecDeque::new())),
        }
    }
}

// ---------------------------------------------------------------------------
// Event payloads
// ---------------------------------------------------------------------------

#[derive(Serialize, Clone)]
struct TranscriptEvent {
    chunk: String,
    full: String,
}

#[derive(Serialize, Clone)]
struct LlmEvent {
    text: String,
    done: bool,
    #[serde(rename = "promptType")]
    prompt_type: String,
}

#[derive(Serialize, Clone)]
struct StatusEvent {
    message: String,
    #[serde(rename = "type")]
    status_type: String,
}

#[derive(Serialize, Clone)]
struct DownloadProgress {
    id: String,
    downloaded: u64,
    total: u64,
    percent: f32,
    done: bool,
    error: Option<String>,
    /// Final installed path (binary or model), filled when done = true
    path: Option<String>,
}

// ---------------------------------------------------------------------------
// Config persistence helpers
// ---------------------------------------------------------------------------

fn config_file_path() -> Option<std::path::PathBuf> {
    lontar_data_dir().ok().map(|d| d.join("config.json"))
}

fn load_config_from_disk() -> Config {
    if let Some(path) = config_file_path() {
        if let Ok(data) = std::fs::read_to_string(&path) {
            if let Ok(c) = serde_json::from_str::<Config>(&data) {
                return c;
            }
        }
    }
    Config::default()
}

fn persist_config(cfg: &Config) {
    if let Some(path) = config_file_path() {
        if let Ok(json) = serde_json::to_string_pretty(cfg) {
            let _ = std::fs::write(&path, json);
        }
    }
}

// Config commands
// ---------------------------------------------------------------------------

#[tauri::command]
fn get_config(state: State<'_, AppState>) -> Config {
    state.config.lock().unwrap().clone()
}

#[tauri::command]
fn set_config(config: Config, state: State<'_, AppState>) {
    persist_config(&config);
    *state.config.lock().unwrap() = config;
}

// ---------------------------------------------------------------------------
// Transcript commands
// ---------------------------------------------------------------------------

#[tauri::command]
fn get_transcript(state: State<'_, AppState>) -> String {
    state.transcript.lock().unwrap().clone()
}

#[tauri::command]
fn clear_transcript(state: State<'_, AppState>) {
    state.transcript.lock().unwrap().clear();
}

// ---------------------------------------------------------------------------
// Installer helpers
// ---------------------------------------------------------------------------

/// Returns the standard Lontar data directory, creating it if necessary.
/// - macOS / iOS : ~/Library/Application Support/Lontar
/// - Linux / Android: ~/.local/share/Lontar
/// - Windows : %APPDATA%\Lontar
fn lontar_data_dir() -> Result<std::path::PathBuf, String> {
    let base = dirs_path();
    std::fs::create_dir_all(&base).map_err(|e| format!("Cannot create data dir: {e}"))?;
    Ok(base)
}

fn dirs_path() -> std::path::PathBuf {
    #[cfg(target_os = "macos")]
    {
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
        std::path::PathBuf::from(home)
            .join("Library")
            .join("Application Support")
            .join("Lontar")
    }
    #[cfg(target_os = "ios")]
    {
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
        std::path::PathBuf::from(home).join("Documents").join("Lontar")
    }
    #[cfg(target_os = "android")]
    {
        // on Android the HOME env points to the app's data directory
        let home = std::env::var("HOME").unwrap_or_else(|_| "/data/user/0/app.lontar".to_string());
        std::path::PathBuf::from(home).join("Lontar")
    }
    #[cfg(target_os = "windows")]
    {
        let appdata =
            std::env::var("APPDATA").unwrap_or_else(|_| ".".to_string());
        std::path::PathBuf::from(appdata).join("Lontar")
    }
    #[cfg(target_os = "linux")]
    {
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
        std::path::PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("Lontar")
    }
    // Fallback for any unexpected target
    #[cfg(not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "android",
        target_os = "windows",
        target_os = "linux"
    )))]
    {
        std::path::PathBuf::from(".").join("Lontar")
    }
}

/// Detect the current platform tag used in GitHub release asset names.
fn release_platform() -> &'static str {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    return "macos-arm64";
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    return "macos-x86_64";
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    return "ubuntu-x86_64";
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    return "ubuntu-aarch64";
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    return "win-x64";
    #[cfg(all(target_os = "windows", target_arch = "aarch64"))]
    return "win-arm64";
    #[cfg(target_os = "ios")]
    return "ios-arm64";
    #[cfg(target_os = "android")]
    return "android-arm64-v8a";
    #[allow(unreachable_patterns)]
    "unknown"
}

/// Stream-download `url` into `dest_path`, emitting progress events.
fn stream_download(
    url: &str,
    dest_path: &std::path::Path,
    id: &str,
    app: &AppHandle,
) -> Result<(), String> {
    use std::io::Write;

    let client = reqwest::blocking::Client::builder()
        .user_agent("Lontar/0.1")
        .redirect(reqwest::redirect::Policy::limited(10))
        .timeout(std::time::Duration::from_secs(3600))
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;

    let mut resp = client
        .get(url)
        .send()
        .map_err(|e| format!("Download failed: {e}"))?;

    if !resp.status().is_success() {
        return Err(format!("HTTP {}: {}", resp.status(), url));
    }

    let total = resp.content_length().unwrap_or(0);

    // Write to a temp file so partial downloads never masquerade as complete files.
    let tmp_path = dest_path.with_extension("tmp");
    let mut file =
        std::fs::File::create(&tmp_path).map_err(|e| format!("Cannot create temp file: {e}"))?;

    let mut downloaded: u64 = 0;
    let mut buf = vec![0u8; 65536];

    loop {
        let n = resp.read(&mut buf).map_err(|e| {
            let _ = std::fs::remove_file(&tmp_path);
            format!("Read error: {e}")
        })?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n]).map_err(|e| {
            let _ = std::fs::remove_file(&tmp_path);
            format!("Write error: {e}")
        })?;
        downloaded += n as u64;
        let percent = if total > 0 {
            downloaded as f32 / total as f32 * 100.0
        } else {
            0.0
        };
        let _ = app.emit(
            "download-progress",
            DownloadProgress {
                id: id.to_string(),
                downloaded,
                total,
                percent,
                done: false,
                error: None,
                path: None,
            },
        );
    }

    // Verify we got all expected bytes if Content-Length was provided.
    if total > 0 && downloaded < total {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!(
            "Download incomplete: got {downloaded} of {total} bytes"
        ));
    }

    // Atomically rename temp → final destination.
    std::fs::rename(&tmp_path, dest_path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_path);
        format!("Rename error: {e}")
    })?;

    Ok(())
}

/// Extract a zip archive. Returns the list of extracted file paths.
fn extract_zip(archive: &std::path::Path, dest: &std::path::Path) -> Result<Vec<std::path::PathBuf>, String> {
    use zip::ZipArchive;
    let file = std::fs::File::open(archive).map_err(|e| e.to_string())?;
    let mut za = ZipArchive::new(file).map_err(|e| e.to_string())?;
    let mut paths = Vec::new();
    for i in 0..za.len() {
        let mut entry = za.by_index(i).map_err(|e| e.to_string())?;
        let out = dest.join(entry.mangled_name());
        if entry.is_dir() {
            std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
        } else {
            if let Some(parent) = out.parent() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            let mut f = std::fs::File::create(&out).map_err(|e| e.to_string())?;
            std::io::copy(&mut entry, &mut f).map_err(|e| e.to_string())?;
            paths.push(out);
        }
    }
    Ok(paths)
}

/// Extract a .tar.gz archive. Returns the list of extracted file paths.
fn extract_tar_gz(archive: &std::path::Path, dest: &std::path::Path) -> Result<Vec<std::path::PathBuf>, String> {
    use flate2::read::GzDecoder;
    use tar::Archive;
    let file = std::fs::File::open(archive).map_err(|e| e.to_string())?;
    let gz = GzDecoder::new(file);
    let mut ar = Archive::new(gz);
    ar.unpack(dest).map_err(|e| e.to_string())?;
    // Collect paths of regular files
    let mut paths = Vec::new();
    let file2 = std::fs::File::open(archive).map_err(|e| e.to_string())?;
    let gz2 = GzDecoder::new(file2);
    let mut ar2 = Archive::new(gz2);
    for entry in ar2.entries().map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let p = dest.join(entry.path().map_err(|e| e.to_string())?);
        if p.is_file() {
            paths.push(p);
        }
    }
    Ok(paths)
}

/// Extract a .tar.xz archive. Returns the list of extracted file paths.
fn extract_tar_xz(archive: &std::path::Path, dest: &std::path::Path) -> Result<Vec<std::path::PathBuf>, String> {
    use xz2::read::XzDecoder;
    use tar::Archive;
    let file = std::fs::File::open(archive).map_err(|e| e.to_string())?;
    let xz = XzDecoder::new(file);
    let mut ar = Archive::new(xz);
    ar.unpack(dest).map_err(|e| e.to_string())?;
    let mut paths = Vec::new();
    let file2 = std::fs::File::open(archive).map_err(|e| e.to_string())?;
    let xz2 = XzDecoder::new(file2);
    let mut ar2 = Archive::new(xz2);
    for entry in ar2.entries().map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let p = dest.join(entry.path().map_err(|e| e.to_string())?);
        if p.is_file() {
            paths.push(p);
        }
    }
    Ok(paths)
}

/// Set file executable bit on non-Windows platforms.
#[cfg(not(target_os = "windows"))]
fn set_executable(path: &std::path::Path) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    let meta = std::fs::metadata(path).map_err(|e| e.to_string())?;
    let mut perms = meta.permissions();
    perms.set_mode(perms.mode() | 0o111);
    std::fs::set_permissions(path, perms).map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(target_os = "windows")]
fn set_executable(_path: &std::path::Path) -> Result<(), String> {
    Ok(())
}

fn is_runtime_library(path: &std::path::Path) -> bool {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default();
    if cfg!(target_os = "windows") {
        name.to_ascii_lowercase().ends_with(".dll")
    } else if cfg!(target_os = "macos") {
        name.to_ascii_lowercase().ends_with(".dylib")
    } else {
        // Linux libraries are often named like libfoo.so.1.2
        name.contains(".so")
    }
}

fn probe_llama_binary(path: &str) -> Result<(), String> {
    let out = Command::new(path)
        .arg("--help")
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("spawn failed: {e}"))?;

    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    if stderr.contains("Library not loaded")
        || stderr.contains("image not found")
        || stderr.contains("dyld[")
    {
        let short = stderr.lines().take(3).collect::<Vec<_>>().join(" | ");
        return Err(format!("runtime dependency missing: {short}"));
    }

    if out.status.code().is_none() {
        return Err("terminated by signal".to_string());
    }

    Ok(())
}

fn resolve_llama_cli_path(configured_path: &str) -> (String, Vec<String>) {
    let mut candidates: Vec<String> = Vec::new();
    let mut seen = HashSet::new();

    let mut push_unique = |p: String| {
        if p.trim().is_empty() {
            return;
        }
        if seen.insert(p.clone()) {
            candidates.push(p);
        }
    };

    push_unique(configured_path.to_string());

    let llama_name = if cfg!(target_os = "windows") {
        "llama-cli.exe"
    } else {
        "llama-cli"
    };

    if let Some(found) = find_binary(llama_name) {
        push_unique(found);
    }

    #[cfg(not(target_os = "windows"))]
    {
        push_unique("/opt/homebrew/bin/llama-cli".to_string());
        push_unique("/usr/local/bin/llama-cli".to_string());
        push_unique("/usr/bin/llama-cli".to_string());
        push_unique("llama-cli".to_string());
    }

    #[cfg(target_os = "windows")]
    {
        push_unique("llama-cli.exe".to_string());
    }

    let mut logs: Vec<String> = Vec::new();
    for c in &candidates {
        match probe_llama_binary(c) {
            Ok(_) => {
                logs.push(format!("llama candidate OK: {c}"));
                return (c.clone(), logs);
            }
            Err(e) => {
                logs.push(format!("llama candidate FAIL: {c} => {e}"));
            }
        }
    }

    // Return configured path as last resort so the caller gets a concrete spawn error.
    let fallback = if configured_path.trim().is_empty() {
        llama_name.to_string()
    } else {
        configured_path.to_string()
    };
    logs.push(format!("llama fallback path: {fallback}"));
    (fallback, logs)
}

// ---------------------------------------------------------------------------
// Check whether engines are already installed
// ---------------------------------------------------------------------------

#[derive(Serialize, Clone, Debug)]
pub struct ModelFileInfo {
    pub path: String,
    pub size_bytes: u64,
}

#[derive(Serialize, Clone, Debug)]
pub struct InstallStatus {
    pub whisper_path: Option<String>,
    pub llama_path: Option<String>,
    /// Map of model filename → { path, size_bytes } for every file in Lontar/models/
    pub model_paths: std::collections::HashMap<String, ModelFileInfo>,
}

/// Search for an executable in the order:
///   1. Lontar data dir/bin/{name}
///   2. Well-known absolute paths (e.g. Homebrew)
///   3. `which`/`where` (system PATH)
fn find_binary(name: &str) -> Option<String> {
    let data_bin = dirs_path().join("bin").join(name);
    if data_bin.exists() {
        return Some(data_bin.to_string_lossy().into_owned());
    }

    // Well-known paths
    let candidates: &[&str] = &[
        // Homebrew Apple Silicon
        "/opt/homebrew/bin/whisper-cli",
        "/opt/homebrew/bin/llama-cli",
        // Homebrew Intel
        "/usr/local/bin/whisper-cli",
        "/usr/local/bin/llama-cli",
        // common Linux installs
        "/usr/bin/whisper-cli",
        "/usr/bin/llama-cli",
        "/usr/local/bin/whisper-cli",
        "/usr/local/bin/llama-cli",
    ];
    for &path in candidates {
        if path.contains(name) && std::path::Path::new(path).exists() {
            return Some(path.to_string());
        }
    }

    // Fall back to PATH lookup
    #[cfg(target_os = "windows")]
    let which_cmd = "where";
    #[cfg(not(target_os = "windows"))]
    let which_cmd = "which";

    if let Ok(out) = std::process::Command::new(which_cmd).arg(name).output() {
        if out.status.success() {
            let found = String::from_utf8_lossy(&out.stdout)
                .lines()
                .next()
                .unwrap_or("")
                .trim()
                .to_string();
            if !found.is_empty() {
                return Some(found);
            }
        }
    }

    None
}

#[tauri::command]
fn check_installations(state: State<'_, AppState>) -> InstallStatus {
    let whisper_name = if cfg!(target_os = "windows") {
        "whisper-cli.exe"
    } else {
        "whisper-cli"
    };
    let llama_name = if cfg!(target_os = "windows") {
        "llama-cli.exe"
    } else {
        "llama-cli"
    };

    let whisper_path = find_binary(whisper_name).or_else(|| {
        // Also accept if config already has a valid path
        let cfg = state.config.lock().unwrap();
        if !cfg.whisper_path.is_empty()
            && std::path::Path::new(&cfg.whisper_path).exists()
        {
            Some(cfg.whisper_path.clone())
        } else {
            None
        }
    });

    let llama_path = find_binary(llama_name).or_else(|| {
        let cfg = state.config.lock().unwrap();
        if !cfg.llama_path.is_empty()
            && std::path::Path::new(&cfg.llama_path).exists()
        {
            Some(cfg.llama_path.clone())
        } else {
            None
        }
    });

    // Scan Lontar/models/ and return a filename → {path, size_bytes} map.
    let mut model_paths = std::collections::HashMap::new();
    let models_dir = dirs_path().join("models");
    if let Ok(entries) = std::fs::read_dir(&models_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_file() {
                if let Some(name) = path.file_name() {
                    let size_bytes = path.metadata().map(|m| m.len()).unwrap_or(0);
                    model_paths.insert(
                        name.to_string_lossy().to_string(),
                        ModelFileInfo {
                            path: path.to_string_lossy().to_string(),
                            size_bytes,
                        },
                    );
                }
            }
        }
    }

    InstallStatus {
        whisper_path,
        llama_path,
        model_paths,
    }
}

// ---------------------------------------------------------------------------
// Install whisper.cpp
// ---------------------------------------------------------------------------

/// Download + install whisper-cli binary for the current platform.
/// Progress events are emitted with id = "whisper".
/// Returns the path to the installed binary.
#[tauri::command]
fn install_whisper(app: AppHandle, state: State<'_, AppState>) -> Result<(), String> {
    let state_arc = Arc::clone(&state.config);
    thread::spawn(move || {
        if let Err(e) = do_install_whisper(&app, &state_arc) {
            let _ = app.emit(
                "download-progress",
                DownloadProgress {
                    id: "whisper".into(),
                    downloaded: 0,
                    total: 0,
                    percent: 0.0,
                    done: true,
                    error: Some(e),
                    path: None,
                },
            );
        }
    });
    Ok(())
}

/// Fetch the latest release from GitHub and find an asset whose name satisfies `pred`.
/// Returns `(asset_name, browser_download_url)`.
fn fetch_github_release_asset(
    owner: &str,
    repo: &str,
    pred: impl Fn(&str) -> bool,
) -> Result<(String, String), String> {
    let api_url = format!("https://api.github.com/repos/{owner}/{repo}/releases/latest");
    let client = reqwest::blocking::Client::builder()
        .user_agent("lontar-app/1.0")
        .timeout(std::time::Duration::from_secs(15))
        .build()
        .map_err(|e| e.to_string())?;
    let resp = client
        .get(&api_url)
        .send()
        .map_err(|e| format!("GitHub API request failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!(
            "GitHub API returned HTTP {} for {owner}/{repo}",
            resp.status()
        ));
    }
    let json: serde_json::Value = resp.json().map_err(|e| e.to_string())?;
    let assets = json["assets"]
        .as_array()
        .ok_or("No assets array in GitHub API response")?;
    for asset in assets {
        let name = asset["name"].as_str().unwrap_or("");
        if pred(name) {
            let url = asset["browser_download_url"]
                .as_str()
                .unwrap_or("")
                .to_string();
            return Ok((name.to_string(), url));
        }
    }
    let tag = json["tag_name"].as_str().unwrap_or("?");
    Err(format!(
        "No matching asset for {owner}/{repo} release {tag}"
    ))
}

fn emit_dl_start(app: &AppHandle, id: &str) {
    let _ = app.emit(
        "download-progress",
        DownloadProgress {
            id: id.into(),
            downloaded: 0,
            total: 0,
            percent: 0.0,
            done: false,
            error: None,
            path: None,
        },
    );
}

fn emit_dl_done(app: &AppHandle, id: &str, path: String) {
    let _ = app.emit(
        "download-progress",
        DownloadProgress {
            id: id.into(),
            downloaded: 0,
            total: 0,
            percent: 100.0,
            done: true,
            error: None,
            path: Some(path),
        },
    );
}

fn do_install_whisper(app: &AppHandle, config_arc: &Arc<Mutex<Config>>) -> Result<(), String> {
    let platform = release_platform();
    emit_dl_start(app, "whisper");

    // ── macOS: whisper.cpp releases have no macOS/Linux binaries.
    //           Install via Homebrew which provides `whisper-cli`.
    #[cfg(target_os = "macos")]
    {
        let _ = platform; // silence unused warning
        let status = std::process::Command::new("brew")
            .args(["install", "whisper-cpp"])
            .status()
            .map_err(|e| {
                format!("Failed to run brew: {e}. Install Homebrew first: https://brew.sh")
            })?;
        if !status.success() {
            return Err(
                "brew install whisper-cpp failed. Run it manually in Terminal.".to_string(),
            );
        }
        // Locate the binary Homebrew just installed
        let candidates = [
            "/opt/homebrew/bin/whisper-cli",  // Apple Silicon
            "/usr/local/bin/whisper-cli",      // Intel Mac
        ];
        let path_str = candidates
            .iter()
            .find(|p| std::path::Path::new(p).exists())
            .map(|p| p.to_string())
            .ok_or_else(|| {
                "whisper-cli not found after brew install. Try: which whisper-cli".to_string()
            })?;
        {
            let mut cfg = config_arc.lock().unwrap();
            cfg.whisper_path = path_str.clone();
        }
        emit_dl_done(app, "whisper", path_str);
        return Ok(());
    }

    // ── Windows: download whisper-bin-x64.zip from ggml-org/whisper.cpp
    #[cfg(target_os = "windows")]
    {
        let data_dir = lontar_data_dir()?;
        let bin_dir = data_dir.join("bin");
        std::fs::create_dir_all(&bin_dir).map_err(|e| e.to_string())?;

        let asset_suffix = if platform == "win-x64" {
            "whisper-bin-x64.zip"
        } else {
            "whisper-bin-Win32.zip"
        };
        let (asset_name, url) =
            fetch_github_release_asset("ggml-org", "whisper.cpp", |n| n == asset_suffix)?;

        let archive_path = bin_dir.join(&asset_name);
        stream_download(&url, &archive_path, "whisper", app)?;

        let extract_dir = bin_dir.join("whisper_extracted");
        std::fs::create_dir_all(&extract_dir).map_err(|e| e.to_string())?;
        let extracted = extract_zip(&archive_path, &extract_dir)?;
        let _ = std::fs::remove_file(&archive_path);

        let binary = extracted
            .iter()
            .find(|p| p.file_name().map(|n| n == "whisper-cli.exe").unwrap_or(false))
            .cloned()
            .ok_or_else(|| {
                format!("whisper-cli.exe not found in archive. Contents: {extracted:?}")
            })?;
        let dest = bin_dir.join("whisper-cli.exe");
        std::fs::copy(&binary, &dest).map_err(|e| e.to_string())?;
        let _ = std::fs::remove_dir_all(&extract_dir);

        let path_str = dest.to_string_lossy().to_string();
        {
            let mut cfg = config_arc.lock().unwrap();
            cfg.whisper_path = path_str.clone();
        }
        emit_dl_done(app, "whisper", path_str);
        return Ok(());
    }

    // ── Linux: no official pre-built binaries; guide the user.
    #[allow(unreachable_code)]
    Err(
        "whisper.cpp does not provide Linux pre-built binaries. \
         Build from source or use your distro's package manager: \
         https://github.com/ggml-org/whisper.cpp"
            .to_string(),
    )
}

// ---------------------------------------------------------------------------
// Install llama.cpp
// ---------------------------------------------------------------------------

#[tauri::command]
fn install_llama(app: AppHandle, state: State<'_, AppState>) -> Result<(), String> {
    let state_arc = Arc::clone(&state.config);
    thread::spawn(move || {
        if let Err(e) = do_install_llama(&app, &state_arc) {
            let _ = app.emit(
                "download-progress",
                DownloadProgress {
                    id: "llama".into(),
                    downloaded: 0,
                    total: 0,
                    percent: 0.0,
                    done: true,
                    error: Some(e),
                    path: None,
                },
            );
        }
    });
    Ok(())
}

fn do_install_llama(app: &AppHandle, config_arc: &Arc<Mutex<Config>>) -> Result<(), String> {
    let platform = release_platform();
    let data_dir = lontar_data_dir()?;
    let bin_dir = data_dir.join("bin");
    std::fs::create_dir_all(&bin_dir).map_err(|e| e.to_string())?;

    // Dynamically resolve the latest llama.cpp release asset for this platform.
    // Asset naming as of b8724+ (ggml-org/llama.cpp):
    //   macOS:   llama-{tag}-bin-macos-arm64.tar.gz  /  llama-{tag}-bin-macos-x64.tar.gz
    //   Linux:   llama-{tag}-bin-ubuntu-x64.tar.gz   /  llama-{tag}-bin-ubuntu-arm64.tar.gz
    //   Windows: llama-{tag}-bin-win-cpu-x64.zip      /  llama-{tag}-bin-win-cpu-arm64.zip
    let (suffix, is_zip): (&str, bool) = match platform {
        "macos-arm64"    => ("-bin-macos-arm64.tar.gz", false),
        "macos-x86_64"   => ("-bin-macos-x64.tar.gz",   false),
        "ubuntu-x86_64"  => ("-bin-ubuntu-x64.tar.gz",  false),
        "ubuntu-aarch64" => ("-bin-ubuntu-arm64.tar.gz", false),
        "win-x64"        => ("-bin-win-cpu-x64.zip",    true),
        "win-arm64"      => ("-bin-win-cpu-arm64.zip",  true),
        _ => {
            return Err(format!(
                "Platform '{platform}' has no pre-built llama-cli. \
                 Build from source: https://github.com/ggml-org/llama.cpp"
            ))
        }
    };

    emit_dl_start(app, "llama");

    let (asset_name, url) = fetch_github_release_asset("ggml-org", "llama.cpp", |n| {
        // Match e.g. "llama-b8724-bin-macos-arm64.tar.gz" — no extra variant suffixes
        n.starts_with("llama-") && n.ends_with(suffix) && !n.contains("kleidiai") && !n.contains("openvino") && !n.contains("rocm") && !n.contains("vulkan") && !n.contains("sycl") && !n.contains("hip") && !n.contains("opencl") && !n.contains("openEuler") && !n.contains("910") && !n.contains("310")
    })?;

    let archive_path = bin_dir.join(&asset_name);
    stream_download(&url, &archive_path, "llama", app)?;

    let extract_dir = bin_dir.join("llama_extracted");
    std::fs::create_dir_all(&extract_dir).map_err(|e| e.to_string())?;

    let extracted = if is_zip {
        extract_zip(&archive_path, &extract_dir)?
    } else {
        extract_tar_gz(&archive_path, &extract_dir)?
    };

    let _ = std::fs::remove_file(&archive_path);

    let binary_name = if cfg!(target_os = "windows") {
        "llama-cli.exe"
    } else {
        "llama-cli"
    };

    let binary = extracted
        .iter()
        .find(|p| p.file_name().map(|n| n == binary_name).unwrap_or(false))
        .cloned()
        .ok_or_else(|| {
            format!("llama-cli binary not found in release archive. Contents: {extracted:?}")
        })?;

    let dest = bin_dir.join(binary_name);
    std::fs::copy(&binary, &dest).map_err(|e| e.to_string())?;
    set_executable(&dest)?;

    // Copy runtime libraries that accompany llama-cli on macOS/Linux.
    // Without these files the binary can fail at launch with dyld/ld errors.
    for path in &extracted {
        if path == &binary || !path.is_file() || !is_runtime_library(path) {
            continue;
        }
        if let Some(name) = path.file_name() {
            let lib_dest = bin_dir.join(name);
            let _ = std::fs::copy(path, &lib_dest);
        }
    }

    let _ = std::fs::remove_dir_all(&extract_dir);

    let path_str = dest.to_string_lossy().to_string();

    {
        let mut cfg = config_arc.lock().unwrap();
        cfg.llama_path = path_str.clone();
    }

    emit_dl_done(app, "llama", path_str);
    Ok(())
}

// ---------------------------------------------------------------------------
// Download model
// ---------------------------------------------------------------------------

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ModelSpec {
    pub id: String,       // internal id, e.g. "whisper-base" or "llama-3b"
    pub url: String,      // direct download URL (GGUF / bin)
    pub filename: String, // local filename to save as
}

#[tauri::command]
fn download_model(spec: ModelSpec, app: AppHandle, state: State<'_, AppState>) -> Result<(), String> {
    let state_arc = Arc::clone(&state.config);
    thread::spawn(move || {
        if let Err(e) = do_download_model(&spec, &app, &state_arc) {
            let _ = app.emit(
                "download-progress",
                DownloadProgress {
                    id: spec.id.clone(),
                    downloaded: 0,
                    total: 0,
                    percent: 0.0,
                    done: true,
                    error: Some(e),
                    path: None,
                },
            );
        }
    });
    Ok(())
}

fn do_download_model(
    spec: &ModelSpec,
    app: &AppHandle,
    config_arc: &Arc<Mutex<Config>>,
) -> Result<(), String> {
    let data_dir = lontar_data_dir()?;
    let models_dir = data_dir.join("models");
    std::fs::create_dir_all(&models_dir).map_err(|e| e.to_string())?;

    let dest = models_dir.join(&spec.filename);

    // Skip if the file exists AND has a non-zero size. Partial downloads (zero or
    // incomplete) are automatically re-downloaded thanks to the temp-file strategy
    // in stream_download. Any leftover .tmp files are silently removed first.
    let tmp = dest.with_extension("tmp");
    let _ = std::fs::remove_file(&tmp); // clean up any previous partial .tmp

    if dest.exists() && dest.metadata().map(|m| m.len()).unwrap_or(0) > 0 {
        let path_str = dest.to_string_lossy().to_string();
        auto_update_model_config(&spec.id, &path_str, config_arc);
        let _ = app.emit(
            "download-progress",
            DownloadProgress {
                id: spec.id.clone(),
                downloaded: dest.metadata().map(|m| m.len()).unwrap_or(0),
                total: dest.metadata().map(|m| m.len()).unwrap_or(0),
                percent: 100.0,
                done: true,
                error: None,
                path: Some(path_str),
            },
        );
        return Ok(());
    }

    let _ = app.emit(
        "download-progress",
        DownloadProgress {
            id: spec.id.clone(),
            downloaded: 0,
            total: 0,
            percent: 0.0,
            done: false,
            error: None,
            path: None,
        },
    );

    stream_download(&spec.url, &dest, &spec.id, app)?;

    let path_str = dest.to_string_lossy().to_string();
    auto_update_model_config(&spec.id, &path_str, config_arc);

    let _ = app.emit(
        "download-progress",
        DownloadProgress {
            id: spec.id.clone(),
            downloaded: dest.metadata().map(|m| m.len()).unwrap_or(0),
            total: dest.metadata().map(|m| m.len()).unwrap_or(0),
            percent: 100.0,
            done: true,
            error: None,
            path: Some(path_str),
        },
    );

    Ok(())
}

fn auto_update_model_config(id: &str, path: &str, config_arc: &Arc<Mutex<Config>>) {
    let mut cfg = config_arc.lock().unwrap();
    if id.starts_with("whisper") {
        cfg.whisper_model = path.to_string();
    } else if id.starts_with("llama") || id.starts_with("gemma") || id.starts_with("mistral") || id.starts_with("qwen") {
        cfg.llama_model = path.to_string();
    }
}

// ---------------------------------------------------------------------------
// Delete a downloaded model file
// ---------------------------------------------------------------------------

#[tauri::command]
fn delete_model(filename: String, state: State<'_, AppState>) -> Result<(), String> {
    let path = dirs_path().join("models").join(&filename);
    if path.exists() {
        std::fs::remove_file(&path).map_err(|e| format!("Failed to delete {filename}: {e}"))?;
    }
    // Clear config if this was the active model
    {
        let mut cfg = state.config.lock().unwrap();
        let path_str = path.to_string_lossy().to_string();
        if cfg.whisper_model == path_str {
            cfg.whisper_model = String::new();
        }
        if cfg.llama_model == path_str {
            cfg.llama_model = String::new();
        }
        persist_config(&cfg);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Transcription via whisper.cpp
// ---------------------------------------------------------------------------

#[tauri::command]
fn transcribe_chunk(
    wav_base64: String,
    append: bool,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<(), String> {
    let (whisper_path, whisper_model) = {
        let cfg = state.config.lock().unwrap();
        (cfg.whisper_path.clone(), cfg.whisper_model.clone())
    };

    if whisper_model.is_empty() {
        return Err(
            "Whisper model path not configured. Open Settings to configure it.".to_string(),
        );
    }

    // If whisper is already running, queue the chunk instead of dropping it.
    {
        let busy = state.whisper_busy.lock().unwrap();
        if *busy {
            let mut q = state.chunk_queue.lock().unwrap();
            // Keep at most 3 pending chunks to bound latency — drop the oldest if full.
            if q.len() >= 3 {
                q.pop_front();
            }
            q.push_back((wav_base64, append));
            let _ = app.emit(
                "status",
                StatusEvent {
                    message: format!("Queued chunk ({} pending)…", q.len()),
                    status_type: "info".to_string(),
                },
            );
            return Ok(());
        }
    }

    // Mark busy and spawn the worker.
    *state.whisper_busy.lock().unwrap() = true;

    let transcript_arc = Arc::clone(&state.transcript);
    let busy_arc = Arc::clone(&state.whisper_busy);
    let queue_arc = Arc::clone(&state.chunk_queue);

    thread::spawn(move || {
        // Process the current chunk, then drain the queue.
        let mut current_wav = wav_base64;
        let mut current_append = append;

        loop {
            let _ = app.emit(
                "status",
                StatusEvent {
                    message: "Transcribing…".to_string(),
                    status_type: "processing".to_string(),
                },
            );

            match run_whisper(&current_wav, &whisper_path, &whisper_model) {
                Ok(chunk_text) if !chunk_text.is_empty() => {
                    // Deduplicate overlap: strip the suffix of the existing transcript
                    // that matches a prefix of the new chunk (boundary-word recovery).
                    let deduped = {
                        let mut t = transcript_arc.lock().unwrap();
                        let text = if current_append && !t.is_empty() {
                            dedupe_overlap(t.as_str(), &chunk_text)
                        } else {
                            chunk_text.clone()
                        };
                        if current_append && !t.is_empty() && !text.is_empty() {
                            t.push(' ');
                        } else if !current_append {
                            t.clear();
                        }
                        t.push_str(&text);
                        t.clone()
                    };

                    let _ = app.emit(
                        "transcript-chunk",
                        TranscriptEvent {
                            chunk: chunk_text,
                            full: deduped,
                        },
                    );

                    let _ = app.emit(
                        "status",
                        StatusEvent {
                            message: "Transcript updated".to_string(),
                            status_type: "success".to_string(),
                        },
                    );
                }
                Ok(_) => {
                    let _ = app.emit(
                        "status",
                        StatusEvent {
                            message: "No speech detected".to_string(),
                            status_type: "info".to_string(),
                        },
                    );
                }
                Err(e) => {
                    let _ = app.emit(
                        "status",
                        StatusEvent {
                            message: format!("Transcription error: {e}"),
                            status_type: "error".to_string(),
                        },
                    );
                }
            }

            // Try to pick up the next queued chunk.
            let next = queue_arc.lock().unwrap().pop_front();
            match next {
                Some((wav, app_flag)) => {
                    current_wav = wav;
                    current_append = app_flag;
                }
                None => break,
            }
        }

        // Release busy lock — worker is done.
        *busy_arc.lock().unwrap() = false;
    });

    Ok(())
}

/// Strip leading/trailing punctuation from a word for overlap comparison.
/// Keeps hyphens inside compound words (e.g. "kata-kata").
fn normalize_word(w: &str) -> String {
    w.trim_matches(|c: char| c.is_ascii_punctuation() && c != '-')
        .to_lowercase()
}

/// Remove the portion of `new_text` that duplicates the tail of `existing`.
/// Uses longest-common-suffix matching at the word level (punctuation-normalised)
/// to handle overlap regions where Whisper re-transcribes the same audio.
fn dedupe_overlap(existing: &str, new_text: &str) -> String {
    let ex_words: Vec<&str> = existing.split_whitespace().collect();
    let new_words: Vec<&str> = new_text.split_whitespace().collect();

    if ex_words.is_empty() || new_words.is_empty() {
        return new_text.to_string();
    }

    // Require at least 2-word match to avoid accidental false-positive removal.
    let max_check = ex_words.len().min(new_words.len()).min(40);
    for n in (2..=max_check).rev() {
        let ex_tail = &ex_words[ex_words.len() - n..];
        let new_head = &new_words[..n];
        let matches = ex_tail
            .iter()
            .zip(new_head.iter())
            .all(|(a, b)| normalize_word(a) == normalize_word(b));
        if matches {
            // Strip the overlapping head — return only the genuinely new words.
            let remainder = new_words[n..].join(" ");
            return remainder;
        }
    }
    new_text.to_string()
}

fn run_whisper(wav_base64: &str, whisper_path: &str, model: &str) -> Result<String, String> {
    // Pre-flight checks
    if model.is_empty() {
        return Err("Whisper model path not configured. Open Settings and download a Whisper model.".to_string());
    }
    if !std::path::Path::new(model).exists() {
        return Err(format!("Model file not found: {model}"));
    }

    let wav_bytes = general_purpose::STANDARD
        .decode(wav_base64)
        .map_err(|e| format!("Base64 decode error: {e}"))?;

    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    let temp_path = std::env::temp_dir().join(format!("lontar_{ts}.wav"));

    std::fs::write(&temp_path, &wav_bytes)
        .map_err(|e| format!("Failed to write temp WAV: {e}"))?;

    let output = Command::new(whisper_path)
        .args([
            "-m",
            model,
            "-f",
            temp_path.to_str().unwrap_or_default(),
            "-l",
            "auto",
            "-np",
            // NOTE: do NOT add --no-gpu here — it causes "failed to initialize whisper context"
            // The Metal residency-set SIGABRT only occurs at process exit, after transcription
            // is complete and stdout has the result.
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("Failed to run whisper-cli: {e}"))?;

    let _ = std::fs::remove_file(&temp_path);

    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();

    // Parse ONLY stdout for transcription — stderr contains Metal init logs that
    // must not bleed into the transcript text.
    // Whisper-cli writes timestamped results exclusively to stdout.
    let mut result = String::new();
    for line in stdout.lines() {
        let line = line.trim();
        // Match SRT / VTT-style timestamps:  [00:00:00.000 --> 00:00:04.000]  text
        if line.contains("-->") && line.contains('[') {
            if let Some(pos) = line.find(']') {
                let text = line[pos + 1..].trim();
                if !text.is_empty() {
                    if !result.is_empty() {
                        result.push(' ');
                    }
                    result.push_str(text);
                }
            }
        }
    }

    // If stdout had valid transcription content, return it even if exit was non-zero
    // (whisper-cli 1.8.x can SIGABRT during Metal cleanup after a successful run).
    if !result.is_empty() {
        return Ok(result.trim().to_string());
    }

    // No transcription found — now check for errors.
    if !output.status.success() {
        let err_line = stderr
            .lines()
            .find(|l| l.contains("error") || l.contains("failed"))
            .unwrap_or(stderr.trim())
            .trim()
            .to_string();
        return Err(format!("whisper-cli error: {err_line}"));
    }

    // Exit was 0 but no timestamped output — treat as silence / no speech.
    Ok(String::new())
}

// ---------------------------------------------------------------------------
// LLM processing via llama.cpp
// ---------------------------------------------------------------------------

#[tauri::command]
fn process_with_llm(
    transcript: String,
    prompt_type: String,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<(), String> {
    if transcript.trim().is_empty() {
        return Err("No transcript to process".to_string());
    }

    let (llama_path, llama_model) = {
        let cfg = state.config.lock().unwrap();
        (cfg.llama_path.clone(), cfg.llama_model.clone())
    };

    if llama_model.is_empty() {
        return Err(
            "LLaMA model path not configured. Open Settings to configure it.".to_string(),
        );
    }

    let prompt = build_prompt(&prompt_type, &transcript);
    let prompt_type_clone = prompt_type.clone();

    thread::spawn(move || {
        let _ = app.emit(
            "status",
            StatusEvent {
                message: format!("Generating {prompt_type_clone}…"),
                status_type: "processing".to_string(),
            },
        );

        if let Err(e) = stream_llm(&llama_path, &llama_model, &prompt, &prompt_type_clone, &app) {
            let _ = app.emit(
                "status",
                StatusEvent {
                    message: format!("LLM error: {e}"),
                    status_type: "error".to_string(),
                },
            );
            // Also show the error in the AI results panel so it's visible
            // even after the status bar auto-clears.
            let _ = app.emit(
                "llm-chunk",
                LlmEvent {
                    text: format!("⚠ {e}"),
                    done: false,
                    prompt_type: prompt_type_clone.clone(),
                },
            );
            let _ = app.emit(
                "llm-chunk",
                LlmEvent {
                    text: String::new(),
                    done: true,
                    prompt_type: prompt_type_clone,
                },
            );
        }
    });

    Ok(())
}

fn normalize_lang_token(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric())
        .collect::<String>()
        .to_lowercase()
}

/// Lightweight language detector for meeting transcripts.
/// Returns "id" for Indonesian and "en" for English.
fn detect_transcript_language(transcript: &str) -> &'static str {
    let id_markers = [
        "yang", "dan", "untuk", "dengan", "tidak", "akan", "sudah", "belum", "kita",
        "saya", "kami", "anda", "ini", "itu", "dalam", "rapat", "tindakan", "ringkasan",
        "poin", "karena", "agar", "dari", "pada", "adalah", "jadi", "bisa", "harus",
    ];
    let en_markers = [
        "the", "and", "for", "with", "not", "will", "already", "yet", "we", "i", "you",
        "this", "that", "in", "meeting", "action", "summary", "key", "because", "from",
        "is", "are", "be", "can", "must", "should", "to", "of", "on", "as",
    ];

    let mut id_score = 0usize;
    let mut en_score = 0usize;

    for raw in transcript.split_whitespace() {
        let w = normalize_lang_token(raw);
        if w.is_empty() {
            continue;
        }

        if id_markers.contains(&w.as_str()) {
            id_score += 1;
        }
        if en_markers.contains(&w.as_str()) {
            en_score += 1;
        }

        // Common Indonesian morphology cues.
        if w.starts_with("meng")
            || w.starts_with("men")
            || w.starts_with("ber")
            || w.starts_with("ter")
            || w.ends_with("kan")
            || w.ends_with("nya")
        {
            id_score += 1;
        }
    }

    if id_score > en_score {
        "id"
    } else {
        "en"
    }
}

fn build_prompt(prompt_type: &str, transcript: &str) -> String {
    let lang = detect_transcript_language(transcript);

    if lang == "id" {
        return match prompt_type {
            "summary" => format!(
                "Kamu adalah asisten rapat profesional. Buat output gabungan berisi: (1) Ringkasan rapat yang jelas dan ringkas, dan (2) Poin-poin kunci diskusi/keputusan. Fokus pada keputusan dan hasil rapat. Jawab HANYA dalam Bahasa Indonesia. Gunakan format markdown dengan heading berikut:\n\n## Ringkasan\n...\n\n## Poin Kunci\n- ...\n\nTranskrip:\n{transcript}\n\nHasil:"
            ),
            "action_items" => format!(
                "Kamu adalah asisten rapat profesional. Ekstrak semua action item dari transkrip rapat berikut. Format sebagai daftar bernomor. Sertakan PIC (penanggung jawab) dan deadline jika disebutkan. Jawab HANYA dalam Bahasa Indonesia.\n\nTranskrip:\n{transcript}\n\nAction Items:"
            ),
            "key_points" => format!(
                "Kamu adalah asisten rapat profesional. Tulis poin-poin diskusi utama dan keputusan penting dari transkrip rapat berikut. Jawab HANYA dalam Bahasa Indonesia.\n\nTranskrip:\n{transcript}\n\nPoin Kunci:"
            ),
            _ => format!(
                "Analisis transkrip rapat berikut dan jawab HANYA dalam Bahasa Indonesia:\n{transcript}\n\nAnalisis:"
            ),
        };
    }

    match prompt_type {
        "summary" => format!(
            "You are a professional meeting assistant. Produce a combined output containing: (1) a clear concise meeting summary, and (2) key discussion points/decisions. Focus on decisions and outcomes. Answer ONLY in English. Use markdown with these headings:\n\n## Summary\n...\n\n## Key Points\n- ...\n\nTranscript:\n{transcript}\n\nOutput:"
        ),
        "action_items" => format!(
            "You are a professional meeting assistant. Extract all action items from the following meeting transcript. Format as a numbered list. Include the owner and deadline if mentioned. Answer ONLY in English.\n\nTranscript:\n{transcript}\n\nAction Items:"
        ),
        "key_points" => format!(
            "You are a professional meeting assistant. List key discussion points and important decisions from the following meeting transcript. Answer ONLY in English.\n\nTranscript:\n{transcript}\n\nKey Points:"
        ),
        _ => format!(
            "Analyze this meeting transcript and answer ONLY in English:\n{transcript}\n\nAnalysis:"
        ),
    }
}

/// Parse the response from `llama-cli --single-turn --simple-io` stdout.
///
/// Stdout structure (verified empirically):
///   [banner: ASCII art, "available commands:", …]
///   > {prompt echo – may span multiple lines if prompt has \n}
///   (blank line)
///   [Start thinking]           ← thinking/reasoning models only (Gemma 4, etc.)
///   …thinking content…
///   [End thinking]
///   (blank line)
///   {ACTUAL RESPONSE}          ← what we want
///   [ Prompt: X t/s | … ]      ← footer
///   Exiting...
fn parse_llama_cli_output(raw: &str) -> String {
    // 1. Strip the performance-stats footer.
    let text = if let Some(p) = raw.find("\n[ Prompt:") {
        raw[..p].trim_end()
    } else if let Some(p) = raw.find("\nExiting...") {
        raw[..p].trim_end()
    } else {
        raw.trim_end()
    };

    // 2. Thinking models: take everything AFTER [End thinking].
    if let Some(end_pos) = text.rfind("[End thinking]") {
        return text[end_pos + "[End thinking]".len()..].trim().to_string();
    }

    // 3. Non-thinking models: the response follows the echoed prompt.
    //    The echoed prompt starts with "> " and ends when the
    //    "available commands:" block was already printed above it.
    //    Find the LAST occurrence of "\n> " (the final prompt echo line),
    //    then take everything after the next blank line.
    if let Some(echo_pos) = text.rfind("\n> ") {
        let after_echo = &text[echo_pos + 3..];
        // The prompt echo may span multiple lines; the response starts
        // after the first stretch of blank lines in `after_echo`.
        if let Some(blank_pos) = after_echo.find("\n\n") {
            let candidate = after_echo[blank_pos + 2..].trim();
            if !candidate.is_empty() {
                return candidate.to_string();
            }
        }
        // Single-line prompt echo — response starts right after.
        return after_echo.trim().to_string();
    }

    // 4. Last-resort: take everything after the banner (after "available commands:").
    if let Some(cmd_pos) = text.rfind("available commands:") {
        let after_cmds = &text[cmd_pos + "available commands:".len()..];
        // Skip the command list lines (all begin with "  /") and the following blanks.
        let content = after_cmds
            .lines()
            .skip_while(|l| l.trim_start().starts_with('/') || l.is_empty())
            .collect::<Vec<_>>()
            .join("\n");
        if !content.trim().is_empty() {
            return content.trim().to_string();
        }
    }

    text.trim().to_string()
}

fn stream_llm(
    llama_path: &str,
    model: &str,
    prompt: &str,
    prompt_type: &str,
    app: &AppHandle,
) -> Result<(), String> {
    // Write debug log to /tmp/lontar_llm_debug.txt
    let debug_path = "/tmp/lontar_llm_debug.txt";

    let (resolved_llama_path, resolver_logs) = resolve_llama_cli_path(llama_path);

    let _ = std::fs::write(debug_path, format!(
        "=== llama_path(config): {:?}\n=== llama_path(resolved): {:?}\n=== model: {:?}\n=== prompt (first 200): {:?}\n=== resolver logs ===\n{}\n",
        llama_path,
        resolved_llama_path,
        model,
        &prompt[..prompt.len().min(200)],
        resolver_logs.join("\n")
    ));

    // Check if binary exists
    if resolved_llama_path.contains('/') && !std::path::Path::new(&resolved_llama_path).exists() {
        let msg = format!("llama-cli binary not found at: {resolved_llama_path}");
        let _ = std::fs::write(debug_path, format!("ERROR: {msg}\n"));
        return Err(msg);
    }

    let output = Command::new(&resolved_llama_path)
        .args([
            "-m", model,
            "-p", prompt,
            "-n", "1024",
            "--single-turn",
            "--no-display-prompt",
            "--simple-io",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("Failed to launch llama-cli: {e}"))?;

    let raw_stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let raw_stderr = String::from_utf8_lossy(&output.stderr).to_string();

    // Write full output to debug file for inspection
    let _ = std::fs::write(debug_path, format!(
        "=== llama_path(config): {:?}\n=== llama_path(resolved): {:?}\n=== model: {:?}\n=== exit: {:?}\n\
         === STDOUT ({} bytes) ===\n{}\n\
         === STDERR ({} bytes) ===\n{}\n",
        llama_path,
        resolved_llama_path,
        model,
        output.status.code(),
        raw_stdout.len(), raw_stdout,
        raw_stderr.len(), raw_stderr
    ));

    let response = parse_llama_cli_output(&raw_stdout);

    if response.is_empty() {
        return Err(format!(
            "No response parsed from LLM output (exit={:?}, stdout={} bytes). \
             See /tmp/lontar_llm_debug.txt for details.",
            output.status.code(), raw_stdout.len()
        ));
    }

    // Emit line-by-line so the frontend renders progressively.
    for line in response.lines() {
        let _ = app.emit("llm-chunk", LlmEvent {
            text: format!("{line}\n"),
            done: false,
            prompt_type: prompt_type.to_string(),
        });
    }

    let _ = app.emit("llm-chunk", LlmEvent {
        text: String::new(),
        done: true,
        prompt_type: prompt_type.to_string(),
    });

    Ok(())
}


// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .manage(AppState::default())
        .invoke_handler(tauri::generate_handler![
            get_config,
            set_config,
            get_transcript,
            clear_transcript,
            transcribe_chunk,
            process_with_llm,
            check_installations,
            install_whisper,
            install_llama,
            download_model,
            delete_model,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}

