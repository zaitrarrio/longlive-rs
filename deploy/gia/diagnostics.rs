//! Only allowlisted codes and booleans cross the RunPod job boundary.
use anyhow::{Context, Result, ensure};
use serde_json::{Value,json};
use std::{fs, io::Read, path::{Path,PathBuf},process::{Command,Stdio},time::{Duration,Instant}};

#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub(super) struct Failure(pub &'static str,pub &'static str);
impl std::fmt::Display for Failure {
    fn fmt(&self,f:&mut std::fmt::Formatter<'_>)->std::fmt::Result {
        write!(f,"{}:{}",self.0,self.1)
    }
}
impl std::error::Error for Failure {}

const DIRS: &[&str]=&["/usr/lib/x86_64-linux-gnu","/usr/local/nvidia/lib64","/usr/lib64",
    "/usr/local/nvidia/lib","/usr/lib/x86_64-linux-gnu/nvidia/current","/lib/x86_64-linux-gnu","/usr/lib"];
fn library(name:&str)->Option<PathBuf>{
    DIRS.iter().map(|dir|Path::new(dir).join(name)).find(|path|path.is_file())
}
fn known_manifest()->bool {
    ["/etc/vulkan/icd.d","/usr/share/vulkan/icd.d","/usr/local/share/vulkan/icd.d"]
        .iter().any(|root|fs::read_dir(root).into_iter().flatten().flatten()
        .any(|e|e.file_name().to_string_lossy().contains("nvidia")))
}
fn facts()->Value {
    json!({"nvidia_ctl":Path::new("/dev/nvidiactl").exists(),
        "nvidia_glx":library("libGLX_nvidia.so.0").is_some(),
        "nvidia_egl":library("libEGL_nvidia.so.0").is_some(),
        "nvidia_manifest":known_manifest(),
        "vulkan_loader":library("libvulkan.so.1").is_some()})
}

fn classify(stderr:&str,stdout:&str,stage:&'static str,killed:bool)->Failure {
    let text=stderr.to_ascii_lowercase();
    let has=|s:&str|text.contains(s);
    if killed {return Failure(stage,"process_killed")}
    if has("no space left") {return Failure("scratch","disk_full")}
    if has("permission denied") {return Failure(stage,"permission_denied")}
    if has("out of memory")||has("outofmemory")||has("out_of_device_memory")||has("allocation failed"){
        return Failure(stage,"out_of_memory")
    }
    if has("software rasterizer") {return Failure("adapter","software_only")}
    if has("no webgpu adapter")||has("no suitable gpu")||has("no adapter")||has("no available adapter") {
        return Failure("adapter","no_hardware_adapter")
    }
    if has("request_device") {return Failure("adapter","device_init_failed")}
    if has("device lost")||has("devicelost") {return Failure(stage,"device_lost")}
    if has("shader")||has("wgsl") {return Failure(stage,"shader_failed")}
    if has("binding size")||has("max_buffer_size") {return Failure(stage,"buffer_limit")}
    if has("validation error") {return Failure(stage,"wgpu_validation")}
    if has("shared librar")||has("symbol lookup error"){return Failure(stage,"missing_library")}
    if has("safetensors")||has("missing tensor")||has("missing weight"){return Failure("model_load","invalid_checkpoint")}
    if stage=="render" && stdout.contains("prompts encoded") && !stdout.contains("\nload "){
        return Failure("model_load","initialization_failed")
    }
    if stage=="render" && stdout.contains("\nload "){return Failure("render","rollout_failed")}
    Failure(stage,"process_failed")
}

pub(super) fn error_code(e:&anyhow::Error,default_stage:&'static str)->Failure{
    if let Some(e)=e.downcast_ref::<Failure>() {return *e}
    let s=format!("{e:#}").to_ascii_lowercase();
    if s.contains("no space left"){return Failure("scratch","disk_full")}
    if s.contains("permission denied"){return Failure(default_stage,"permission_denied")}
    if s.contains("token required"){return Failure("weights","credentials_missing")}
    if s.contains("integrity")||s.contains("digest")||s.contains("wrong weight length"){
        return Failure("weights","integrity_failed")
    }
    if s.contains("weight range unavailable"){return Failure("weights","upstream_unavailable")}
    if s.contains("content range")||s.contains("range length")||s.contains("truncated weight")||
        s.contains("oversized weight"){return Failure("weights","bad_range")}
    if s.contains("timeout"){return Failure(default_stage,"timeout")}
    if s.contains("truncated render"){return Failure("render","truncated")}
    if s.contains("mp4")||s.contains("file size"){return Failure("encode","invalid_output")}
    Failure(default_stage,"operation_failed")
}

fn bounded_read(path:&Path)->String {
    let mut buf=Vec::new();
    if let Ok(f)=fs::File::open(path) {let _=f.take(64*1024).read_to_end(&mut buf);}
    String::from_utf8_lossy(&buf).to_string()
}

// Keep runtime output local to the private per-job directory. The server
// never sends raw stderr, paths, arguments, environment or exit text.
pub(super) fn execute(cmd:&mut Command,dir:&Path,seconds:u64,stage:&'static str)->Result<()> {
    let out=dir.join("stdout.log");
    let err=dir.join("stderr.log");
    cmd.env_clear().env("HOME",dir).env("TMPDIR",dir).env("XDG_RUNTIME_DIR",dir)
        .env("WGPU_BACKEND","vulkan").current_dir(dir).stdin(Stdio::null())
        .stdout(fs::File::create(&out)?).stderr(fs::File::create(&err)?);
    for name in ["LD_LIBRARY_PATH","NVIDIA_VISIBLE_DEVICES","NVIDIA_DRIVER_CAPABILITIES",
                 "VK_DRIVER_FILES","VK_ICD_FILENAMES"]{
        if let Some(v)=std::env::var_os(name){cmd.env(name,v);}
    }
    let icd=dir.join("driver.json");
    if icd.is_file(){cmd.env("VK_DRIVER_FILES",&icd).env("VK_ICD_FILENAMES",&icd);}
    let mut child=cmd.spawn().map_err(|_|Failure(stage,"spawn_failed"))?;
    let t=Instant::now();
    while t.elapsed()<Duration::from_secs(seconds) {
        if let Some(status)=child.try_wait()? {
            if status.success(){return Ok(())}
            return Err(classify(&bounded_read(&err),&bounded_read(&out),stage,status.code().is_none()).into())
        }
        std::thread::sleep(Duration::from_millis(75));
    }
    let _=child.kill(); let _=child.wait();
    Err(Failure(stage,"timeout").into())
}

fn attempt(dir:&Path)->Result<()>{
    let mut child=Command::new(std::env::current_exe()?);
    child.args(["long","--variant","longlive2","--backend","wgpu","--synthetic",
        "--prompt","A boat at dawn","--frames","29","--out","probe.y4m"]);
    execute(&mut child,dir,25,"adapter")?;
    let clip=dir.join("probe.y4m");
    ensure!(clip.metadata()?.len()>=29*48*32*3,"short probe");
    fs::remove_file(clip)?;
    Ok(())
}

pub(super) fn preflight(dir:&Path)->Result<&'static str> {
    let mut fault=match attempt(dir) {
        Ok(())=>return Ok("host_icd"),
        Err(e)=>error_code(&e,"adapter"),
    };
    if !matches!(fault.1,"no_hardware_adapter"|"software_only"|"device_init_failed"|"process_failed"){
        return Err(fault.into());
    }
    // NVIDIA documents both GLX and headless EGL as Vulkan ICDs. Do not
    // change the global driver configuration or trust any path from a job.
    let mut tried=false;
    for (file,label) in [("libGLX_nvidia.so.0","nvidia_glx"),("libEGL_nvidia.so.0","nvidia_egl")] {
        let Some(path)=library(file) else {continue};
        tried=true;
        let manifest=json!({"file_format_version":"1.0.0","ICD":{"library_path":path,"api_version":"1.3.0"}});
        fs::write(dir.join("driver.json"),serde_json::to_vec(&manifest)?)?;
        match attempt(dir){
            Ok(())=>return Ok(label),
            Err(e)=>fault=error_code(&e,"adapter"),
        }
    }
    if !tried && !known_manifest() && fault.1=="no_hardware_adapter"{
        fault=Failure("adapter","nvidia_icd_missing")
    }
    Err(fault.into())
}

pub(super) fn failure(fault:Failure,probe:bool)->Value {
    let details=json!({"ok":false,"stage":fault.0,"code":fault.1,"facts":facts()});
    if probe {json!({"output":details})} else {
        json!({"error":fault.to_string(),"output":details})
    }
}
pub(super) fn probe(root:&Path)->Value {
    let result=super::Scratch::create(root).context("probe scratch")
        .and_then(|work|preflight(&work.0));
    match result {
        Ok(route)=>json!({"output":{"ok":true,"stage":"adapter","code":"ready","route":route,"facts":facts()}}),
        Err(e)=>failure(error_code(&e,"adapter"),true),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn classifies_without_details(){
        for (raw,expected) in [
            ("no WebGPU adapter: no adapter","no_hardware_adapter"),
            ("WebGPU found only a software rasterizer","software_only"),
            ("WGSL parse failed","shader_failed"),
            ("request_device: error","device_init_failed"),
            ("no space left on device","disk_full"),
            ("VK_ERROR_OUT_OF_DEVICE_MEMORY","out_of_memory"),
            ("Validation Error","wgpu_validation"),
            ("invalid safetensors","invalid_checkpoint"),
        ] {
            let error=classify(&format!("{raw} /private/secret:tokenvalue"),"","render",false);
            assert_eq!(error.1,expected);
            let msg=failure(error,false).to_string();
            assert!(!msg.contains("tokenvalue") && !msg.contains("/private"));
        }
        let status=classify("unknown","1 prompts encoded in 0.1s","render",false);
        assert_eq!(status,Failure("model_load","initialization_failed"));
        assert!(failure(status,true).get("error").is_none());
    }
}
