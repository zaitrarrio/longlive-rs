//! The slice of the PJRT C API (`xla/pjrt/c/pjrt_c_api.h`) the TPU backend
//! uses, loaded at run time from a plugin (`libtpu.so` on a Cloud TPU VM; any
//! PJRT plugin works, the CPU plugin is what the tests run on).
//!
//! Layouts are transcribed from openxla/xla's header at API 0.120. The C API
//! only appends: fields and function-table entries never move, a plugin
//! accepts argument structs at least as large as the ones it knows
//! (`struct_size`), so a newer header works with an older plugin for every
//! entry this file uses (the oldest of them predates API 0.40, the floor
//! [`Api::load`] checks).

use std::ffi::{CString, c_char, c_int, c_void};
use std::path::Path;
use std::ptr::{null, null_mut};
use std::sync::Arc;

#[repr(C)]
struct Opaque {
    _p: [u8; 0],
}
type PjrtError = Opaque;
type PjrtClient = Opaque;
type PjrtDevice = Opaque;
type PjrtDeviceDescription = Opaque;
type PjrtEvent = Opaque;
type PjrtBuffer = Opaque;
type PjrtLoadedExecutable = Opaque;

/// `PJRT_Buffer_Type`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(dead_code)]
pub enum ElemType {
    Invalid = 0,
    Pred = 1,
    S32 = 4,
    U32 = 8,
    F32 = 11,
    Bf16 = 13,
}

impl ElemType {
    pub fn bytes(self) -> usize {
        match self {
            ElemType::Bf16 => 2,
            ElemType::Pred => 1,
            _ => 4,
        }
    }
}

#[repr(C)]
struct ApiVersion {
    struct_size: usize,
    extension_start: *mut c_void,
    major: c_int,
    minor: c_int,
}

/// `PJRT_Api`: the header, then the function table. Every entry used here
/// sits in the first 73 slots; the rest are read as opaque pointers.
#[repr(C)]
struct RawApi {
    struct_size: usize,
    extension_start: *mut c_void,
    version: ApiVersion,
    fns: [*const c_void; 73],
}

// Indices into `RawApi::fns` (the order of `PJRT_Api`'s fields).
const ERROR_DESTROY: usize = 0;
const ERROR_MESSAGE: usize = 1;
const PLUGIN_INITIALIZE: usize = 3;
const EVENT_DESTROY: usize = 5;
const EVENT_IS_READY: usize = 6;
const EVENT_AWAIT: usize = 8;
const CLIENT_CREATE: usize = 10;
const CLIENT_DESTROY: usize = 11;
const CLIENT_PLATFORM_NAME: usize = 12;
const CLIENT_PLATFORM_VERSION: usize = 14;
const CLIENT_ADDRESSABLE_DEVICES: usize = 16;
const CLIENT_COMPILE: usize = 20;
const CLIENT_BUFFER_FROM_HOST: usize = 22;
const DEVICE_DESCRIPTION_KIND: usize = 26;
const DEVICE_GET_DESCRIPTION: usize = 29;
const LOADED_EXECUTABLE_DESTROY: usize = 50;
const LOADED_EXECUTABLE_EXECUTE: usize = 55;
const BUFFER_DESTROY: usize = 58;
const BUFFER_TO_HOST: usize = 70;

type ArgsFn = unsafe extern "C" fn(*mut c_void) -> *mut PjrtError;
type VoidFn = unsafe extern "C" fn(*mut c_void);

#[repr(C)]
struct Base {
    struct_size: usize,
    extension_start: *mut c_void,
}

macro_rules! args {
    ($name:ident { $($f:ident : $t:ty),* $(,)? }) => {
        #[repr(C)]
        struct $name {
            struct_size: usize,
            extension_start: *mut c_void,
            $($f: $t),*
        }
        impl $name {
            #[allow(clippy::too_many_arguments)]
            fn new($($f: $t),*) -> Self {
                Self { struct_size: std::mem::size_of::<Self>(), extension_start: null_mut(), $($f),* }
            }
        }
    };
}

args!(ErrorDestroyArgs { error: *mut PjrtError });
args!(ErrorMessageArgs { error: *const PjrtError, message: *const c_char, message_size: usize });
args!(EventDestroyArgs { event: *mut PjrtEvent });
args!(EventAwaitArgs { event: *mut PjrtEvent });
args!(EventIsReadyArgs { event: *mut PjrtEvent, is_ready: bool });
args!(ClientCreateArgs {
    create_options: *const c_void,
    num_options: usize,
    kv_get_callback: *const c_void,
    kv_get_user_arg: *mut c_void,
    kv_put_callback: *const c_void,
    kv_put_user_arg: *mut c_void,
    client: *mut PjrtClient,
    kv_try_get_callback: *const c_void,
    kv_try_get_user_arg: *mut c_void,
});
args!(ClientDestroyArgs { client: *mut PjrtClient });
args!(ClientStringArgs { client: *mut PjrtClient, s: *const c_char, size: usize });
args!(ClientDevicesArgs { client: *mut PjrtClient, devices: *const *mut PjrtDevice, num: usize });
args!(Program { code: *mut c_char, code_size: usize, format: *const c_char, format_size: usize });
args!(CompileArgs {
    client: *mut PjrtClient,
    program: *const Program,
    compile_options: *const c_char,
    compile_options_size: usize,
    executable: *mut PjrtLoadedExecutable,
});
args!(FromHostArgs {
    client: *mut PjrtClient,
    data: *const c_void,
    ty: ElemType,
    dims: *const i64,
    num_dims: usize,
    byte_strides: *const i64,
    num_byte_strides: usize,
    semantics: c_int,
    device: *mut PjrtDevice,
    memory: *mut c_void,
    device_layout: *mut c_void,
    done_with_host_buffer: *mut PjrtEvent,
    buffer: *mut PjrtBuffer,
});
args!(DeviceGetDescriptionArgs { device: *mut PjrtDevice, description: *mut PjrtDeviceDescription });
args!(DescriptionKindArgs { description: *mut PjrtDeviceDescription, kind: *const c_char, size: usize });
args!(ExecuteOptions {
    send_callbacks: *mut c_void,
    recv_callbacks: *mut c_void,
    num_send_ops: usize,
    num_recv_ops: usize,
    launch_id: c_int,
    non_donatable_input_indices: *const i64,
    num_non_donatable_input_indices: usize,
    context: *mut c_void,
    call_location: *const c_char,
    num_tasks: usize,
    task_ids: *mut c_int,
    incarnation_ids: *mut i64,
    multi_slice_config: *mut c_void,
    use_major_to_minor_data_layout_for_callbacks: bool,
    hlo_output_callbacks: *mut c_void,
    num_hlo_output_callbacks: usize,
    custom_options: *const c_void,
    num_custom_options: usize,
});
args!(ExecuteArgs {
    executable: *mut PjrtLoadedExecutable,
    options: *mut ExecuteOptions,
    argument_lists: *const *const *mut PjrtBuffer,
    num_devices: usize,
    num_args: usize,
    output_lists: *const *mut *mut PjrtBuffer,
    device_complete_events: *mut *mut PjrtEvent,
    execute_device: *mut PjrtDevice,
});
args!(ExecutableDestroyArgs { executable: *mut PjrtLoadedExecutable });
args!(BufferDestroyArgs { buffer: *mut PjrtBuffer });
args!(ToHostArgs {
    src: *mut PjrtBuffer,
    host_layout: *mut c_void,
    dst: *mut c_void,
    dst_size: usize,
    event: *mut PjrtEvent,
});

/// `PJRT_HostBufferSemantics_kImmutableOnlyDuringCall`: the plugin copies
/// the host data before `BufferFromHostBuffer` returns.
const IMMUTABLE_ONLY_DURING_CALL: c_int = 0;

/// The loaded plugin and its function table.
pub struct Api {
    raw: *const RawApi,
    /// Never closed: libtpu keeps threads running after its client is gone
    /// and does not survive `dlclose` (JAX never unloads it either).
    _lib: std::mem::ManuallyDrop<libloading::Library>,
    pub version: (i32, i32),
}

// SAFETY: the PJRT C API is thread-safe (every entry may be called from any
// thread); `raw` points into the plugin, which lives as long as `_lib`.
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

impl Api {
    /// `dlopen` a plugin and read its `GetPjrtApi` table.
    pub fn load(path: &Path) -> Result<Arc<Api>, String> {
        // SAFETY: loading a shared library runs its initialisers; a PJRT
        // plugin's are its own business, as in every PJRT host.
        let lib = unsafe { libloading::Library::new(path) }.map_err(|e| e.to_string())?;
        // SAFETY: `GetPjrtApi` is `const PJRT_Api* GetPjrtApi(void)`.
        let raw = unsafe {
            let get: libloading::Symbol<unsafe extern "C" fn() -> *const RawApi> = lib
                .get(b"GetPjrtApi\0")
                .map_err(|e| format!("{}: no GetPjrtApi ({e})", path.display()))?;
            get()
        };
        if raw.is_null() {
            return Err(format!("{}: GetPjrtApi returned null", path.display()));
        }
        // SAFETY: `raw` is the plugin's static table.
        let version = unsafe { ((*raw).version.major, (*raw).version.minor) };
        if version.0 != 0 || version.1 < 40 {
            return Err(format!(
                "{}: PJRT C API {}.{}; this build needs 0.40 or newer within major 0",
                path.display(),
                version.0,
                version.1
            ));
        }
        let api = Api {
            raw,
            _lib: std::mem::ManuallyDrop::new(lib),
            version,
        };
        let init = api.f(PLUGIN_INITIALIZE);
        if !init.is_null() {
            let mut a = Base {
                struct_size: std::mem::size_of::<Base>(),
                extension_start: null_mut(),
            };
            api.call(PLUGIN_INITIALIZE, &mut a as *mut _ as *mut c_void)?;
        }
        Ok(Arc::new(api))
    }

    fn f(&self, i: usize) -> *const c_void {
        // SAFETY: `i` < 73 and the table is at least that long (API ≥ 0.40).
        unsafe { (*self.raw).fns[i] }
    }

    /// Call entry `i` with an argument struct; a returned error becomes its message.
    fn call(&self, i: usize, args: *mut c_void) -> Result<(), String> {
        let f = self.f(i);
        assert!(!f.is_null(), "PJRT plugin lacks entry {i}");
        // SAFETY: every entry called through here is `PJRT_Error* (Args*)`
        // and `args` points to that entry's argument struct.
        let err = unsafe { std::mem::transmute::<*const c_void, ArgsFn>(f)(args) };
        if err.is_null() {
            Ok(())
        } else {
            Err(self.take_error(err))
        }
    }

    fn take_error(&self, err: *mut PjrtError) -> String {
        let mut m = ErrorMessageArgs::new(err, null(), 0);
        // SAFETY: `PJRT_Error_Message` and `PJRT_Error_Destroy` return void
        // and take their argument structs; the message lives until destroy.
        unsafe {
            std::mem::transmute::<*const c_void, VoidFn>(self.f(ERROR_MESSAGE))(
                &mut m as *mut _ as *mut c_void,
            );
            let msg = if m.message.is_null() {
                "unknown PJRT error".to_string()
            } else {
                String::from_utf8_lossy(std::slice::from_raw_parts(
                    m.message as *const u8,
                    m.message_size,
                ))
                .into_owned()
            };
            let mut d = ErrorDestroyArgs::new(err);
            std::mem::transmute::<*const c_void, VoidFn>(self.f(ERROR_DESTROY))(
                &mut d as *mut _ as *mut c_void,
            );
            msg
        }
    }

    fn event_await(&self, ev: *mut PjrtEvent) -> Result<(), String> {
        let mut a = EventAwaitArgs::new(ev);
        let r = self.call(EVENT_AWAIT, &mut a as *mut _ as *mut c_void);
        self.event_destroy(ev);
        r
    }

    fn event_destroy(&self, ev: *mut PjrtEvent) {
        let mut a = EventDestroyArgs::new(ev);
        // Destroying an event cannot fail in any plugin; ignore the result.
        let _ = self.call(EVENT_DESTROY, &mut a as *mut _ as *mut c_void);
    }
}

/// A `PJRT_Event` this side owns.
pub struct Event {
    api: Arc<Api>,
    ev: *mut PjrtEvent,
    _owner: Arc<ClientRaw>,
}
// SAFETY: events may be awaited and destroyed from any thread.
unsafe impl Send for Event {}
unsafe impl Sync for Event {}

impl Event {
    pub fn is_ready(&self) -> bool {
        let mut a = EventIsReadyArgs::new(self.ev, false);
        self.api
            .call(EVENT_IS_READY, &mut a as *mut _ as *mut c_void)
            .map(|_| a.is_ready)
            .unwrap_or(true)
    }
    pub fn wait(self) -> Result<(), String> {
        let this = std::mem::ManuallyDrop::new(self);
        // SAFETY: `this` is never dropped, so each field is moved out once.
        let (api, owner) = unsafe { (std::ptr::read(&this.api), std::ptr::read(&this._owner)) };
        let r = api.event_await(this.ev);
        drop(owner);
        r
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        self.api.event_destroy(self.ev);
    }
}

/// A device array (`PJRT_Buffer`), destroyed on drop. PJRT keeps the memory
/// alive while queued work still reads it.
pub struct Buffer {
    api: Arc<Api>,
    raw: *mut PjrtBuffer,
    _owner: Arc<ClientRaw>,
}
// SAFETY: PJRT buffers are thread-safe handles.
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Drop for Buffer {
    fn drop(&mut self) {
        let mut a = BufferDestroyArgs::new(self.raw);
        let _ = self
            .api
            .call(BUFFER_DESTROY, &mut a as *mut _ as *mut c_void);
    }
}

impl Buffer {
    /// Blocking copy of the whole array into `dst` (exactly its byte size).
    pub fn to_host(&self, dst: &mut [u8]) -> Result<(), String> {
        let mut a = ToHostArgs::new(
            self.raw,
            null_mut(),
            dst.as_mut_ptr() as *mut c_void,
            dst.len(),
            null_mut(),
        );
        self.api
            .call(BUFFER_TO_HOST, &mut a as *mut _ as *mut c_void)?;
        if a.event.is_null() {
            Ok(())
        } else {
            self.api.event_await(a.event)
        }
    }
}

/// A compiled program (`PJRT_LoadedExecutable`).
pub struct Executable {
    api: Arc<Api>,
    raw: *mut PjrtLoadedExecutable,
    pub outputs: usize,
    _owner: Arc<ClientRaw>,
}
// SAFETY: loaded executables may be executed from any thread.
unsafe impl Send for Executable {}
unsafe impl Sync for Executable {}

impl Drop for Executable {
    fn drop(&mut self) {
        let mut a = ExecutableDestroyArgs::new(self.raw);
        let _ = self
            .api
            .call(LOADED_EXECUTABLE_DESTROY, &mut a as *mut _ as *mut c_void);
    }
}

/// The `PJRT_Client` itself, destroyed when the last of the client and the
/// buffers, executables and events made from it is gone (those hold an
/// `Arc` of it), so nothing outlives the client it belongs to.
pub struct ClientRaw {
    api: Arc<Api>,
    raw: *mut PjrtClient,
}
// SAFETY: the client is thread-safe by the C API's contract.
unsafe impl Send for ClientRaw {}
unsafe impl Sync for ClientRaw {}

/// A PJRT client on its first addressable device.
pub struct Client {
    api: Arc<Api>,
    raw: *mut PjrtClient,
    owner: Arc<ClientRaw>,
    device: *mut PjrtDevice,
    pub devices: usize,
}
// SAFETY: the client is thread-safe by the C API's contract.
unsafe impl Send for Client {}
unsafe impl Sync for Client {}

impl Drop for ClientRaw {
    fn drop(&mut self) {
        let mut a = ClientDestroyArgs::new(self.raw);
        let _ = self
            .api
            .call(CLIENT_DESTROY, &mut a as *mut _ as *mut c_void);
    }
}

/// `CompileOptionsProto { executable_build_options { num_replicas: 1,
/// num_partitions: 1 } }`, protobuf-encoded by hand (fields 3 / 4 / 5).
const COMPILE_OPTIONS: [u8; 6] = [0x1a, 0x04, 0x20, 0x01, 0x28, 0x01];

impl Client {
    pub fn new(api: Arc<Api>) -> Result<Client, String> {
        let mut a = ClientCreateArgs::new(
            null(),
            0,
            null(),
            null_mut(),
            null(),
            null_mut(),
            null_mut(),
            null(),
            null_mut(),
        );
        api.call(CLIENT_CREATE, &mut a as *mut _ as *mut c_void)?;
        let raw = a.client;
        let mut d = ClientDevicesArgs::new(raw, null(), 0);
        let r = api.call(CLIENT_ADDRESSABLE_DEVICES, &mut d as *mut _ as *mut c_void);
        let owner = Arc::new(ClientRaw {
            api: api.clone(),
            raw,
        });
        let mut client = Client {
            api: api.clone(),
            raw,
            owner,
            device: null_mut(),
            devices: 0,
        };
        r?;
        if d.num == 0 {
            return Err("the PJRT plugin has no addressable device".into());
        }
        // SAFETY: the plugin returned `num` device pointers.
        client.device = unsafe { *d.devices };
        client.devices = d.num;
        Ok(client)
    }

    fn string(&self, entry: usize) -> String {
        let mut a = ClientStringArgs::new(self.raw, null(), 0);
        match self.api.call(entry, &mut a as *mut _ as *mut c_void) {
            // SAFETY: the plugin owns the string for the client's lifetime.
            Ok(()) if !a.s.is_null() => unsafe {
                String::from_utf8_lossy(std::slice::from_raw_parts(a.s as *const u8, a.size))
                    .into_owned()
            },
            _ => String::new(),
        }
    }

    pub fn platform_name(&self) -> String {
        self.string(CLIENT_PLATFORM_NAME)
    }
    pub fn platform_version(&self) -> String {
        self.string(CLIENT_PLATFORM_VERSION)
    }

    /// The first device's kind ("TPU v5 lite", "cpu", …).
    pub fn device_kind(&self) -> String {
        let mut g = DeviceGetDescriptionArgs::new(self.device, null_mut());
        if self
            .api
            .call(DEVICE_GET_DESCRIPTION, &mut g as *mut _ as *mut c_void)
            .is_err()
        {
            return String::new();
        }
        let mut k = DescriptionKindArgs::new(g.description, null(), 0);
        match self
            .api
            .call(DEVICE_DESCRIPTION_KIND, &mut k as *mut _ as *mut c_void)
        {
            // SAFETY: the description owns the string.
            Ok(()) if !k.kind.is_null() => unsafe {
                String::from_utf8_lossy(std::slice::from_raw_parts(k.kind as *const u8, k.size))
                    .into_owned()
            },
            _ => String::new(),
        }
    }

    /// Compile a StableHLO module given as MLIR text.
    pub fn compile(&self, mlir: &str, outputs: usize) -> Result<Executable, String> {
        let code = CString::new(mlir).map_err(|e| e.to_string())?;
        let fmt = b"mlir";
        let prog = Program::new(
            code.as_ptr() as *mut c_char,
            mlir.len(),
            fmt.as_ptr() as *const c_char,
            fmt.len(),
        );
        let mut a = CompileArgs::new(
            self.raw,
            &prog,
            COMPILE_OPTIONS.as_ptr() as *const c_char,
            COMPILE_OPTIONS.len(),
            null_mut(),
        );
        self.api
            .call(CLIENT_COMPILE, &mut a as *mut _ as *mut c_void)?;
        Ok(Executable {
            api: self.api.clone(),
            raw: a.executable,
            outputs,
            _owner: self.owner.clone(),
        })
    }

    /// Copy host bytes into a new device array of `dims`.
    pub fn upload(&self, bytes: &[u8], ty: ElemType, dims: &[i64]) -> Result<Buffer, String> {
        let n: i64 = dims.iter().product();
        assert_eq!(bytes.len(), n as usize * ty.bytes(), "upload size");
        // A zero-length upload still needs a valid pointer.
        let dummy = [0u8; 4];
        let data = if bytes.is_empty() {
            dummy.as_ptr()
        } else {
            bytes.as_ptr()
        };
        let mut a = FromHostArgs::new(
            self.raw,
            data as *const c_void,
            ty,
            dims.as_ptr(),
            dims.len(),
            null(),
            0,
            IMMUTABLE_ONLY_DURING_CALL,
            self.device,
            null_mut(),
            null_mut(),
            null_mut(),
            null_mut(),
        );
        self.api
            .call(CLIENT_BUFFER_FROM_HOST, &mut a as *mut _ as *mut c_void)?;
        if !a.done_with_host_buffer.is_null() {
            // The data may not be touched until this fires: wait for it, so
            // the caller's slice is free when `upload` returns.
            self.api.event_await(a.done_with_host_buffer)?;
        }
        Ok(Buffer {
            api: self.api.clone(),
            raw: a.buffer,
            _owner: self.owner.clone(),
        })
    }

    /// Run `exe` on the device. Arguments listed in `donated` are given to
    /// the program (their aliased outputs reuse the memory); the caller must
    /// drop those buffers unused afterwards. Returns the outputs and the
    /// device-complete event.
    pub fn execute(
        &self,
        exe: &Executable,
        args: &[&Buffer],
    ) -> Result<(Vec<Buffer>, Option<Event>), String> {
        let raw_args: Vec<*mut PjrtBuffer> = args.iter().map(|b| b.raw).collect();
        let arg_list: *const *mut PjrtBuffer = raw_args.as_ptr();
        let mut outs: Vec<*mut PjrtBuffer> = vec![null_mut(); exe.outputs];
        let out_list: *mut *mut PjrtBuffer = outs.as_mut_ptr();
        let mut done: *mut PjrtEvent = null_mut();
        let mut opts = ExecuteOptions::new(
            null_mut(),
            null_mut(),
            0,
            0,
            0,
            null(),
            0,
            null_mut(),
            null(),
            0,
            null_mut(),
            null_mut(),
            null_mut(),
            false,
            null_mut(),
            0,
            null(),
            0,
        );
        let mut a = ExecuteArgs::new(
            exe.raw,
            &mut opts,
            &arg_list,
            1,
            raw_args.len(),
            &out_list,
            &mut done,
            null_mut(),
        );
        self.api
            .call(LOADED_EXECUTABLE_EXECUTE, &mut a as *mut _ as *mut c_void)?;
        let bufs = outs
            .into_iter()
            .map(|raw| Buffer {
                api: self.api.clone(),
                raw,
                _owner: self.owner.clone(),
            })
            .collect();
        let ev = (!done.is_null()).then(|| Event {
            api: self.api.clone(),
            ev: done,
            _owner: self.owner.clone(),
        });
        Ok((bufs, ev))
    }
}
