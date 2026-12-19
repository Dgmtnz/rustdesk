// Runtime dlopen loader for libpyrowave-shared, avoiding any link-time Vulkan or PyroWave dependency.

#![allow(non_camel_case_types, dead_code)]

use hbb_common::{libloading::Library, log};
use std::ffi::{OsStr, OsString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::Path;
use std::sync::OnceLock;

pub const PYROWAVE_API_VERSION_MAJOR: u32 = 1;
pub const PYROWAVE_MAX_FRAME_CONTEXTS: usize = 2;

pub type pyrowave_result = i32;
pub const PYROWAVE_SUCCESS: pyrowave_result = 0;
pub const PYROWAVE_TIMEOUT: pyrowave_result = 1;
pub const PYROWAVE_ERROR_GENERIC: pyrowave_result = -1;
pub const PYROWAVE_ERROR_INVALID_ARGUMENT: pyrowave_result = -2;
pub const PYROWAVE_ERROR_OUT_OF_HOST_MEMORY: pyrowave_result = -3;
pub const PYROWAVE_ERROR_OUT_OF_DEVICE_MEMORY: pyrowave_result = -4;
pub const PYROWAVE_ERROR_NO_VULKAN: pyrowave_result = -5;
pub const PYROWAVE_ERROR_NOT_IMPLEMENTED: pyrowave_result = -6;
pub const PYROWAVE_ERROR_UNSUPPORTED_EXTERNAL_HANDLE: pyrowave_result = -7;
pub const PYROWAVE_ERROR_FAILED_EXTERNAL_HANDLE: pyrowave_result = -8;

pub type pyrowave_chroma_subsampling = u32;
pub const PYROWAVE_CHROMA_SUBSAMPLING_420: pyrowave_chroma_subsampling = 0;
pub const PYROWAVE_CHROMA_SUBSAMPLING_444: pyrowave_chroma_subsampling = 1;

pub type pyrowave_cpu_buffer_format = u32;
pub const PYROWAVE_CPU_BUFFER_FORMAT_NV12: pyrowave_cpu_buffer_format = 0;
pub const PYROWAVE_CPU_BUFFER_FORMAT_YUV420P: pyrowave_cpu_buffer_format = 1;
pub const PYROWAVE_CPU_BUFFER_FORMAT_YUV444P: pyrowave_cpu_buffer_format = 2;
pub const PYROWAVE_CPU_BUFFER_FORMAT_YUV420P10: pyrowave_cpu_buffer_format = 3;
pub const PYROWAVE_CPU_BUFFER_FORMAT_YUV444P10: pyrowave_cpu_buffer_format = 4;
pub const PYROWAVE_CPU_BUFFER_FORMAT_YUV420P16: pyrowave_cpu_buffer_format = 5;
pub const PYROWAVE_CPU_BUFFER_FORMAT_YUV444P16: pyrowave_cpu_buffer_format = 6;

// Opaque PyroWave handles.
#[repr(C)]
pub struct pyrowave_encoder_opaque {
    _private: [u8; 0],
}
#[repr(C)]
pub struct pyrowave_decoder_opaque {
    _private: [u8; 0],
}
#[repr(C)]
pub struct pyrowave_device_opaque {
    _private: [u8; 0],
}
#[repr(C)]
pub struct pyrowave_sync_object_opaque {
    _private: [u8; 0],
}
#[repr(C)]
pub struct pyrowave_image_opaque {
    _private: [u8; 0],
}

pub type pyrowave_encoder = *mut pyrowave_encoder_opaque;
pub type pyrowave_decoder = *mut pyrowave_decoder_opaque;
pub type pyrowave_device = *mut pyrowave_device_opaque;
pub type pyrowave_sync_object = *mut pyrowave_sync_object_opaque;
pub type pyrowave_image = *mut pyrowave_image_opaque;
pub type pyrowave_os_handle = usize;

pub type pyrowave_message_cb =
    Option<unsafe extern "C" fn(userdata: *mut c_void, msg: *const c_char)>;

// Vulkan ABI types used by pyrowave.h.
// Dispatchable handles are pointer-sized; non-dispatchable handles are always 64-bit.
pub type VkInstance = *mut c_void;
pub type VkPhysicalDevice = *mut c_void;
pub type VkDevice = *mut c_void;
pub type VkImage = u64;
pub type VkSemaphore = u64;
pub type VkDeviceSize = u64;
pub type VkStructureType = i32;
pub type VkFormat = i32;
pub type VkImageCreateFlags = u32;
pub type VkImageType = i32;
pub type VkSampleCountFlagBits = u32;
pub type VkImageTiling = i32;
pub type VkImageUsageFlags = u32;
pub type VkSharingMode = i32;
pub type VkImageAspectFlagBits = u32;
pub type VkImageUsageFlagBits = u32;
pub type VkComponentSwizzle = i32;
pub type VkImageLayout = i32;
pub type VkQueueFlagBits = u32;
pub type VkExternalSemaphoreHandleTypeFlagBits = u32;
pub type VkSemaphoreType = i32;
pub type VkSemaphoreImportFlags = u32;
pub type VkExternalMemoryHandleTypeFlagBits = u32;
pub type VkColorSpaceKHR = i32;
pub type VkSamplerYcbcrRange = i32;

pub const VK_QUEUE_GRAPHICS_BIT: VkQueueFlagBits = 0x0000_0001;
pub const VK_QUEUE_COMPUTE_BIT: VkQueueFlagBits = 0x0000_0002;

pub const VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO: VkStructureType = 14;
pub const VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT: VkStructureType =
    1_000_158_004;
pub const VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO: VkStructureType = 1_000_147_000;

pub const VK_IMAGE_TYPE_2D: VkImageType = 1;
pub const VK_SAMPLE_COUNT_1_BIT: VkSampleCountFlagBits = 0x0000_0001;
pub const VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT: VkImageTiling = 1_000_158_000;
pub const VK_IMAGE_USAGE_SAMPLED_BIT: VkImageUsageFlagBits = 0x0000_0004;
pub const VK_SHARING_MODE_EXCLUSIVE: VkSharingMode = 0;
pub const VK_IMAGE_LAYOUT_UNDEFINED: VkImageLayout = 0;
pub const VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT: VkImageCreateFlags = 0x0000_0008;
pub const VK_IMAGE_ASPECT_COLOR_BIT: VkImageAspectFlagBits = 0x0000_0001;
pub const VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT: VkExternalMemoryHandleTypeFlagBits =
    0x0000_0200;
pub const VK_QUEUE_FAMILY_EXTERNAL: u32 = !1u32;

pub const VK_FORMAT_R8_UNORM: VkFormat = 9;
pub const VK_FORMAT_R8G8_UNORM: VkFormat = 16;
pub const VK_FORMAT_R8G8B8A8_UNORM: VkFormat = 37;
pub const VK_FORMAT_B8G8R8A8_UNORM: VkFormat = 44;
pub const VK_FORMAT_G8_B8R8_2PLANE_420_UNORM: VkFormat = 1_000_156_003;

pub const VK_COLOR_SPACE_SRGB_NONLINEAR_KHR: VkColorSpaceKHR = 0;
pub const VK_SAMPLER_YCBCR_RANGE_ITU_FULL: VkSamplerYcbcrRange = 0;
pub const VK_SAMPLER_YCBCR_RANGE_ITU_NARROW: VkSamplerYcbcrRange = 1;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct VkOffset2D {
    pub x: i32,
    pub y: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct VkExtent2D {
    pub width: u32,
    pub height: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct VkExtent3D {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct VkRect2D {
    pub offset: VkOffset2D,
    pub extent: VkExtent2D,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct VkSubresourceLayout {
    pub offset: VkDeviceSize,
    pub size: VkDeviceSize,
    pub row_pitch: VkDeviceSize,
    pub array_pitch: VkDeviceSize,
    pub depth_pitch: VkDeviceSize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkImageCreateInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub flags: VkImageCreateFlags,
    pub image_type: VkImageType,
    pub format: VkFormat,
    pub extent: VkExtent3D,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: VkSampleCountFlagBits,
    pub tiling: VkImageTiling,
    pub usage: VkImageUsageFlags,
    pub sharing_mode: VkSharingMode,
    pub queue_family_index_count: u32,
    pub p_queue_family_indices: *const u32,
    pub initial_layout: VkImageLayout,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkImageDrmFormatModifierExplicitCreateInfoEXT {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub drm_format_modifier: u64,
    pub drm_format_modifier_plane_count: u32,
    pub p_plane_layouts: *const VkSubresourceLayout,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkImageFormatListCreateInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub view_format_count: u32,
    pub p_view_formats: *const VkFormat,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct pyrowave_sync_object_create_info {
    pub device: pyrowave_device,
    pub external_handle: pyrowave_os_handle,
    pub handle_type: VkExternalSemaphoreHandleTypeFlagBits,
    pub semaphore_type: VkSemaphoreType,
    pub import_flags: VkSemaphoreImportFlags,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct pyrowave_image_view {
    pub image: VkImage,
    pub width: u32,
    pub height: u32,
    pub image_format: VkFormat,
    pub view_format: VkFormat,
    pub mip_level: u32,
    pub layer: u32,
    pub aspect: VkImageAspectFlagBits,
    pub swizzle: VkComponentSwizzle,
    pub layout: VkImageLayout,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct pyrowave_image_create_info {
    pub device: pyrowave_device,
    pub external_handle: pyrowave_os_handle,
    pub handle_type: VkExternalMemoryHandleTypeFlagBits,
    pub image_create_info: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct pyrowave_encoder_create_info {
    pub device: pyrowave_device,
    pub width: c_int,
    pub height: c_int,
    pub chroma: pyrowave_chroma_subsampling,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct pyrowave_packet {
    pub offset: usize,
    pub size: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct pyrowave_sync_point {
    pub semaphore: VkSemaphore,
    pub value: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct pyrowave_gpu_external_reference {
    pub image: pyrowave_image,
    pub queue_family_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct pyrowave_gpu_buffers {
    pub planes: [pyrowave_image_view; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct pyrowave_gpu_sync_operation {
    pub images: *const pyrowave_gpu_external_reference,
    pub num_images: usize,
    pub sync: pyrowave_sync_point,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct pyrowave_cpu_buffer {
    pub data: [*mut c_void; 3],
    pub row_stride_in_bytes: [usize; 3],
    pub plane_size_in_bytes: [usize; 3],
    pub width: c_int,
    pub height: c_int,
    pub format: pyrowave_cpu_buffer_format,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct pyrowave_rate_control {
    pub maximum_bitstream_size: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct pyrowave_scaled_encode_info {
    pub view: pyrowave_image_view,
    pub input_color_space: VkColorSpaceKHR,
    pub output_color_space: VkColorSpaceKHR,
    pub intermediate_plane_format: VkFormat,
    pub ycbcr_chroma_midpoint: f32,
    pub force_linear_filtering: bool,
    pub skip_dither: bool,
    pub crop_rect: *const VkRect2D,
    pub ycbcr_range: VkSamplerYcbcrRange,
    pub ycbcr_range_bit_depth: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct pyrowave_decoder_create_info {
    pub device: pyrowave_device,
    pub width: c_int,
    pub height: c_int,
    pub chroma: pyrowave_chroma_subsampling,
    pub fragment_path: bool,
}

// Resolved C entry point typedefs.
pub type FnGetApiVersion = unsafe extern "C" fn(*mut u32, *mut u32, *mut u32);
pub type FnCreateDefaultDevice = unsafe extern "C" fn(*mut pyrowave_device) -> pyrowave_result;
pub type FnDeviceDestroy = unsafe extern "C" fn(pyrowave_device);
pub type FnDeviceReportPerformanceStats =
    unsafe extern "C" fn(pyrowave_device, pyrowave_message_cb, *mut c_void, bool);
pub type FnDeviceSetQueueType =
    unsafe extern "C" fn(pyrowave_device, VkQueueFlagBits) -> pyrowave_result;
pub type FnDeviceConfirmInteropSupport = unsafe extern "C" fn(pyrowave_device) -> bool;
pub type FnDeviceGetVkDeviceHandles = unsafe extern "C" fn(
    pyrowave_device,
    *mut VkInstance,
    *mut VkPhysicalDevice,
    *mut VkDevice,
);

pub type FnImageCreate =
    unsafe extern "C" fn(*const pyrowave_image_create_info, *mut pyrowave_image) -> pyrowave_result;
pub type FnImageGetImageView = unsafe extern "C" fn(
    pyrowave_image,
    VkImageAspectFlagBits,
    VkImageUsageFlagBits,
    *mut pyrowave_image_view,
) -> pyrowave_result;
pub type FnImageDestroy = unsafe extern "C" fn(pyrowave_image);

pub type FnSyncObjectCreate = unsafe extern "C" fn(
    *const pyrowave_sync_object_create_info,
    *mut pyrowave_sync_object,
) -> pyrowave_result;
pub type FnSyncObjectGetSemaphore = unsafe extern "C" fn(pyrowave_sync_object) -> VkSemaphore;
pub type FnSyncObjectDestroy = unsafe extern "C" fn(pyrowave_sync_object);

pub type FnEncoderCreate = unsafe extern "C" fn(
    *const pyrowave_encoder_create_info,
    *mut pyrowave_encoder,
) -> pyrowave_result;
pub type FnEncoderEncodeCpu = unsafe extern "C" fn(
    pyrowave_encoder,
    *const pyrowave_cpu_buffer,
    *const pyrowave_rate_control,
) -> pyrowave_result;
pub type FnEncoderEncodeGpuScaled = unsafe extern "C" fn(
    pyrowave_encoder,
    *const pyrowave_gpu_sync_operation,
    *const pyrowave_gpu_sync_operation,
    *const pyrowave_scaled_encode_info,
    *const pyrowave_rate_control,
) -> pyrowave_result;
pub type FnEncoderComputeNumPackets =
    unsafe extern "C" fn(pyrowave_encoder, usize, *mut usize) -> pyrowave_result;
pub type FnEncoderPacketize = unsafe extern "C" fn(
    pyrowave_encoder,
    *mut pyrowave_packet,
    usize,
    *mut usize,
    *mut c_void,
    usize,
) -> pyrowave_result;
pub type FnEncoderDestroy = unsafe extern "C" fn(pyrowave_encoder);

pub type FnDecoderDevicePrefersFragmentPath = unsafe extern "C" fn(pyrowave_device) -> bool;
pub type FnDecoderCreate = unsafe extern "C" fn(
    *const pyrowave_decoder_create_info,
    *mut pyrowave_decoder,
) -> pyrowave_result;
pub type FnDecoderClear = unsafe extern "C" fn(pyrowave_decoder);
pub type FnDecoderPushPacket =
    unsafe extern "C" fn(pyrowave_decoder, *const c_void, usize) -> pyrowave_result;
pub type FnDecoderDecodeIsReady = unsafe extern "C" fn(pyrowave_decoder, bool) -> bool;
pub type FnDecoderDecodeIsReadyWithSideband =
    unsafe extern "C" fn(pyrowave_decoder, bool, c_int, f32, *const u32, usize) -> bool;
pub type FnDecoderDecodeCpuBufferSynchronous =
    unsafe extern "C" fn(pyrowave_decoder, *const pyrowave_cpu_buffer) -> pyrowave_result;
pub type FnDecoderDecodeCpuBufferAsync =
    unsafe extern "C" fn(pyrowave_decoder, *const pyrowave_cpu_buffer, c_int) -> pyrowave_result;
pub type FnDecoderDecodeCpuBufferComplete =
    unsafe extern "C" fn(pyrowave_decoder, *const pyrowave_cpu_buffer, c_int) -> pyrowave_result;
pub type FnDecoderDestroy = unsafe extern "C" fn(pyrowave_decoder);

/// The dlopen'd libpyrowave-shared handle; `_lib` is kept alive for the process lifetime so
/// all resolved function pointers remain valid.
pub struct PyroWaveLib {
    _lib: Library,
    pub version: (u32, u32, u32),
    pub get_api_version: FnGetApiVersion,
    pub create_default_device: FnCreateDefaultDevice,
    pub device_destroy: FnDeviceDestroy,
    pub device_report_performance_stats: FnDeviceReportPerformanceStats,
    pub device_set_queue_type: FnDeviceSetQueueType,
    pub device_confirm_interop_support: FnDeviceConfirmInteropSupport,
    pub device_get_vk_device_handles: FnDeviceGetVkDeviceHandles,
    pub image_create: FnImageCreate,
    pub image_get_image_view: FnImageGetImageView,
    pub image_destroy: FnImageDestroy,
    pub sync_object_create: FnSyncObjectCreate,
    pub sync_object_get_semaphore: FnSyncObjectGetSemaphore,
    pub sync_object_destroy: FnSyncObjectDestroy,
    pub encoder_create: FnEncoderCreate,
    pub encoder_encode_cpu: FnEncoderEncodeCpu,
    pub encoder_encode_gpu_scaled: FnEncoderEncodeGpuScaled,
    pub encoder_compute_num_packets: FnEncoderComputeNumPackets,
    pub encoder_packetize: FnEncoderPacketize,
    pub encoder_destroy: FnEncoderDestroy,
    pub decoder_device_prefers_fragment_path: FnDecoderDevicePrefersFragmentPath,
    pub decoder_create: FnDecoderCreate,
    pub decoder_clear: FnDecoderClear,
    pub decoder_push_packet: FnDecoderPushPacket,
    pub decoder_decode_is_ready: FnDecoderDecodeIsReady,
    pub decoder_decode_is_ready_with_sideband: FnDecoderDecodeIsReadyWithSideband,
    pub decoder_decode_cpu_buffer_synchronous: FnDecoderDecodeCpuBufferSynchronous,
    pub decoder_decode_cpu_buffer_async: FnDecoderDecodeCpuBufferAsync,
    pub decoder_decode_cpu_buffer_complete: FnDecoderDecodeCpuBufferComplete,
    pub decoder_destroy: FnDecoderDestroy,
}

// SAFETY: Resolved function pointers are stateless C symbols and Library is never moved out.
unsafe impl Send for PyroWaveLib {}
unsafe impl Sync for PyroWaveLib {}

fn platform_lib_names() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        &["libpyrowave-shared-1.dll", "pyrowave-shared-1.dll"]
    }
    #[cfg(target_os = "macos")]
    {
        &["libpyrowave-shared.1.dylib", "libpyrowave-shared.dylib"]
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        &["libpyrowave-shared.so.1", "libpyrowave-shared.so"]
    }
}

unsafe fn load_sym<T: Copy>(lib: &Library, name: &[u8]) -> Result<T, String> {
    lib.get::<T>(name)
        .map(|s| *s)
        .map_err(|e| format!("missing symbol {}: {e}", String::from_utf8_lossy(name)))
}

fn load_from_os_str(name: &OsStr) -> Result<PyroWaveLib, String> {
    unsafe {
        let lib = Library::new(name)
            .map_err(|e| format!("dlopen({}) failed: {e}", name.to_string_lossy()))?;

        let get_api_version: FnGetApiVersion = load_sym(&lib, b"pyrowave_get_api_version")?;
        let (mut major, mut minor, mut patch) = (0u32, 0u32, 0u32);
        get_api_version(&mut major, &mut minor, &mut patch);
        if major != PYROWAVE_API_VERSION_MAJOR {
            return Err(format!(
                "libpyrowave API major mismatch: got v{major}.{minor}.{patch}, expected major {PYROWAVE_API_VERSION_MAJOR}"
            ));
        }

        Ok(PyroWaveLib {
            version: (major, minor, patch),
            get_api_version,
            create_default_device: load_sym(&lib, b"pyrowave_create_default_device")?,
            device_destroy: load_sym(&lib, b"pyrowave_device_destroy")?,
            device_report_performance_stats: load_sym(
                &lib,
                b"pyrowave_device_report_performance_stats",
            )?,
            device_set_queue_type: load_sym(&lib, b"pyrowave_device_set_queue_type")?,
            device_confirm_interop_support: load_sym(
                &lib,
                b"pyrowave_device_confirm_interop_support",
            )?,
            device_get_vk_device_handles: load_sym(
                &lib,
                b"pyrowave_device_get_vk_device_handles",
            )?,
            image_create: load_sym(&lib, b"pyrowave_image_create")?,
            image_get_image_view: load_sym(&lib, b"pyrowave_image_get_image_view")?,
            image_destroy: load_sym(&lib, b"pyrowave_image_destroy")?,
            sync_object_create: load_sym(&lib, b"pyrowave_sync_object_create")?,
            sync_object_get_semaphore: load_sym(&lib, b"pyrowave_sync_object_get_semaphore")?,
            sync_object_destroy: load_sym(&lib, b"pyrowave_sync_object_destroy")?,
            encoder_create: load_sym(&lib, b"pyrowave_encoder_create")?,
            encoder_encode_cpu: load_sym(&lib, b"pyrowave_encoder_encode_cpu")?,
            encoder_encode_gpu_scaled: load_sym(&lib, b"pyrowave_encoder_encode_gpu_scaled")?,
            encoder_compute_num_packets: load_sym(&lib, b"pyrowave_encoder_compute_num_packets")?,
            encoder_packetize: load_sym(&lib, b"pyrowave_encoder_packetize")?,
            encoder_destroy: load_sym(&lib, b"pyrowave_encoder_destroy")?,
            decoder_device_prefers_fragment_path: load_sym(
                &lib,
                b"pyrowave_decoder_device_prefers_fragment_path",
            )?,
            decoder_create: load_sym(&lib, b"pyrowave_decoder_create")?,
            decoder_clear: load_sym(&lib, b"pyrowave_decoder_clear")?,
            decoder_push_packet: load_sym(&lib, b"pyrowave_decoder_push_packet")?,
            decoder_decode_is_ready: load_sym(&lib, b"pyrowave_decoder_decode_is_ready")?,
            decoder_decode_is_ready_with_sideband: load_sym(
                &lib,
                b"pyrowave_decoder_decode_is_ready_with_sideband",
            )?,
            decoder_decode_cpu_buffer_synchronous: load_sym(
                &lib,
                b"pyrowave_decoder_decode_cpu_buffer_synchronous",
            )?,
            decoder_decode_cpu_buffer_async: load_sym(
                &lib,
                b"pyrowave_decoder_decode_cpu_buffer_async",
            )?,
            decoder_decode_cpu_buffer_complete: load_sym(
                &lib,
                b"pyrowave_decoder_decode_cpu_buffer_complete",
            )?,
            decoder_destroy: load_sym(&lib, b"pyrowave_decoder_destroy")?,
            _lib: lib,
        })
    }
}

/// Load `libpyrowave-shared` from an explicit filesystem path.
pub fn load_from_path(path: &Path) -> Result<PyroWaveLib, String> {
    load_from_os_str(path.as_os_str())
}

fn load_candidates() -> Option<PyroWaveLib> {
    let mut candidates: Vec<OsString> = Vec::new();

    if let Some(env_path) = std::env::var_os("RUSTDESK_PYROWAVE_LIB") {
        if !env_path.is_empty() {
            candidates.push(env_path);
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for name in platform_lib_names() {
                candidates.push(dir.join(name).into_os_string());
            }
        }
    }

    for name in platform_lib_names() {
        candidates.push(OsString::from(name));
    }

    let mut errs = Vec::new();
    for candidate in &candidates {
        match load_from_os_str(candidate) {
            Ok(lib) => {
                let (major, minor, patch) = lib.version;
                log::info!(
                    "libpyrowave loaded: {} (v{major}.{minor}.{patch})",
                    candidate.to_string_lossy()
                );
                return Some(lib);
            }
            Err(e) => errs.push(e),
        }
    }

    log::info!("libpyrowave not available: {}", errs.join("; "));
    None
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PyroWaveCaps {
    pub encode: bool,
    pub decode: bool,
}

static PYROWAVE_LIB: OnceLock<Option<PyroWaveLib>> = OnceLock::new();
static PYROWAVE_CAPS: OnceLock<PyroWaveCaps> = OnceLock::new();

/// Returns the loaded PyroWave shared library, or `None` if unavailable or incompatible.
pub fn load() -> Option<&'static PyroWaveLib> {
    PYROWAVE_LIB.get_or_init(load_candidates).as_ref()
}

/// Probes once whether `libpyrowave-shared` can create a default Vulkan device and
/// initialize PyroWave's encoder and decoder pipelines independently.
pub fn probe_capabilities() -> PyroWaveCaps {
    *PYROWAVE_CAPS.get_or_init(|| {
        let Some(lib) = load() else {
            return PyroWaveCaps::default();
        };
        let mut device: pyrowave_device = std::ptr::null_mut();
        let res = unsafe { (lib.create_default_device)(&mut device) };
        if res != PYROWAVE_SUCCESS || device.is_null() {
            log::info!("PyroWave Vulkan device probe failed: result={res}");
            return PyroWaveCaps::default();
        }

        const PROBE_DIM: c_int = 128;

        let enc_info = pyrowave_encoder_create_info {
            device,
            width: PROBE_DIM,
            height: PROBE_DIM,
            chroma: PYROWAVE_CHROMA_SUBSAMPLING_420,
        };
        let mut encoder: pyrowave_encoder = std::ptr::null_mut();
        let enc_res = unsafe { (lib.encoder_create)(&enc_info, &mut encoder) };
        let encode = if enc_res == PYROWAVE_SUCCESS && !encoder.is_null() {
            unsafe { (lib.encoder_destroy)(encoder) };
            true
        } else {
            if !encoder.is_null() {
                unsafe { (lib.encoder_destroy)(encoder) };
            }
            log::info!("PyroWave Vulkan encoder probe failed: result={enc_res}");
            false
        };

        let fragment_path = unsafe { (lib.decoder_device_prefers_fragment_path)(device) };
        let dec_info = pyrowave_decoder_create_info {
            device,
            width: PROBE_DIM,
            height: PROBE_DIM,
            chroma: PYROWAVE_CHROMA_SUBSAMPLING_420,
            fragment_path,
        };
        let mut decoder: pyrowave_decoder = std::ptr::null_mut();
        let dec_res = unsafe { (lib.decoder_create)(&dec_info, &mut decoder) };
        let decode = if dec_res == PYROWAVE_SUCCESS && !decoder.is_null() {
            unsafe { (lib.decoder_destroy)(decoder) };
            true
        } else {
            if !decoder.is_null() {
                unsafe { (lib.decoder_destroy)(decoder) };
            }
            log::info!(
                "PyroWave Vulkan decoder probe failed: result={dec_res}, fragment_path={fragment_path}"
            );
            false
        };

        unsafe { (lib.device_destroy)(device) };

        log::info!(
            "PyroWave Vulkan probe: encode={encode}, decode={decode}, fragment_path={fragment_path}"
        );
        PyroWaveCaps { encode, decode }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn test_pyrowave_c_abi_struct_sizes() {
        use std::mem::size_of;
        assert_eq!(size_of::<pyrowave_sync_object_create_info>(), 32);
        assert_eq!(size_of::<pyrowave_image_view>(), 48);
        assert_eq!(size_of::<pyrowave_image_create_info>(), 32);
        assert_eq!(size_of::<pyrowave_encoder_create_info>(), 24);
        assert_eq!(size_of::<pyrowave_packet>(), 16);
        assert_eq!(size_of::<pyrowave_sync_point>(), 16);
        assert_eq!(size_of::<pyrowave_gpu_external_reference>(), 16);
        assert_eq!(size_of::<pyrowave_gpu_buffers>(), 144);
        assert_eq!(size_of::<pyrowave_gpu_sync_operation>(), 32);
        assert_eq!(size_of::<pyrowave_cpu_buffer>(), 88);
        assert_eq!(size_of::<pyrowave_rate_control>(), 8);
        assert_eq!(size_of::<pyrowave_scaled_encode_info>(), 88);
        assert_eq!(size_of::<pyrowave_decoder_create_info>(), 24);
        assert_eq!(size_of::<VkExtent3D>(), 12);
        assert_eq!(size_of::<VkSubresourceLayout>(), 40);
        assert_eq!(size_of::<VkImageCreateInfo>(), 88);
        assert_eq!(size_of::<VkImageDrmFormatModifierExplicitCreateInfoEXT>(), 40);
        assert_eq!(size_of::<VkImageFormatListCreateInfo>(), 32);
    }
}
