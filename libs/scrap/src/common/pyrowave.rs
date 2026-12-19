use crate::codec::{base_bitrate, EncoderApi, EncoderCfg};
use crate::common::GoogleImage;
use crate::pyrowave_dl::{self, *};
#[cfg(all(target_os = "linux", feature = "drm"))]
use crate::DmaBufFrame;
use crate::{EncodeInput, EncodeYuvFormat, ImageRgb, Pixfmt, STRIDE_ALIGN};
use base::message_proto::{Chroma, EncodedVideoFrame, EncodedVideoFrames, VideoFrame};
use hbb_common::{anyhow::anyhow, bail, bytes::Bytes, log, ResultType};
#[cfg(all(target_os = "linux", feature = "drm"))]
use std::os::unix::io::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd};
use std::os::raw::{c_int, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

static PYROWAVE_RUNTIME_DISABLED: AtomicBool = AtomicBool::new(false);

const MIN_DIM: usize = 128;
const MAX_DIM: usize = 16384;
const DEFAULT_FPS: u32 = 30;
const DEFAULT_TCP_PACKET_BOUNDARY: usize = 65536;
const MIN_PACKET_BOUNDARY: usize = 256;
const MIN_BITSTREAM_SIZE: usize = 16 * 1024;
const MAX_BITSTREAM_SIZE: usize = 8 * 1024 * 1024;
const BITSTREAM_HEADROOM: usize = 256 * 1024;
const MIN_BITRATE_KBPS: u32 = 1_000;
const MAX_BITRATE_KBPS: u32 = 500_000;
const INTRA_BITRATE_SCALE: f32 = 30.0;

#[cfg(all(target_os = "linux", feature = "drm"))]
const DRM_FORMAT_XRGB8888: u32 = 0x3432_5258; // 'XR24'
#[cfg(all(target_os = "linux", feature = "drm"))]
const DRM_FORMAT_ARGB8888: u32 = 0x3432_5241; // 'AR24'
#[cfg(all(target_os = "linux", feature = "drm"))]
const DRM_FORMAT_XBGR8888: u32 = 0x3432_4258; // 'XB24'
#[cfg(all(target_os = "linux", feature = "drm"))]
const DRM_FORMAT_ABGR8888: u32 = 0x3432_4241; // 'AB24'
#[cfg(all(target_os = "linux", feature = "drm"))]
const DRM_FORMAT_NV12: u32 = 0x3231_564E; // 'NV12'

#[cfg(all(target_os = "linux", feature = "drm"))]
fn drm_fourcc_to_vk_format(fourcc: u32) -> Option<(VkFormat, bool)> {
    match fourcc {
        DRM_FORMAT_XRGB8888 | DRM_FORMAT_ARGB8888 => Some((VK_FORMAT_B8G8R8A8_UNORM, false)),
        DRM_FORMAT_XBGR8888 | DRM_FORMAT_ABGR8888 => Some((VK_FORMAT_R8G8B8A8_UNORM, false)),
        DRM_FORMAT_NV12 => Some((VK_FORMAT_G8_B8R8_2PLANE_420_UNORM, true)),
        _ => None,
    }
}

#[cfg(all(target_os = "linux", feature = "drm"))]
struct PyroWaveImageGuard {
    lib: &'static PyroWaveLib,
    image: pyrowave_image,
}

#[cfg(all(target_os = "linux", feature = "drm"))]
impl Drop for PyroWaveImageGuard {
    fn drop(&mut self) {
        if !self.image.is_null() {
            unsafe { (self.lib.image_destroy)(self.image) };
            self.image = std::ptr::null_mut();
        }
    }
}

#[inline]
fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

pub use crate::pyrowave_dl::{probe_capabilities, PyroWaveCaps};

/// Returns whether PyroWave Vulkan encoding is available and has not been disabled
/// after a runtime encoder failure.
pub fn is_encode_available() -> bool {
    !PYROWAVE_RUNTIME_DISABLED.load(Ordering::Relaxed) && pyrowave_dl::probe_capabilities().encode
}

/// Returns whether PyroWave Vulkan decoding is available.
pub fn is_decode_available() -> bool {
    pyrowave_dl::probe_capabilities().decode
}

/// Returns whether either PyroWave Vulkan encoding or decoding is available.
pub fn is_available() -> bool {
    is_encode_available() || is_decode_available()
}

/// Decoded fields of a PyroWave `BitstreamSequenceHeader` (start-of-frame packet prefix).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PyroWaveFrameHeader {
    pub width: u32,
    pub height: u32,
    pub sequence: u8,
    pub total_blocks: u32,
    pub is_i444: bool,
    pub ycbcr_range_limited: bool,
}

/// Parses a PyroWave `BitstreamSequenceHeader` from the first 8 bytes of a packet.
/// Returns `None` if the packet is too short or does not start with an extended start-of-frame header.
pub fn parse_sequence_header(pkt: &[u8]) -> Option<PyroWaveFrameHeader> {
    if pkt.len() < 8 {
        return None;
    }
    let w0 = u32::from_le_bytes([pkt[0], pkt[1], pkt[2], pkt[3]]);
    let w1 = u32::from_le_bytes([pkt[4], pkt[5], pkt[6], pkt[7]]);
    let extended = (w0 >> 31) & 1;
    let code = (w1 >> 24) & 0x3;
    if extended != 1 || code != 0 {
        return None;
    }
    let width = (w0 & 0x3FFF) + 1;
    let height = ((w0 >> 14) & 0x3FFF) + 1;
    let sequence = ((w0 >> 28) & 0x7) as u8;
    let total_blocks = w1 & 0xFF_FFFF;
    let is_i444 = ((w1 >> 26) & 1) != 0;
    let ycbcr_range_limited = ((w1 >> 30) & 1) != 0;
    Some(PyroWaveFrameHeader {
        width,
        height,
        sequence,
        total_blocks,
        is_i444,
        ycbcr_range_limited,
    })
}

#[derive(Clone, Copy, Debug)]
pub struct PyroWaveEncoderConfig {
    pub width: usize,
    pub height: usize,
    pub quality: f32,
    pub keyframe_interval: Option<usize>,
    pub packet_boundary: Option<usize>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PyroWaveEncodeStats {
    pub last_encode_us: u64,
    pub last_frame_bytes: usize,
    pub last_packet_count: usize,
}

pub struct PyroWaveEncoder {
    lib: &'static PyroWaveLib,
    device: pyrowave_device,
    encoder: pyrowave_encoder,
    width: usize,
    height: usize,
    i444: bool,
    yuvfmt: EncodeYuvFormat,
    bitrate_kbps: u32,
    fps: u32,
    packet_boundary: Option<usize>,
    bitstream_buf: Vec<u8>,
    packets_buf: Vec<pyrowave_packet>,
    stats: PyroWaveEncodeStats,
    #[cfg(all(target_os = "linux", feature = "drm"))]
    dmabuf_enabled: bool,
}

// SAFETY: PyroWaveEncoder exclusively owns its pyrowave_device and pyrowave_encoder handles.
unsafe impl Send for PyroWaveEncoder {}

impl Drop for PyroWaveEncoder {
    fn drop(&mut self) {
        unsafe {
            if !self.encoder.is_null() {
                (self.lib.encoder_destroy)(self.encoder);
                self.encoder = std::ptr::null_mut();
            }
            if !self.device.is_null() {
                (self.lib.device_destroy)(self.device);
                self.device = std::ptr::null_mut();
            }
        }
    }
}

impl PyroWaveEncoder {
    fn env_bitrate_kbps() -> Option<u32> {
        std::env::var("RUSTDESK_PYROWAVE_BITRATE_KBPS")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .filter(|&v| v > 0)
    }

    fn env_packet_boundary() -> Option<usize> {
        std::env::var("RUSTDESK_PYROWAVE_PACKET_BOUNDARY")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| v >= MIN_PACKET_BOUNDARY)
    }

    #[cfg(all(target_os = "linux", feature = "drm"))]
    fn env_disable_dmabuf() -> bool {
        std::env::var("RUSTDESK_PYROWAVE_DISABLE_DMABUF")
            .ok()
            .map(|v| {
                let v = v.trim();
                v == "1" || v.eq_ignore_ascii_case("true")
            })
            .unwrap_or(false)
    }

    fn calc_bitrate_kbps(width: usize, height: usize, quality: f32) -> u32 {
        if let Some(override_kbps) = Self::env_bitrate_kbps() {
            return override_kbps;
        }
        let q = quality.clamp(0.1, 10.0);
        let scaled = (base_bitrate(width as u32, height as u32) as f32 * q * INTRA_BITRATE_SCALE)
            .round() as u32;
        scaled.clamp(MIN_BITRATE_KBPS, MAX_BITRATE_KBPS)
    }

    fn max_bitstream_size(&self) -> usize {
        let bytes_per_frame =
            (self.bitrate_kbps as u64 * 1000 / 8 / self.fps.max(1) as u64) as usize;
        let clamped = bytes_per_frame.clamp(MIN_BITSTREAM_SIZE, MAX_BITSTREAM_SIZE);
        clamped & !3
    }

    fn get_yuvfmt(width: usize, height: usize, i444: bool) -> EncodeYuvFormat {
        if i444 {
            let stride = align_up(width, STRIDE_ALIGN);
            let plane_size = stride * height;
            EncodeYuvFormat {
                pixfmt: Pixfmt::I444,
                w: width,
                h: height,
                stride: vec![stride, stride, stride],
                u: plane_size,
                v: plane_size * 2,
            }
        } else {
            let stride_y = align_up(width, STRIDE_ALIGN);
            let stride_uv = align_up(width / 2, STRIDE_ALIGN);
            let y_size = stride_y * height;
            let uv_size = stride_uv * (height / 2);
            EncodeYuvFormat {
                pixfmt: Pixfmt::I420,
                w: width,
                h: height,
                stride: vec![stride_y, stride_uv, stride_uv],
                u: y_size,
                v: y_size + uv_size,
            }
        }
    }

    #[inline]
    pub fn create_video_frame(frames: Vec<EncodedVideoFrame>) -> VideoFrame {
        let mut vf = VideoFrame::new();
        let pyrowaves = EncodedVideoFrames {
            frames: frames.into(),
            ..Default::default()
        };
        vf.set_pyrowaves(pyrowaves);
        vf
    }

    pub fn set_fps(&mut self, fps: u32) {
        self.fps = fps.max(1);
    }

    pub fn set_packet_boundary(&mut self, boundary: usize) {
        if boundary == 0 {
            self.packet_boundary = Self::env_packet_boundary();
        } else {
            self.packet_boundary = Some(boundary.max(MIN_PACKET_BOUNDARY));
        }
    }

    pub fn stats(&self) -> PyroWaveEncodeStats {
        self.stats
    }

    pub fn last_encode_us(&self) -> u64 {
        self.stats.last_encode_us
    }

    pub fn last_frame_bytes(&self) -> usize {
        self.stats.last_frame_bytes
    }

    pub fn last_packet_count(&self) -> usize {
        self.stats.last_packet_count
    }

    fn packetize_encoded_frame(
        &mut self,
        ms: i64,
        max_bitstream_size: usize,
        start: Instant,
    ) -> ResultType<Vec<EncodedVideoFrame>> {
        let packet_boundary = self
            .packet_boundary
            .unwrap_or_else(|| max_bitstream_size.max(DEFAULT_TCP_PACKET_BOUNDARY));

        let mut num_packets: usize = 0;
        let res = unsafe {
            (self.lib.encoder_compute_num_packets)(self.encoder, packet_boundary, &mut num_packets)
        };
        if res != PYROWAVE_SUCCESS {
            bail!("pyrowave_encoder_compute_num_packets failed: {res}");
        }
        if num_packets == 0 {
            bail!("pyrowave encoder produced 0 packets");
        }

        if self.packets_buf.len() < num_packets {
            self.packets_buf
                .resize(num_packets, pyrowave_packet::default());
        }
        let needed_buf = max_bitstream_size.saturating_add(BITSTREAM_HEADROOM);
        if self.bitstream_buf.len() < needed_buf {
            self.bitstream_buf.resize(needed_buf, 0);
        }

        let mut out_packets: usize = 0;
        let res = unsafe {
            (self.lib.encoder_packetize)(
                self.encoder,
                self.packets_buf.as_mut_ptr(),
                packet_boundary,
                &mut out_packets,
                self.bitstream_buf.as_mut_ptr() as *mut c_void,
                self.bitstream_buf.len(),
            )
        };
        if res != PYROWAVE_SUCCESS {
            bail!("pyrowave_encoder_packetize failed: {res}");
        }
        if out_packets > self.packets_buf.len() {
            bail!(
                "pyrowave_encoder_packetize returned out_packets={} > capacity={}",
                out_packets,
                self.packets_buf.len()
            );
        }

        let mut frames = Vec::with_capacity(out_packets);
        let mut total_bytes = 0usize;
        for pkt in &self.packets_buf[..out_packets] {
            if pkt.size == 0 {
                continue;
            }
            let end = pkt
                .offset
                .checked_add(pkt.size)
                .ok_or_else(|| anyhow!("pyrowave packet offset overflow"))?;
            if end > self.bitstream_buf.len() {
                bail!(
                    "pyrowave packet out of bounds: {} > {}",
                    end,
                    self.bitstream_buf.len()
                );
            }
            total_bytes += pkt.size;
            frames.push(EncodedVideoFrame {
                data: Bytes::copy_from_slice(&self.bitstream_buf[pkt.offset..end]),
                key: true,
                pts: ms,
                ..Default::default()
            });
        }

        self.stats = PyroWaveEncodeStats {
            last_encode_us: start.elapsed().as_micros() as u64,
            last_frame_bytes: total_bytes,
            last_packet_count: frames.len(),
        };

        Ok(frames)
    }

    #[cfg(all(target_os = "linux", feature = "drm"))]
    pub fn encode_dmabuf(
        &mut self,
        dmabuf: &DmaBufFrame,
        ms: i64,
    ) -> ResultType<Vec<EncodedVideoFrame>> {
        let res = self.encode_dmabuf_inner(dmabuf, ms);
        if let Err(ref err) = res {
            if self.dmabuf_enabled {
                log::warn!(
                    "pyrowave DMA-BUF encode failed ({err:#}); disabling DMA-BUF passthrough"
                );
                self.dmabuf_enabled = false;
            }
        }
        res
    }

    #[cfg(all(target_os = "linux", feature = "drm"))]
    fn encode_dmabuf_inner(
        &mut self,
        dmabuf: &DmaBufFrame,
        ms: i64,
    ) -> ResultType<Vec<EncodedVideoFrame>> {
        if !self.dmabuf_enabled {
            bail!("pyrowave DMA-BUF encode disabled");
        }
        if dmabuf.width == 0
            || dmabuf.height == 0
            || dmabuf.width > MAX_DIM as u32
            || dmabuf.height > MAX_DIM as u32
        {
            bail!(
                "pyrowave DMA-BUF invalid dimensions: {}x{}",
                dmabuf.width,
                dmabuf.height
            );
        }
        let num_planes = dmabuf.num_planes as usize;
        if !(1..=4).contains(&num_planes) {
            bail!(
                "pyrowave DMA-BUF invalid num_planes: {} (expected 1..=4)",
                dmabuf.num_planes
            );
        }
        let (vk_format, is_nv12) = drm_fourcc_to_vk_format(dmabuf.format)
            .ok_or_else(|| anyhow!("pyrowave unsupported DMA-BUF fourcc: {:#010x}", dmabuf.format))?;
        if is_nv12 && num_planes < 2 {
            bail!("pyrowave NV12 DMA-BUF requires at least 2 planes, got {num_planes}");
        }
        if dmabuf.pitches[0] == 0 {
            bail!("pyrowave DMA-BUF plane 0 has zero pitch");
        }

        let dup_raw = unsafe {
            hbb_common::libc::fcntl(dmabuf.fd.as_raw_fd(), hbb_common::libc::F_DUPFD_CLOEXEC, 0)
        };
        if dup_raw < 0 {
            bail!(
                "fcntl(F_DUPFD_CLOEXEC) on DMA-BUF fd failed: {}",
                std::io::Error::last_os_error()
            );
        }
        let dup_fd = unsafe { OwnedFd::from_raw_fd(dup_raw) };

        let mut plane_layouts = [VkSubresourceLayout::default(); 4];
        for i in 0..num_planes {
            plane_layouts[i] = VkSubresourceLayout {
                offset: dmabuf.offsets[i] as VkDeviceSize,
                size: 0,
                row_pitch: dmabuf.pitches[i] as VkDeviceSize,
                array_pitch: 0,
                depth_pitch: 0,
            };
        }

        let nv12_formats: [VkFormat; 2] = [VK_FORMAT_R8_UNORM, VK_FORMAT_R8G8_UNORM];
        let format_list = VkImageFormatListCreateInfo {
            s_type: VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
            p_next: std::ptr::null(),
            view_format_count: nv12_formats.len() as u32,
            p_view_formats: nv12_formats.as_ptr(),
        };
        let modifier_info = VkImageDrmFormatModifierExplicitCreateInfoEXT {
            s_type: VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
            p_next: if is_nv12 {
                (&format_list as *const VkImageFormatListCreateInfo).cast()
            } else {
                std::ptr::null()
            },
            drm_format_modifier: dmabuf.modifier,
            drm_format_modifier_plane_count: num_planes as u32,
            p_plane_layouts: plane_layouts.as_ptr(),
        };
        let vk_image_info = VkImageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            p_next: (&modifier_info as *const VkImageDrmFormatModifierExplicitCreateInfoEXT).cast(),
            flags: if is_nv12 {
                VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT
            } else {
                0
            },
            image_type: VK_IMAGE_TYPE_2D,
            format: vk_format,
            extent: VkExtent3D {
                width: dmabuf.width,
                height: dmabuf.height,
                depth: 1,
            },
            mip_levels: 1,
            array_layers: 1,
            samples: VK_SAMPLE_COUNT_1_BIT,
            tiling: VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
            usage: VK_IMAGE_USAGE_SAMPLED_BIT,
            sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
            queue_family_index_count: 0,
            p_queue_family_indices: std::ptr::null(),
            initial_layout: VK_IMAGE_LAYOUT_UNDEFINED,
        };
        let pw_image_info = pyrowave_image_create_info {
            device: self.device,
            external_handle: dup_fd.as_raw_fd() as pyrowave_os_handle,
            handle_type: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
            image_create_info: (&vk_image_info as *const VkImageCreateInfo).cast(),
        };

        let start = Instant::now();
        let mut image: pyrowave_image = std::ptr::null_mut();
        let res = unsafe { (self.lib.image_create)(&pw_image_info, &mut image) };
        if res != PYROWAVE_SUCCESS || image.is_null() {
            // `dup_fd` drops and closes cleanly because Vulkan did not take ownership on error.
            bail!(
                "pyrowave_image_create(DMA-BUF) failed: res={res}, fourcc={:#010x}, modifier={:#018x}, planes={num_planes}",
                dmabuf.format,
                dmabuf.modifier
            );
        }
        // Vulkan owns `dup_fd` upon successful import.
        let _ = dup_fd.into_raw_fd();
        let _image_guard = PyroWaveImageGuard {
            lib: self.lib,
            image,
        };

        let mut view = pyrowave_image_view::default();
        let res = unsafe {
            (self.lib.image_get_image_view)(
                image,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_USAGE_SAMPLED_BIT,
                &mut view,
            )
        };
        if res != PYROWAVE_SUCCESS {
            bail!("pyrowave_image_get_image_view(DMA-BUF) failed: {res}");
        }

        let ext_ref = pyrowave_gpu_external_reference {
            image,
            queue_family_index: VK_QUEUE_FAMILY_EXTERNAL,
        };
        let acquire = pyrowave_gpu_sync_operation {
            images: &ext_ref,
            num_images: 1,
            sync: pyrowave_sync_point {
                semaphore: 0,
                value: 0,
            },
        };
        let scaled_info = pyrowave_scaled_encode_info {
            view,
            input_color_space: VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
            output_color_space: VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
            intermediate_plane_format: VK_FORMAT_R8_UNORM,
            ycbcr_chroma_midpoint: 128.0 / 255.0,
            force_linear_filtering: dmabuf.width as usize == self.width
                && dmabuf.height as usize == self.height,
            skip_dither: false,
            crop_rect: std::ptr::null(),
            ycbcr_range: VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
            ycbcr_range_bit_depth: 8,
        };

        let max_bitstream_size = self.max_bitstream_size();
        let rate_control = pyrowave_rate_control {
            maximum_bitstream_size: max_bitstream_size,
        };
        let res = unsafe {
            (self.lib.encoder_encode_gpu_scaled)(
                self.encoder,
                &acquire,
                std::ptr::null(),
                &scaled_info,
                &rate_control,
            )
        };
        if res != PYROWAVE_SUCCESS {
            bail!("pyrowave_encoder_encode_gpu_scaled(DMA-BUF) failed: {res}");
        }

        // Wait on the GPU encode fence via packetize before `_image_guard` destroys `image`.
        self.packetize_encoded_frame(ms, max_bitstream_size, start)
    }

    pub fn encode_yuv(&mut self, data: &[u8], ms: i64) -> ResultType<Vec<EncodedVideoFrame>> {
        let y_stride = self.yuvfmt.stride[0];
        let u_stride = self.yuvfmt.stride[1];
        let v_stride = self.yuvfmt.stride[2];
        let y_h = self.height;
        let uv_h = if self.i444 {
            self.height
        } else {
            self.height / 2
        };
        let y_size = y_stride * y_h;
        let u_size = u_stride * uv_h;
        let v_size = v_stride * uv_h;
        let u_off = self.yuvfmt.u;
        let v_off = self.yuvfmt.v;

        if data.len() < y_size
            || u_off.checked_add(u_size).map_or(true, |end| end > data.len())
            || v_off.checked_add(v_size).map_or(true, |end| end > data.len())
        {
            bail!(
                "pyrowave yuv buffer too small: len={}, required>={}",
                data.len(),
                v_off.saturating_add(v_size)
            );
        }

        let start = Instant::now();
        let cpu_buf = pyrowave_cpu_buffer {
            data: [
                data.as_ptr() as *mut c_void,
                data[u_off..].as_ptr() as *mut c_void,
                data[v_off..].as_ptr() as *mut c_void,
            ],
            row_stride_in_bytes: [y_stride, u_stride, v_stride],
            plane_size_in_bytes: [y_size, u_size, v_size],
            width: self.width as c_int,
            height: self.height as c_int,
            format: if self.i444 {
                PYROWAVE_CPU_BUFFER_FORMAT_YUV444P
            } else {
                PYROWAVE_CPU_BUFFER_FORMAT_YUV420P
            },
        };

        let max_bitstream_size = self.max_bitstream_size();
        let rate_control = pyrowave_rate_control {
            maximum_bitstream_size: max_bitstream_size,
        };

        let res =
            unsafe { (self.lib.encoder_encode_cpu)(self.encoder, &cpu_buf, &rate_control) };
        if res != PYROWAVE_SUCCESS {
            bail!("pyrowave_encoder_encode_cpu failed: {res}");
        }

        self.packetize_encoded_frame(ms, max_bitstream_size, start)
    }
}

impl EncoderApi for PyroWaveEncoder {
    fn new(cfg: EncoderCfg, i444: bool) -> ResultType<Self>
    where
        Self: Sized,
    {
        match cfg {
            EncoderCfg::PyroWave(config) => {
                if config.width < MIN_DIM
                    || config.height < MIN_DIM
                    || config.width > MAX_DIM
                    || config.height > MAX_DIM
                {
                    bail!(
                        "pyrowave dimensions out of range ({MIN_DIM}..={MAX_DIM}): {}x{}",
                        config.width,
                        config.height
                    );
                }
                if !i444 && (config.width % 2 != 0 || config.height % 2 != 0) {
                    bail!(
                        "pyrowave I420 requires even dimensions: {}x{}",
                        config.width,
                        config.height
                    );
                }

                let lib = pyrowave_dl::load()
                    .ok_or_else(|| anyhow!("libpyrowave-shared not available"))?;

                let mut device: pyrowave_device = std::ptr::null_mut();
                let res = unsafe { (lib.create_default_device)(&mut device) };
                if res != PYROWAVE_SUCCESS || device.is_null() {
                    bail!("pyrowave_create_default_device failed: {res}");
                }

                let enc_info = pyrowave_encoder_create_info {
                    device,
                    width: config.width as c_int,
                    height: config.height as c_int,
                    chroma: if i444 {
                        PYROWAVE_CHROMA_SUBSAMPLING_444
                    } else {
                        PYROWAVE_CHROMA_SUBSAMPLING_420
                    },
                };
                let mut encoder: pyrowave_encoder = std::ptr::null_mut();
                let res = unsafe { (lib.encoder_create)(&enc_info, &mut encoder) };
                if res != PYROWAVE_SUCCESS || encoder.is_null() {
                    unsafe { (lib.device_destroy)(device) };
                    bail!("pyrowave_encoder_create failed: {res}");
                }

                let bitrate_kbps = Self::calc_bitrate_kbps(config.width, config.height, config.quality);
                let packet_boundary = config
                    .packet_boundary
                    .or_else(Self::env_packet_boundary)
                    .map(|b| b.max(MIN_PACKET_BOUNDARY));

                Ok(Self {
                    lib,
                    device,
                    encoder,
                    width: config.width,
                    height: config.height,
                    i444,
                    yuvfmt: Self::get_yuvfmt(config.width, config.height, i444),
                    bitrate_kbps,
                    fps: DEFAULT_FPS,
                    packet_boundary,
                    bitstream_buf: Vec::new(),
                    packets_buf: Vec::new(),
                    stats: PyroWaveEncodeStats::default(),
                    #[cfg(all(target_os = "linux", feature = "drm"))]
                    dmabuf_enabled: !Self::env_disable_dmabuf(),
                })
            }
            _ => Err(anyhow!("encoder type mismatch")),
        }
    }

    fn encode_to_message(&mut self, frame: EncodeInput, ms: i64) -> ResultType<VideoFrame> {
        match frame {
            EncodeInput::YUV(data) => {
                let frames = self.encode_yuv(data, ms)?;
                if frames.is_empty() {
                    bail!("no valid frame");
                }
                Ok(Self::create_video_frame(frames))
            }
            #[cfg(all(target_os = "linux", feature = "drm"))]
            EncodeInput::DmaBuf(dmabuf) => {
                let frames = self.encode_dmabuf(dmabuf, ms)?;
                if frames.is_empty() {
                    self.dmabuf_enabled = false;
                    bail!("no valid frame");
                }
                Ok(Self::create_video_frame(frames))
            }
            #[cfg(all(windows, feature = "vram"))]
            EncodeInput::Repeat => Ok(Self::create_video_frame(Vec::new())),
            EncodeInput::Texture(_) => {
                bail!("pyrowave encoder does not accept raw texture input")
            }
        }
    }

    fn yuvfmt(&self) -> EncodeYuvFormat {
        self.yuvfmt.clone()
    }

    #[cfg(feature = "vram")]
    fn input_texture(&self) -> bool {
        false
    }

    #[cfg(all(target_os = "linux", feature = "drm"))]
    fn input_dmabuf(&self) -> bool {
        self.dmabuf_enabled
    }

    fn set_quality(&mut self, ratio: f32) -> ResultType<()> {
        self.bitrate_kbps = Self::calc_bitrate_kbps(self.width, self.height, ratio);
        Ok(())
    }

    fn set_fps(&mut self, fps: u32) {
        PyroWaveEncoder::set_fps(self, fps);
    }

    fn set_packet_boundary(&mut self, boundary: usize) {
        PyroWaveEncoder::set_packet_boundary(self, boundary);
    }

    fn bitrate(&self) -> u32 {
        self.bitrate_kbps
    }

    fn support_changing_quality(&self) -> bool {
        true
    }

    fn latency_free(&self) -> bool {
        true
    }

    fn is_hardware(&self) -> bool {
        true
    }

    fn disable(&self) {
        if !PYROWAVE_RUNTIME_DISABLED.swap(true, Ordering::Relaxed) {
            log::warn!("disabling PyroWave encoder after runtime failure");
        }
    }
}

struct DecodedPlanes<'a> {
    width: usize,
    height: usize,
    uv_stride: usize,
    is_i444: bool,
    y: &'a mut [u8],
    u: &'a mut [u8],
    v: &'a mut [u8],
}

impl GoogleImage for DecodedPlanes<'_> {
    #[inline]
    fn width(&self) -> usize {
        self.width
    }

    #[inline]
    fn height(&self) -> usize {
        self.height
    }

    #[inline]
    fn stride(&self) -> Vec<i32> {
        vec![
            self.width as i32,
            self.uv_stride as i32,
            self.uv_stride as i32,
        ]
    }

    #[inline]
    fn planes(&self) -> Vec<*mut u8> {
        vec![
            self.y.as_ptr() as *mut u8,
            self.u.as_ptr() as *mut u8,
            self.v.as_ptr() as *mut u8,
        ]
    }

    #[inline]
    fn chroma(&self) -> Chroma {
        if self.is_i444 {
            Chroma::I444
        } else {
            Chroma::I420
        }
    }
}

pub struct PyroWaveDecoder {
    lib: &'static PyroWaveLib,
    device: pyrowave_device,
    decoder: pyrowave_decoder,
    fragment_path: bool,
    width: usize,
    height: usize,
    is_i444: bool,
    output_i444: bool,
    async_pipeline: bool,
    pending_ctx: Option<usize>,
    next_ctx: usize,
    plane_y: Vec<u8>,
    plane_u: Vec<u8>,
    plane_v: Vec<u8>,
}

// SAFETY: PyroWaveDecoder exclusively owns its pyrowave_device and pyrowave_decoder handles.
unsafe impl Send for PyroWaveDecoder {}

impl Drop for PyroWaveDecoder {
    fn drop(&mut self) {
        self.drain_pending_discard();
        unsafe {
            if !self.decoder.is_null() {
                (self.lib.decoder_destroy)(self.decoder);
                self.decoder = std::ptr::null_mut();
            }
            if !self.device.is_null() {
                (self.lib.device_destroy)(self.device);
                self.device = std::ptr::null_mut();
            }
        }
    }
}

impl PyroWaveDecoder {
    pub fn new() -> ResultType<Self> {
        let lib =
            pyrowave_dl::load().ok_or_else(|| anyhow!("libpyrowave-shared not available"))?;
        let mut device: pyrowave_device = std::ptr::null_mut();
        let res = unsafe { (lib.create_default_device)(&mut device) };
        if res != PYROWAVE_SUCCESS || device.is_null() {
            bail!("pyrowave_create_default_device failed: {res}");
        }
        let fragment_path = unsafe { (lib.decoder_device_prefers_fragment_path)(device) };
        Ok(Self {
            lib,
            device,
            decoder: std::ptr::null_mut(),
            fragment_path,
            width: 0,
            height: 0,
            is_i444: false,
            output_i444: false,
            async_pipeline: false,
            pending_ctx: None,
            next_ctx: 0,
            plane_y: Vec::new(),
            plane_u: Vec::new(),
            plane_v: Vec::new(),
        })
    }

    /// Enables or disables double-buffered async GPU->CPU decode pipelining.
    /// Defaults to `false` (synchronous decode per call).
    pub fn set_async_pipeline(&mut self, enable: bool) {
        if !enable && self.async_pipeline {
            self.drain_pending_discard();
        }
        self.async_pipeline = enable;
    }

    /// Returns `true` if a frame has been submitted asynchronously to the GPU and has not yet
    /// been completed into an output `ImageRgb`.
    pub fn has_pending_frame(&self) -> bool {
        self.pending_ctx.is_some()
    }

    /// Completes any pending async GPU decode into `rgb`.
    /// Returns `Ok(true)` if a pending frame was completed, `Ok(false)` if none was pending.
    pub fn flush_pending(&mut self, rgb: &mut ImageRgb) -> ResultType<bool> {
        let Some(prev_ctx) = self.pending_ctx.take() else {
            return Ok(false);
        };
        if self.decoder.is_null() {
            return Ok(false);
        }
        self.complete_ctx(prev_ctx, rgb)?;
        Ok(true)
    }

    pub fn chroma(&self) -> Chroma {
        if self.output_i444 {
            Chroma::I444
        } else {
            Chroma::I420
        }
    }

    pub fn dimensions(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    pub fn last_planes(&self) -> (&[u8], &[u8], &[u8]) {
        (&self.plane_y, &self.plane_u, &self.plane_v)
    }

    pub fn clear(&mut self) {
        if !self.decoder.is_null() {
            unsafe { (self.lib.decoder_clear)(self.decoder) };
        }
    }

    fn validate_dimensions(width: usize, height: usize, is_i444: bool) -> ResultType<()> {
        if width == 0 || height == 0 || width > MAX_DIM || height > MAX_DIM {
            bail!("invalid pyrowave frame dimensions: {width}x{height}");
        }
        if !is_i444 && (width % 2 != 0 || height % 2 != 0) {
            bail!("pyrowave I420 decoder requires even dimensions: {width}x{height}");
        }
        Ok(())
    }

    fn build_cpu_buffer(&mut self) -> pyrowave_cpu_buffer {
        let uv_w = if self.is_i444 {
            self.width
        } else {
            self.width / 2
        };
        pyrowave_cpu_buffer {
            data: [
                self.plane_y.as_mut_ptr() as *mut c_void,
                self.plane_u.as_mut_ptr() as *mut c_void,
                self.plane_v.as_mut_ptr() as *mut c_void,
            ],
            row_stride_in_bytes: [self.width, uv_w, uv_w],
            plane_size_in_bytes: [self.plane_y.len(), self.plane_u.len(), self.plane_v.len()],
            width: self.width as c_int,
            height: self.height as c_int,
            format: if self.is_i444 {
                PYROWAVE_CPU_BUFFER_FORMAT_YUV444P
            } else {
                PYROWAVE_CPU_BUFFER_FORMAT_YUV420P
            },
        }
    }

    fn convert_planes_to_rgb(&mut self, rgb: &mut ImageRgb) {
        let uv_w = if self.is_i444 {
            self.width
        } else {
            self.width / 2
        };
        let image = DecodedPlanes {
            width: self.width,
            height: self.height,
            uv_stride: uv_w,
            is_i444: self.is_i444,
            y: &mut self.plane_y,
            u: &mut self.plane_u,
            v: &mut self.plane_v,
        };
        image.to(rgb);
        self.output_i444 = self.is_i444;
    }

    fn complete_ctx(&mut self, ctx: usize, rgb: &mut ImageRgb) -> ResultType<()> {
        debug_assert!(ctx < PYROWAVE_MAX_FRAME_CONTEXTS);
        let cpu_buf = self.build_cpu_buffer();
        let res = unsafe {
            (self.lib.decoder_decode_cpu_buffer_complete)(self.decoder, &cpu_buf, ctx as c_int)
        };
        if res != PYROWAVE_SUCCESS {
            bail!("pyrowave_decoder_decode_cpu_buffer_complete(ctx={ctx}) failed: {res}");
        }
        self.convert_planes_to_rgb(rgb);
        Ok(())
    }

    fn drain_pending_discard(&mut self) {
        if let Some(prev_ctx) = self.pending_ctx.take() {
            if !self.decoder.is_null() {
                let cpu_buf = self.build_cpu_buffer();
                let res = unsafe {
                    (self.lib.decoder_decode_cpu_buffer_complete)(
                        self.decoder,
                        &cpu_buf,
                        prev_ctx as c_int,
                    )
                };
                if res != PYROWAVE_SUCCESS {
                    log::debug!("pyrowave drain pending ctx={prev_ctx} returned {res}");
                }
            }
            self.next_ctx = 0;
        }
    }

    fn ensure_decoder(&mut self, width: usize, height: usize, is_i444: bool) -> ResultType<()> {
        if !self.decoder.is_null()
            && self.width == width
            && self.height == height
            && self.is_i444 == is_i444
        {
            return Ok(());
        }

        Self::validate_dimensions(width, height, is_i444)?;

        // Wait on any in-flight GPU readback before destroying the old decoder and resizing planes.
        self.drain_pending_discard();

        if !self.decoder.is_null() {
            unsafe { (self.lib.decoder_destroy)(self.decoder) };
            self.decoder = std::ptr::null_mut();
        }

        let info = pyrowave_decoder_create_info {
            device: self.device,
            width: width as c_int,
            height: height as c_int,
            chroma: if is_i444 {
                PYROWAVE_CHROMA_SUBSAMPLING_444
            } else {
                PYROWAVE_CHROMA_SUBSAMPLING_420
            },
            fragment_path: self.fragment_path,
        };

        let mut decoder: pyrowave_decoder = std::ptr::null_mut();
        let res = unsafe { (self.lib.decoder_create)(&info, &mut decoder) };
        if res != PYROWAVE_SUCCESS || decoder.is_null() {
            bail!("pyrowave_decoder_create({width}x{height}, i444={is_i444}) failed: {res}");
        }

        let uv_w = if is_i444 { width } else { width / 2 };
        let uv_h = if is_i444 { height } else { height / 2 };
        self.plane_y.resize(width * height, 0);
        self.plane_u.resize(uv_w * uv_h, 0);
        self.plane_v.resize(uv_w * uv_h, 0);
        self.decoder = decoder;
        self.width = width;
        self.height = height;
        self.is_i444 = is_i444;
        self.pending_ctx = None;
        self.next_ctx = 0;
        log::info!(
            "pyrowave decoder initialized: {width}x{height}, i444={is_i444}, fragment_path={}",
            self.fragment_path
        );
        Ok(())
    }

    /// Pushes PyroWave bitstream packets and decodes into `rgb` when ready.
    /// Returns `Ok(true)` if a frame was decoded into `rgb`, `Ok(false)` if more packets are needed
    /// or the frame was submitted into the async GPU decode pipeline.
    pub fn decode(
        &mut self,
        data: &[EncodedVideoFrame],
        rgb: &mut ImageRgb,
        allow_partial: bool,
    ) -> ResultType<bool> {
        if data.is_empty() {
            return Ok(false);
        }

        let mut delivered_prev = false;
        let mut saw_sequence_header = false;
        if let Some(hdr) = parse_sequence_header(&data[0].data) {
            let new_w = hdr.width as usize;
            let new_h = hdr.height as usize;
            let needs_recreate = self.decoder.is_null()
                || self.width != new_w
                || self.height != new_h
                || self.is_i444 != hdr.is_i444;
            if needs_recreate {
                Self::validate_dimensions(new_w, new_h, hdr.is_i444)?;
                // Complete any in-flight frame using the matching old buffer geometry before
                // tearing down `self.decoder` so resolution/chroma switches never drop a frame.
                if self.pending_ctx.is_some() {
                    delivered_prev = self.flush_pending(rgb)?;
                }
                self.ensure_decoder(new_w, new_h, hdr.is_i444)?;
            }
            saw_sequence_header = true;
        }

        if self.decoder.is_null() {
            return Ok(delivered_prev);
        }

        // Reset parser sequence state when a start-of-frame header arrives so an encoder restart
        // or >=4 consecutive dropped frames cannot stall on 3-bit sequence wraparound.
        if saw_sequence_header {
            unsafe { (self.lib.decoder_clear)(self.decoder) };
        }

        for frame in data {
            if frame.data.is_empty() {
                continue;
            }
            let res = unsafe {
                (self.lib.decoder_push_packet)(
                    self.decoder,
                    frame.data.as_ptr() as *const c_void,
                    frame.data.len(),
                )
            };
            if res != PYROWAVE_SUCCESS {
                if allow_partial {
                    log::debug!("pyrowave_decoder_push_packet skipped packet: {res}");
                    continue;
                }
                bail!("pyrowave_decoder_push_packet failed: {res}");
            }
        }

        let ready = if !allow_partial {
            unsafe { (self.lib.decoder_decode_is_ready)(self.decoder, false) }
        } else {
            unsafe {
                (self.lib.decoder_decode_is_ready)(self.decoder, true)
                    || (self.lib.decoder_decode_is_ready_with_sideband)(
                        self.decoder,
                        true,
                        0,
                        0.5,
                        std::ptr::null(),
                        0,
                    )
            }
        };

        if !ready {
            return Ok(delivered_prev);
        }

        if !self.async_pipeline {
            let cpu_buf = self.build_cpu_buffer();
            let res = unsafe {
                (self.lib.decoder_decode_cpu_buffer_synchronous)(self.decoder, &cpu_buf)
            };
            if res != PYROWAVE_SUCCESS {
                bail!("pyrowave_decoder_decode_cpu_buffer_synchronous failed: {res}");
            }
            self.convert_planes_to_rgb(rgb);
            return Ok(true);
        }

        match self.pending_ctx {
            None => {
                let cur_ctx = self.next_ctx % PYROWAVE_MAX_FRAME_CONTEXTS;
                let cpu_buf = self.build_cpu_buffer();
                let res = unsafe {
                    (self.lib.decoder_decode_cpu_buffer_async)(
                        self.decoder,
                        &cpu_buf,
                        cur_ctx as c_int,
                    )
                };
                if res != PYROWAVE_SUCCESS {
                    bail!("pyrowave_decoder_decode_cpu_buffer_async(ctx={cur_ctx}) failed: {res}");
                }
                self.pending_ctx = Some(cur_ctx);
                self.next_ctx = 1 - cur_ctx;
                Ok(delivered_prev)
            }
            Some(prev_ctx) => {
                // Submit the new frame on the alternate context first so GPU decode+copy of
                // frame N overlaps with CPU readback and YUV->RGB conversion of frame N-1.
                let cur_ctx = 1 - prev_ctx;
                let cpu_buf = self.build_cpu_buffer();
                let res = unsafe {
                    (self.lib.decoder_decode_cpu_buffer_async)(
                        self.decoder,
                        &cpu_buf,
                        cur_ctx as c_int,
                    )
                };
                if res != PYROWAVE_SUCCESS {
                    bail!("pyrowave_decoder_decode_cpu_buffer_async(ctx={cur_ctx}) failed: {res}");
                }
                self.pending_ctx = Some(cur_ctx);
                self.next_ctx = 1 - cur_ctx;

                self.complete_ctx(prev_ctx, rgb)?;
                Ok(true)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::{Encoder, EncodingUpdate};
    use crate::{CodecFormat, ImageFormat};
    use base::message_proto::{supported_decoding::PreferCodec, video_frame, SupportedDecoding};
    use std::path::Path;
    use std::sync::RwLock;

    // Serializes tests that toggle PYROWAVE_RUNTIME_DISABLED against tests reading is_available().
    static DISABLE_TEST_LOCK: RwLock<()> = RwLock::new(());

    struct ResetRuntimeDisableGuard;
    impl Drop for ResetRuntimeDisableGuard {
        fn drop(&mut self) {
            PYROWAVE_RUNTIME_DISABLED.store(false, Ordering::Relaxed);
        }
    }

    fn compute_psnr_plane(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize, w: usize, h: usize) -> f64 {
        let mut mse = 0.0f64;
        for y in 0..h {
            let row_a = &a[y * a_stride..y * a_stride + w];
            let row_b = &b[y * b_stride..y * b_stride + w];
            for x in 0..w {
                let d = row_a[x] as f64 - row_b[x] as f64;
                mse += d * d;
            }
        }
        mse /= (w * h) as f64;
        if mse <= 1e-12 {
            99.0
        } else {
            10.0 * (255.0 * 255.0 / mse).log10()
        }
    }

    fn compute_psnr_argb(a: &[u8], b: &[u8], w: usize, h: usize) -> f64 {
        let mut mse = 0.0f64;
        let pixels = w * h;
        for i in 0..pixels {
            for c in 0..3 {
                let d = a[i * 4 + c] as f64 - b[i * 4 + c] as f64;
                mse += d * d;
            }
        }
        mse /= (pixels * 3) as f64;
        if mse <= 1e-12 {
            99.0
        } else {
            10.0 * (255.0 * 255.0 / mse).log10()
        }
    }

    fn make_synthetic_bgra(w: usize, h: usize) -> Vec<u8> {
        let mut bgra = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) * 4;
                let gx = (x * 255 / w.max(1)) as u8;
                let gy = (y * 255 / h.max(1)) as u8;
                // Add geometric bars & grid to create real spatial frequencies in all bands.
                let bar = if ((x / 32) + (y / 32)) % 2 == 0 { 40 } else { 0 };
                let r = gx.saturating_add(bar);
                let g = gy.saturating_add(bar / 2);
                let b = (255 - gx / 2).saturating_sub(gy / 4);
                bgra[idx] = b;
                bgra[idx + 1] = g;
                bgra[idx + 2] = r;
                bgra[idx + 3] = 255;
            }
        }
        bgra
    }

    fn bgra_to_i420(bgra: &[u8], fmt: &EncodeYuvFormat) -> Vec<u8> {
        let stride_y = fmt.stride[0];
        let stride_uv = fmt.stride[1];
        let mut yuv = vec![0u8; fmt.h * stride_y * 2];
        let res = unsafe {
            crate::ARGBToI420(
                bgra.as_ptr(),
                (fmt.w * 4) as c_int,
                yuv.as_mut_ptr(),
                stride_y as c_int,
                yuv[fmt.u..].as_mut_ptr(),
                stride_uv as c_int,
                yuv[fmt.v..].as_mut_ptr(),
                stride_uv as c_int,
                fmt.w as c_int,
                fmt.h as c_int,
            )
        };
        assert_eq!(res, 0, "ARGBToI420 failed: {}", res);
        yuv
    }

    fn bgra_to_i444(bgra: &[u8], fmt: &EncodeYuvFormat) -> Vec<u8> {
        let stride = fmt.stride[0];
        let mut yuv = vec![0u8; fmt.v + stride * fmt.h];
        let res = unsafe {
            crate::ARGBToI444(
                bgra.as_ptr(),
                (fmt.w * 4) as c_int,
                yuv.as_mut_ptr(),
                stride as c_int,
                yuv[fmt.u..].as_mut_ptr(),
                fmt.stride[1] as c_int,
                yuv[fmt.v..].as_mut_ptr(),
                fmt.stride[2] as c_int,
                fmt.w as c_int,
                fmt.h as c_int,
            )
        };
        assert_eq!(res, 0, "ARGBToI444 failed: {}", res);
        yuv
    }

    fn make_synthetic_i444_desktop(w: usize, h: usize) -> Vec<u8> {
        // Synthetic desktop frame: smooth background, colored windows, crisp colored text bars.
        let mut bgra = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) * 4;
                // Smooth dark-slate desktop background
                let mut b = (36 + (x * 40 / w.max(1))) as u8;
                let mut g = (30 + (y * 36 / h.max(1))) as u8;
                let mut r = (28 + ((x + y) * 24 / (w + h).max(1))) as u8;

                // Colored window panel with crisp horizontal text-like lines
                if x >= w / 8 && x < w * 7 / 8 && y >= h / 8 && y < h * 7 / 8 {
                    r = 242;
                    g = 244;
                    b = 248;
                    // Title bar
                    if y < h / 8 + 24 {
                        r = 35;
                        g = 95;
                        b = 205;
                    } else if y % 18 >= 4 && y % 18 < 12 && x >= w / 8 + 16 && x < w * 3 / 4 {
                        // Crisp red/green/blue syntax-highlighted text blocks
                        let word = (x / 24) % 4;
                        if (x % 24) < 18 {
                            match word {
                                0 => { r = 200; g = 35; b = 45; }
                                1 => { r = 25; g = 140; b = 55; }
                                2 => { r = 30; g = 70; b = 195; }
                                _ => { r = 30; g = 30; b = 35; }
                            }
                        }
                    }
                }

                bgra[idx] = b;
                bgra[idx + 1] = g;
                bgra[idx + 2] = r;
                bgra[idx + 3] = 255;
            }
        }
        bgra
    }

    #[test]
    fn test_parse_sequence_header() {
        // Construct a BitstreamSequenceHeader: 1920x1080, seq=5, extended=1, total_blocks=1234, code=0, 444=1, limited=1.
        let w0: u32 = ((1920 - 1) & 0x3FFF)
            | (((1080 - 1) & 0x3FFF) << 14)
            | ((5 & 0x7) << 28)
            | (1 << 31);
        let w1: u32 = (1234 & 0xFF_FFFF)
            | (0 << 24) // code = START_OF_FRAME
            | (1 << 26) // chroma_resolution = 444
            | (1 << 30); // ycbcr_range = LIMITED
        let mut bytes = [0u8; 8];
        bytes[0..4].copy_from_slice(&w0.to_le_bytes());
        bytes[4..8].copy_from_slice(&w1.to_le_bytes());

        let hdr = parse_sequence_header(&bytes).expect("valid sequence header");
        assert_eq!(
            hdr,
            PyroWaveFrameHeader {
                width: 1920,
                height: 1080,
                sequence: 5,
                total_blocks: 1234,
                is_i444: true,
                ycbcr_range_limited: true,
            }
        );

        // Test 420 full-range header.
        let w0_420: u32 = ((640 - 1) & 0x3FFF) | (((360 - 1) & 0x3FFF) << 14) | (1 << 31);
        let w1_420: u32 = 42;
        let mut b420 = [0u8; 8];
        b420[0..4].copy_from_slice(&w0_420.to_le_bytes());
        b420[4..8].copy_from_slice(&w1_420.to_le_bytes());
        let hdr420 = parse_sequence_header(&b420).expect("valid 420 header");
        assert_eq!(hdr420.width, 640);
        assert_eq!(hdr420.height, 360);
        assert_eq!(hdr420.sequence, 0);
        assert_eq!(hdr420.total_blocks, 42);
        assert!(!hdr420.is_i444);
        assert!(!hdr420.ycbcr_range_limited);

        // Non-extended normal block header must return None.
        let non_ext_w0 = w0 & !(1 << 31);
        let mut non_ext = bytes;
        non_ext[0..4].copy_from_slice(&non_ext_w0.to_le_bytes());
        assert!(parse_sequence_header(&non_ext).is_none());

        // Non-zero extended code must return None.
        let bad_code_w1 = w1 | (1 << 24);
        let mut bad_code = bytes;
        bad_code[4..8].copy_from_slice(&bad_code_w1.to_le_bytes());
        assert!(parse_sequence_header(&bad_code).is_none());

        // Too-short slice must return None.
        assert!(parse_sequence_header(&bytes[..7]).is_none());
    }

    #[test]
    fn test_missing_library_graceful_fallback() {
        let missing = Path::new("/nonexistent/rustdesk_pyrowave_missing/libpyrowave-shared.so.1");
        let res = pyrowave_dl::load_from_path(missing);
        assert!(res.is_err(), "expected error for missing library path");
    }

    #[test]
    fn test_roundtrip_i420() {
        let _guard = DISABLE_TEST_LOCK.read().unwrap();
        assert!(
            is_available(),
            "PyroWave Vulkan library/GPU must be available for GPU roundtrip test"
        );
        let (w, h) = (1920, 1080);
        let cfg = EncoderCfg::PyroWave(PyroWaveEncoderConfig {
            width: w,
            height: h,
            quality: 1.0,
            keyframe_interval: None,
            packet_boundary: None,
        });
        let mut enc = PyroWaveEncoder::new(cfg, false).expect("create I420 encoder");
        assert!(enc.latency_free());
        assert!(enc.is_hardware());
        assert!(enc.support_changing_quality());
        assert!(enc.bitrate() > 0);

        let bgra = make_synthetic_bgra(w, h);
        let yuvfmt = enc.yuvfmt();
        let yuv = bgra_to_i420(&bgra, &yuvfmt);

        let vf = enc
            .encode_to_message(EncodeInput::YUV(&yuv), 100)
            .expect("encode I420 frame");
        let frames = match vf.union {
            Some(video_frame::Union::Pyrowaves(p)) => p.frames,
            other => panic!("expected Pyrowaves VideoFrame, got {:?}", other),
        };
        assert!(!frames.is_empty());
        assert!(frames.iter().all(|f| f.key && f.pts == 100));

        let hdr = parse_sequence_header(&frames[0].data).expect("sequence header in packet 0");
        assert_eq!(hdr.width as usize, w);
        assert_eq!(hdr.height as usize, h);
        assert!(!hdr.is_i444);

        let mut dec = PyroWaveDecoder::new().expect("create decoder");
        let mut rgb = ImageRgb::new(ImageFormat::ARGB, 1);
        let t_dec = Instant::now();
        let decoded = dec.decode(&frames, &mut rgb, false).expect("decode I420");
        let dec_us = t_dec.elapsed().as_micros();

        assert!(decoded);
        assert_eq!(rgb.w, w);
        assert_eq!(rgb.h, h);
        assert_eq!(dec.chroma(), Chroma::I420);

        let (dy, _, _) = dec.last_planes();
        let y_psnr = compute_psnr_plane(&yuv, yuvfmt.stride[0], dy, w, w, h);
        let rgb_psnr = compute_psnr_argb(&bgra, &rgb.raw, w, h);
        let stats = enc.stats();
        println!(
            "[test_roundtrip_i420] frame1(cold) {w}x{h} encode={}us decode={}us bytes={} packets={} Y_PSNR={:.2}dB RGB_PSNR={:.2}dB",
            stats.last_encode_us, dec_us, stats.last_frame_bytes, stats.last_packet_count, y_psnr, rgb_psnr
        );
        assert!(y_psnr > 25.0, "expected Y PSNR > 25 dB, got {:.2}", y_psnr);
        assert!(rgb_psnr > 25.0, "expected RGB PSNR > 25 dB, got {:.2}", rgb_psnr);

        // Second frame verifies sequence increment, warm latency, and codec::Decoder::handle_video_frame integration.
        let vf2 = enc
            .encode_to_message(EncodeInput::YUV(&yuv), 133)
            .expect("encode second I420 frame");
        let union2 = vf2.union.as_ref().expect("frame2 union");
        let mut codec_dec = crate::codec::Decoder::new(CodecFormat::PyroWave, None);
        assert!(codec_dec.valid(), "codec::Decoder for PyroWave must be valid");
        let mut rgb2 = ImageRgb::new(ImageFormat::ARGB, 1);
        let mut tex = crate::ImageTexture::default();
        let mut pixelbuffer = true;
        let mut chroma = None;
        let t_dec2 = Instant::now();
        let ok2 = codec_dec
            .handle_video_frame(union2, &mut rgb2, &mut tex, &mut pixelbuffer, &mut chroma)
            .expect("handle_video_frame PyroWave");
        let dec2_us = t_dec2.elapsed().as_micros();
        assert!(ok2);
        assert_eq!((rgb2.w, rgb2.h), (w, h));
        assert_eq!(chroma, Some(Chroma::I420));
        let rgb_psnr2 = compute_psnr_argb(&bgra, &rgb2.raw, w, h);
        let stats2 = enc.stats();
        println!(
            "[test_roundtrip_i420] frame2(warm) {w}x{h} encode={}us decode={}us bytes={} packets={} RGB_PSNR={:.2}dB",
            stats2.last_encode_us, dec2_us, stats2.last_frame_bytes, stats2.last_packet_count, rgb_psnr2
        );
        assert!(rgb_psnr2 > 25.0, "expected frame2 RGB PSNR > 25 dB, got {:.2}", rgb_psnr2);
    }

    #[test]
    fn test_roundtrip_i444() {
        let _guard = DISABLE_TEST_LOCK.read().unwrap();
        assert!(
            is_available(),
            "PyroWave Vulkan library/GPU must be available for GPU roundtrip test"
        );
        let (w, h) = (640, 360);
        let cfg = EncoderCfg::PyroWave(PyroWaveEncoderConfig {
            width: w,
            height: h,
            quality: 1.5,
            keyframe_interval: None,
            packet_boundary: None,
        });
        let mut enc = PyroWaveEncoder::new(cfg, true).expect("create I444 encoder");
        let yuvfmt = enc.yuvfmt();
        assert_eq!(yuvfmt.pixfmt, Pixfmt::I444);
        let bgra = make_synthetic_i444_desktop(w, h);
        let yuv = bgra_to_i444(&bgra, &yuvfmt);

        let vf = enc
            .encode_to_message(EncodeInput::YUV(&yuv), 200)
            .expect("encode I444 frame");
        let frames = match vf.union {
            Some(video_frame::Union::Pyrowaves(p)) => p.frames,
            other => panic!("expected Pyrowaves VideoFrame, got {:?}", other),
        };
        let hdr = parse_sequence_header(&frames[0].data).expect("sequence header in packet 0");
        assert!(hdr.is_i444);

        let mut dec = PyroWaveDecoder::new().expect("create decoder");
        let mut rgb = ImageRgb::new(ImageFormat::ARGB, 1);
        let t_dec = Instant::now();
        let decoded = dec.decode(&frames, &mut rgb, false).expect("decode I444");
        let dec_us = t_dec.elapsed().as_micros();

        assert!(decoded);
        assert_eq!(rgb.w, w);
        assert_eq!(rgb.h, h);
        assert_eq!(dec.chroma(), Chroma::I444);

        let (dy, du, dv) = dec.last_planes();
        let y_psnr = compute_psnr_plane(&yuv, yuvfmt.stride[0], dy, w, w, h);
        let u_psnr = compute_psnr_plane(&yuv[yuvfmt.u..], yuvfmt.stride[1], du, w, w, h);
        let v_psnr = compute_psnr_plane(&yuv[yuvfmt.v..], yuvfmt.stride[2], dv, w, w, h);
        let rgb_psnr = compute_psnr_argb(&bgra, &rgb.raw, w, h);
        let stats = enc.stats();
        println!(
            "[test_roundtrip_i444] {w}x{h} encode={}us decode={}us bytes={} packets={} Y={:.2}dB U={:.2}dB V={:.2}dB RGB={:.2}dB",
            stats.last_encode_us, dec_us, stats.last_frame_bytes, stats.last_packet_count, y_psnr, u_psnr, v_psnr, rgb_psnr
        );
        assert!(y_psnr > 25.0, "expected Y PSNR > 25 dB, got {:.2}", y_psnr);
        assert!(u_psnr > 25.0, "expected U PSNR > 25 dB, got {:.2}", u_psnr);
        assert!(v_psnr > 25.0, "expected V PSNR > 25 dB, got {:.2}", v_psnr);
        assert!(rgb_psnr > 25.0, "expected RGB PSNR > 25 dB, got {:.2}", rgb_psnr);
    }

    #[test]
    fn test_partial_frame_decode_with_packet_loss() {
        let _guard = DISABLE_TEST_LOCK.read().unwrap();
        assert!(
            is_available(),
            "PyroWave Vulkan library/GPU must be available for partial decode test"
        );
        let (w, h) = (1280, 720);
        let cfg = EncoderCfg::PyroWave(PyroWaveEncoderConfig {
            width: w,
            height: h,
            quality: 1.0,
            keyframe_interval: None,
            packet_boundary: Some(1200),
        });
        let mut enc = PyroWaveEncoder::new(cfg, false).expect("create MTU encoder");
        let yuvfmt = enc.yuvfmt();
        let bgra = make_synthetic_bgra(w, h);
        let yuv = bgra_to_i420(&bgra, &yuvfmt);

        let frames = enc.encode_yuv(&yuv, 300).expect("encode MTU packets");
        assert!(
            frames.len() >= 10,
            "expected >= 10 MTU packets at boundary=1200, got {}",
            frames.len()
        );

        // Keep packet 0 (contains BitstreamSequenceHeader + lowest frequency band) and drop ~10%
        // of the remaining non-header packets.
        let mut partial_frames = Vec::with_capacity(frames.len());
        let mut dropped = 0usize;
        for (idx, pkt) in frames.iter().enumerate() {
            if idx > 0 && idx % 10 == 9 {
                dropped += 1;
                continue;
            }
            partial_frames.push(pkt.clone());
        }
        assert!(dropped > 0, "must drop at least 1 packet");

        // Strict decode (allow_partial = false) must NOT decode an incomplete frame.
        let mut strict_dec = PyroWaveDecoder::new().expect("create strict decoder");
        let mut strict_rgb = ImageRgb::new(ImageFormat::ARGB, 1);
        let strict_ready = strict_dec
            .decode(&partial_frames, &mut strict_rgb, false)
            .expect("strict decode check");
        assert!(
            !strict_ready,
            "strict mode must not mark incomplete frame ready"
        );

        // Partial decode (allow_partial = true) must decode cleanly without error.
        let mut partial_dec = PyroWaveDecoder::new().expect("create partial decoder");
        let mut partial_rgb = ImageRgb::new(ImageFormat::ARGB, 1);
        let decoded = partial_dec
            .decode(&partial_frames, &mut partial_rgb, true)
            .expect("partial decode with 10% packet loss");
        assert!(decoded, "expected partial frame to decode cleanly");
        assert_eq!(partial_rgb.w, w);
        assert_eq!(partial_rgb.h, h);

        let (dy, _, _) = partial_dec.last_planes();
        let y_psnr = compute_psnr_plane(&yuv, yuvfmt.stride[0], dy, w, w, h);
        println!(
            "[test_partial_frame_decode_with_packet_loss] {w}x{h} total_pkts={} dropped={} ({:.1}%) Y_PSNR={:.2}dB",
            frames.len(),
            dropped,
            100.0 * dropped as f64 / frames.len() as f64,
            y_psnr
        );
        assert!(
            y_psnr > 18.0,
            "expected partial Y PSNR > 18 dB, got {:.2}",
            y_psnr
        );
    }

    #[test]
    fn test_resolution_and_chroma_switch() {
        let _guard = DISABLE_TEST_LOCK.read().unwrap();
        assert!(
            is_available(),
            "PyroWave Vulkan library/GPU must be available for switch test"
        );
        let mut dec = PyroWaveDecoder::new().expect("create decoder");
        let mut rgb = ImageRgb::new(ImageFormat::ARGB, 1);

        // 1) 640x360 I420
        let (w1, h1) = (640, 360);
        let mut enc1 = PyroWaveEncoder::new(
            EncoderCfg::PyroWave(PyroWaveEncoderConfig {
                width: w1,
                height: h1,
                quality: 1.0,
                keyframe_interval: None,
                packet_boundary: None,
            }),
            false,
        )
        .expect("create 640x360 I420 encoder");
        let fmt1 = enc1.yuvfmt();
        let yuv1 = bgra_to_i420(&make_synthetic_bgra(w1, h1), &fmt1);
        let pkts1 = enc1.encode_yuv(&yuv1, 1).expect("encode 640x360 I420");
        assert!(dec.decode(&pkts1, &mut rgb, false).expect("decode 1"));
        assert_eq!((rgb.w, rgb.h), (w1, h1));
        assert_eq!(dec.chroma(), Chroma::I420);
        let psnr1 = compute_psnr_plane(&yuv1, fmt1.stride[0], dec.last_planes().0, w1, w1, h1);
        assert!(psnr1 > 25.0, "expected psnr1 > 25 dB, got {:.2}", psnr1);

        // 2) Switch to 320x240 I444 on the same decoder instance
        let (w2, h2) = (320, 240);
        let mut enc2 = PyroWaveEncoder::new(
            EncoderCfg::PyroWave(PyroWaveEncoderConfig {
                width: w2,
                height: h2,
                quality: 1.5,
                keyframe_interval: None,
                packet_boundary: None,
            }),
            true,
        )
        .expect("create 320x240 I444 encoder");
        let fmt2 = enc2.yuvfmt();
        let yuv2 = bgra_to_i444(&make_synthetic_i444_desktop(w2, h2), &fmt2);
        let pkts2 = enc2.encode_yuv(&yuv2, 2).expect("encode 320x240 I444");
        assert!(dec.decode(&pkts2, &mut rgb, false).expect("decode 2"));
        assert_eq!((rgb.w, rgb.h), (w2, h2));
        assert_eq!(dec.chroma(), Chroma::I444);
        let psnr2 = compute_psnr_plane(&yuv2, fmt2.stride[0], dec.last_planes().0, w2, w2, h2);
        assert!(psnr2 > 25.0, "expected psnr2 > 25 dB, got {:.2}", psnr2);

        println!(
            "[test_resolution_and_chroma_switch] 640x360 I420 Y_PSNR={:.2}dB -> 320x240 I444 Y_PSNR={:.2}dB",
            psnr1, psnr2
        );
    }

    #[test]
    fn test_pyrowave_negotiation_policy() {
        let _guard = DISABLE_TEST_LOCK.write().unwrap();
        let _reset = ResetRuntimeDisableGuard;
        let peer_id = -91001;
        // 1) Auto preference must NEVER select PyroWave even when both sides support it.
        Encoder::update(EncodingUpdate::Update(
            peer_id,
            SupportedDecoding {
                ability_vp9: 1,
                ability_pyrowave: 1,
                prefer: PreferCodec::Auto.into(),
                ..Default::default()
            },
        ));
        assert_ne!(
            Encoder::negotiated_codec(),
            CodecFormat::PyroWave,
            "Auto must never auto-select PyroWave"
        );

        // 2) Explicit PreferCodec::PyroWave with ability_pyrowave=1 selects PyroWave when GPU is available.
        Encoder::update(EncodingUpdate::Update(
            peer_id,
            SupportedDecoding {
                ability_vp9: 1,
                ability_pyrowave: 1,
                prefer: PreferCodec::PyroWave.into(),
                ..Default::default()
            },
        ));
        if is_encode_available() {
            assert_eq!(Encoder::negotiated_codec(), CodecFormat::PyroWave);
            assert!(Encoder::supported_encoding().pyrowave);

            // 2b) Runtime disable forces is_encode_available() == false (while leaving decode
            // unaffected) and Check renegotiates away from PyroWave.
            PYROWAVE_RUNTIME_DISABLED.store(true, Ordering::Relaxed);
            assert!(!is_encode_available());
            assert!(!Encoder::supported_encoding().pyrowave);
            assert_eq!(
                is_decode_available(),
                probe_capabilities().decode,
                "encoder runtime disable must not disable decoding"
            );
            Encoder::update(EncodingUpdate::Check);
            assert_ne!(
                Encoder::negotiated_codec(),
                CodecFormat::PyroWave,
                "runtime disable + Check must fall back away from PyroWave"
            );
            PYROWAVE_RUNTIME_DISABLED.store(false, Ordering::Relaxed);
            assert!(is_encode_available());
        } else {
            assert_ne!(Encoder::negotiated_codec(), CodecFormat::PyroWave);
        }

        // 3) Explicit PreferCodec::PyroWave with ability_pyrowave=0 falls back cleanly.
        Encoder::update(EncodingUpdate::Update(
            peer_id,
            SupportedDecoding {
                ability_vp9: 1,
                ability_pyrowave: 0,
                prefer: PreferCodec::PyroWave.into(),
                ..Default::default()
            },
        ));
        assert_ne!(Encoder::negotiated_codec(), CodecFormat::PyroWave);

        Encoder::update(EncodingUpdate::Remove(peer_id));
    }

    #[test]
    fn test_probe_capabilities_reports_encode_and_decode() {
        let _guard = DISABLE_TEST_LOCK.read().unwrap();
        let caps = probe_capabilities();
        assert_eq!(caps, probe_capabilities(), "probe_capabilities must be cached");
        assert!(
            caps.encode && caps.decode,
            "expected both encode and decode Vulkan pipelines to succeed on host GPU, got {:?}",
            caps
        );
        assert!(is_encode_available());
        assert!(is_decode_available());
        assert!(is_available());
        println!("[test_probe_capabilities_reports_encode_and_decode] caps={caps:?}");
    }

    fn make_synthetic_bgra_frame(w: usize, h: usize, frame_idx: usize) -> Vec<u8> {
        let mut bgra = vec![0u8; w * h * 4];
        let shift = (frame_idx * 37) % w.max(1);
        let tint = ((frame_idx * 29) % 80) as u8;
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) * 4;
                let sx = (x + shift) % w.max(1);
                let gx = (sx * 200 / w.max(1)) as u8;
                let gy = (y * 200 / h.max(1)) as u8;
                let bar = if ((sx / 32) + (y / 32)) % 2 == 0 { 36 } else { 0 };
                let r = gx.saturating_add(bar).saturating_add(tint / 2);
                let g = gy.saturating_add(bar / 2);
                let b = (220u8.saturating_sub(gx / 2)).saturating_sub(gy / 4);
                bgra[idx] = b;
                bgra[idx + 1] = g;
                bgra[idx + 2] = r;
                bgra[idx + 3] = 255;
            }
        }
        bgra
    }

    #[test]
    fn test_async_pipeline_roundtrip_and_idle_flush() {
        let _guard = DISABLE_TEST_LOCK.read().unwrap();
        assert!(
            is_encode_available() && is_decode_available(),
            "PyroWave Vulkan encode+decode must be available for async pipeline test"
        );

        // Prepare 5 distinct 640x360 I420 frames.
        let (w1, h1) = (640usize, 360usize);
        let mut enc1 = PyroWaveEncoder::new(
            EncoderCfg::PyroWave(PyroWaveEncoderConfig {
                width: w1,
                height: h1,
                quality: 1.5,
                keyframe_interval: None,
                packet_boundary: None,
            }),
            false,
        )
        .expect("create 640x360 I420 encoder");
        let fmt1 = enc1.yuvfmt();
        let mut bgra_420 = Vec::with_capacity(5);
        let mut pkts_420 = Vec::with_capacity(5);
        for i in 0..5 {
            let bgra = make_synthetic_bgra_frame(w1, h1, i);
            let yuv = bgra_to_i420(&bgra, &fmt1);
            let pkts = enc1
                .encode_yuv(&yuv, (i as i64) * 16)
                .expect("encode 640x360 I420 frame");
            bgra_420.push(bgra);
            pkts_420.push(pkts);
        }

        // Prepare 2 distinct 320x240 I444 frames for mid-stream resolution + chroma switch.
        let (w2, h2) = (320usize, 240usize);
        let mut enc2 = PyroWaveEncoder::new(
            EncoderCfg::PyroWave(PyroWaveEncoderConfig {
                width: w2,
                height: h2,
                quality: 1.5,
                keyframe_interval: None,
                packet_boundary: None,
            }),
            true,
        )
        .expect("create 320x240 I444 encoder");
        let fmt2 = enc2.yuvfmt();
        let bgra_444 = vec![
            make_synthetic_i444_desktop(w2, h2),
            make_synthetic_bgra_frame(w2, h2, 7),
        ];
        let pkts_444: Vec<_> = bgra_444
            .iter()
            .enumerate()
            .map(|(i, bgra)| {
                let yuv = bgra_to_i444(bgra, &fmt2);
                enc2.encode_yuv(&yuv, 100 + (i as i64) * 16)
                    .expect("encode 320x240 I444 frame")
            })
            .collect();

        let mut dec = PyroWaveDecoder::new().expect("create decoder");
        let mut rgb = ImageRgb::new(ImageFormat::ARGB, 1);
        assert!(!dec.has_pending_frame());
        assert!(!dec.flush_pending(&mut rgb).expect("empty flush"));

        dec.set_async_pipeline(true);

        // Push 5 I420 frames: frame 0 primes the GPU pipeline; frames 1..=4 deliver 0..=3 in order.
        let mut min_psnr_420 = f64::INFINITY;
        for i in 0..5 {
            let ready = dec
                .decode(&pkts_420[i], &mut rgb, false)
                .expect("async decode I420");
            assert!(
                dec.has_pending_frame(),
                "frame {} should leave a pending async GPU decode",
                i
            );
            if i == 0 {
                assert!(
                    !ready,
                    "first async frame should prime GPU without returning an image yet"
                );
            } else {
                assert!(ready, "steady-state frame {i} should deliver frame {}", i - 1);
                assert_eq!((rgb.w, rgb.h), (w1, h1));
                assert_eq!(dec.chroma(), Chroma::I420);
                let psnr = compute_psnr_argb(&bgra_420[i - 1], &rgb.raw, w1, h1);
                min_psnr_420 = min_psnr_420.min(psnr);
                assert!(
                    psnr > 30.0,
                    "expected async I420 frame {} RGB PSNR > 30 dB, got {:.2}",
                    i - 1,
                    psnr
                );
            }
        }

        // Switch mid-stream to 320x240 I444 while I420 frame 4 is still pending on GPU.
        // Must complete frame 4 using the old buffer geometry before recreating the decoder.
        let delivered_frame4 = dec
            .decode(&pkts_444[0], &mut rgb, false)
            .expect("mid-stream switch to 320x240 I444");
        assert!(
            delivered_frame4,
            "mid-stream switch must deliver the pending 640x360 I420 frame 4"
        );
        assert_eq!((rgb.w, rgb.h), (w1, h1));
        assert_eq!(dec.chroma(), Chroma::I420);
        assert!(
            dec.has_pending_frame(),
            "new 320x240 I444 frame 0 should now be pending on GPU"
        );
        let psnr_frame4 = compute_psnr_argb(&bgra_420[4], &rgb.raw, w1, h1);
        min_psnr_420 = min_psnr_420.min(psnr_frame4);
        assert!(
            psnr_frame4 > 30.0,
            "expected pending I420 frame 4 RGB PSNR > 30 dB, got {:.2}",
            psnr_frame4
        );

        // Push second 320x240 I444 frame -> delivers I444 frame 0 and queues I444 frame 1.
        let delivered_444_0 = dec
            .decode(&pkts_444[1], &mut rgb, false)
            .expect("async decode second I444 frame");
        assert!(delivered_444_0);
        assert_eq!((rgb.w, rgb.h), (w2, h2));
        assert_eq!(dec.chroma(), Chroma::I444);
        assert!(dec.has_pending_frame());
        let psnr_444_0 = compute_psnr_argb(&bgra_444[0], &rgb.raw, w2, h2);
        assert!(
            psnr_444_0 > 30.0,
            "expected async I444 frame 0 RGB PSNR > 30 dB, got {:.2}",
            psnr_444_0
        );

        // Idle flush completes final 320x240 I444 frame 1 with zero stall.
        let flushed = dec
            .flush_pending(&mut rgb)
            .expect("flush final pending I444 frame");
        assert!(flushed, "flush_pending must deliver the final pending frame");
        assert!(
            !dec.has_pending_frame(),
            "has_pending_frame must be false after flush"
        );
        assert_eq!((rgb.w, rgb.h), (w2, h2));
        assert_eq!(dec.chroma(), Chroma::I444);
        let psnr_444_1 = compute_psnr_argb(&bgra_444[1], &rgb.raw, w2, h2);
        assert!(
            psnr_444_1 > 30.0,
            "expected flushed I444 frame 1 RGB PSNR > 30 dB, got {:.2}",
            psnr_444_1
        );
        assert!(
            !dec.flush_pending(&mut rgb).expect("second idle flush"),
            "subsequent flush_pending must return false"
        );

        // Verify codec::Decoder async wrapper methods end-to-end as well.
        let mut codec_dec = crate::codec::Decoder::new(CodecFormat::PyroWave, None);
        assert!(codec_dec.valid());
        codec_dec.set_async_pyrowave(true);
        assert!(!codec_dec.has_pending_pyrowave());
        let vf = PyroWaveEncoder::create_video_frame(pkts_420[0].clone());
        let mut tex = crate::ImageTexture::default();
        let mut pixelbuffer = true;
        let mut chroma = None;
        let ok = codec_dec
            .handle_video_frame(
                vf.union.as_ref().unwrap(),
                &mut rgb,
                &mut tex,
                &mut pixelbuffer,
                &mut chroma,
            )
            .expect("codec::Decoder async handle_video_frame");
        assert!(!ok);
        assert!(codec_dec.has_pending_pyrowave());
        let flushed = codec_dec
            .flush_pending_pyrowave(&mut rgb, &mut chroma)
            .expect("codec::Decoder flush_pending_pyrowave");
        assert!(flushed);
        assert!(!codec_dec.has_pending_pyrowave());
        assert_eq!(chroma, Some(Chroma::I420));
        let psnr_wrapper = compute_psnr_argb(&bgra_420[0], &rgb.raw, w1, h1);
        assert!(
            psnr_wrapper > 30.0,
            "expected codec::Decoder flushed frame PSNR > 30 dB, got {:.2}",
            psnr_wrapper
        );

        println!(
            "[test_async_pipeline_roundtrip_and_idle_flush] 5x 640x360 I420 min_RGB_PSNR={:.2}dB -> 2x 320x240 I444 RGB_PSNR=({:.2}dB, {:.2}dB)",
            min_psnr_420, psnr_444_0, psnr_444_1
        );
    }

    #[cfg(all(target_os = "linux", feature = "drm"))]
    mod dmabuf_gpu_tests {
        use super::*;
        use std::ffi::CStr;
        use std::os::raw::c_char;

        const VK_SUCCESS: i32 = 0;
        const VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO: VkStructureType = 1_000_072_001;
        const VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT: VkStructureType =
            1_000_158_003;
        const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: VkStructureType = 5;
        const VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO: VkStructureType = 1_000_072_002;
        const VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO: VkStructureType = 1_000_127_001;
        const VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR: VkStructureType = 1_000_074_002;
        const VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT: u32 = 0x0000_0080;
        const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: u32 = 0x0000_0002;
        const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: u32 = 0x0000_0004;
        const VK_WHOLE_SIZE: VkDeviceSize = !0u64;
        const DRM_FORMAT_MOD_LINEAR: u64 = 0;

        #[repr(C)]
        #[derive(Clone, Copy, Default)]
        struct VkMemoryRequirements {
            size: VkDeviceSize,
            alignment: VkDeviceSize,
            memory_type_bits: u32,
        }

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct VkMemoryAllocateInfo {
            s_type: VkStructureType,
            p_next: *const c_void,
            allocation_size: VkDeviceSize,
            memory_type_index: u32,
        }

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct VkExportMemoryAllocateInfo {
            s_type: VkStructureType,
            p_next: *const c_void,
            handle_types: u32,
        }

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct VkMemoryDedicatedAllocateInfo {
            s_type: VkStructureType,
            p_next: *const c_void,
            image: VkImage,
            buffer: u64,
        }

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct VkExternalMemoryImageCreateInfo {
            s_type: VkStructureType,
            p_next: *const c_void,
            handle_types: u32,
        }

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct VkImageDrmFormatModifierListCreateInfoEXT {
            s_type: VkStructureType,
            p_next: *const c_void,
            drm_format_modifier_count: u32,
            p_drm_format_modifiers: *const u64,
        }

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct VkImageSubresource {
            aspect_mask: u32,
            mip_level: u32,
            array_layer: u32,
        }

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct VkMemoryGetFdInfoKHR {
            s_type: VkStructureType,
            p_next: *const c_void,
            memory: u64,
            handle_type: VkExternalMemoryHandleTypeFlagBits,
        }

        #[repr(C)]
        #[derive(Clone, Copy, Default)]
        struct VkMemoryType {
            property_flags: u32,
            heap_index: u32,
        }

        #[repr(C)]
        #[derive(Clone, Copy, Default)]
        struct VkMemoryHeap {
            size: VkDeviceSize,
            flags: u32,
        }

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct VkPhysicalDeviceMemoryProperties {
            memory_type_count: u32,
            memory_types: [VkMemoryType; 32],
            memory_heap_count: u32,
            memory_heaps: [VkMemoryHeap; 16],
        }

        impl Default for VkPhysicalDeviceMemoryProperties {
            fn default() -> Self {
                Self {
                    memory_type_count: 0,
                    memory_types: [VkMemoryType::default(); 32],
                    memory_heap_count: 0,
                    memory_heaps: [VkMemoryHeap::default(); 16],
                }
            }
        }

        type FnGetInstanceProcAddr =
            unsafe extern "C" fn(VkInstance, *const c_char) -> *const c_void;
        type FnGetDeviceProcAddr = unsafe extern "C" fn(VkDevice, *const c_char) -> *const c_void;
        type FnGetPhysMemProps =
            unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties);
        type FnCreateImage = unsafe extern "C" fn(
            VkDevice,
            *const VkImageCreateInfo,
            *const c_void,
            *mut VkImage,
        ) -> i32;
        type FnDestroyImage = unsafe extern "C" fn(VkDevice, VkImage, *const c_void);
        type FnGetImageMemReqs =
            unsafe extern "C" fn(VkDevice, VkImage, *mut VkMemoryRequirements);
        type FnAllocateMemory = unsafe extern "C" fn(
            VkDevice,
            *const VkMemoryAllocateInfo,
            *const c_void,
            *mut u64,
        ) -> i32;
        type FnFreeMemory = unsafe extern "C" fn(VkDevice, u64, *const c_void);
        type FnBindImageMemory = unsafe extern "C" fn(VkDevice, VkImage, u64, VkDeviceSize) -> i32;
        type FnMapMemory = unsafe extern "C" fn(
            VkDevice,
            u64,
            VkDeviceSize,
            VkDeviceSize,
            u32,
            *mut *mut c_void,
        ) -> i32;
        type FnUnmapMemory = unsafe extern "C" fn(VkDevice, u64);
        type FnGetImageSubresourceLayout = unsafe extern "C" fn(
            VkDevice,
            VkImage,
            *const VkImageSubresource,
            *mut VkSubresourceLayout,
        );
        type FnGetMemoryFdKHR =
            unsafe extern "C" fn(VkDevice, *const VkMemoryGetFdInfoKHR, *mut c_int) -> i32;

        struct ExportedVkDmaBuf {
            _vk_lib: hbb_common::libloading::Library,
            pw_lib: &'static PyroWaveLib,
            pw_device: pyrowave_device,
            vk_device: VkDevice,
            vk_image: VkImage,
            vk_memory: u64,
            destroy_image: FnDestroyImage,
            free_memory: FnFreeMemory,
            frame: DmaBufFrame,
        }

        impl Drop for ExportedVkDmaBuf {
            fn drop(&mut self) {
                unsafe {
                    if self.vk_image != 0 {
                        (self.destroy_image)(self.vk_device, self.vk_image, std::ptr::null());
                    }
                    if self.vk_memory != 0 {
                        (self.free_memory)(self.vk_device, self.vk_memory, std::ptr::null());
                    }
                    if !self.pw_device.is_null() {
                        (self.pw_lib.device_destroy)(self.pw_device);
                    }
                }
            }
        }

        unsafe fn load_dev_proc<T>(
            get_dev_proc: FnGetDeviceProcAddr,
            dev: VkDevice,
            name: &'static CStr,
        ) -> T {
            let ptr = get_dev_proc(dev, name.as_ptr());
            assert!(
                !ptr.is_null(),
                "missing Vulkan device proc {:?}",
                name.to_str()
            );
            std::mem::transmute_copy(&ptr)
        }

        fn export_bgra_dmabuf(w: u32, h: u32, bgra: &[u8]) -> ExportedVkDmaBuf {
            assert_eq!(bgra.len(), (w as usize) * (h as usize) * 4);
            let pw_lib = pyrowave_dl::load().expect("libpyrowave-shared loaded");
            let mut pw_device: pyrowave_device = std::ptr::null_mut();
            let res = unsafe { (pw_lib.create_default_device)(&mut pw_device) };
            assert_eq!(res, PYROWAVE_SUCCESS, "exporter pyrowave_create_default_device");
            assert!(!pw_device.is_null());

            let (mut vk_inst, mut vk_phys, mut vk_dev): (VkInstance, VkPhysicalDevice, VkDevice) =
                (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut());
            unsafe {
                (pw_lib.device_get_vk_device_handles)(
                    pw_device,
                    &mut vk_inst,
                    &mut vk_phys,
                    &mut vk_dev,
                );
            }
            assert!(!vk_inst.is_null() && !vk_phys.is_null() && !vk_dev.is_null());

            let vk_lib = unsafe { hbb_common::libloading::Library::new("libvulkan.so.1") }
                .expect("dlopen libvulkan.so.1");
            let get_inst_proc: FnGetInstanceProcAddr = unsafe {
                *vk_lib
                    .get(b"vkGetInstanceProcAddr\0")
                    .expect("vkGetInstanceProcAddr")
            };
            let get_dev_proc: FnGetDeviceProcAddr = unsafe {
                *vk_lib
                    .get(b"vkGetDeviceProcAddr\0")
                    .expect("vkGetDeviceProcAddr")
            };

            let get_phys_mem_props: FnGetPhysMemProps = unsafe {
                let p = get_inst_proc(
                    vk_inst,
                    CStr::from_bytes_with_nul(b"vkGetPhysicalDeviceMemoryProperties\0")
                        .unwrap()
                        .as_ptr(),
                );
                assert!(!p.is_null());
                std::mem::transmute(p)
            };

            let (
                create_image,
                destroy_image,
                get_img_mem_reqs,
                allocate_memory,
                free_memory,
                bind_img_mem,
                map_memory,
                unmap_memory,
                get_subresource_layout,
                get_memory_fd,
            ) = unsafe {
                (
                    load_dev_proc::<FnCreateImage>(
                        get_dev_proc,
                        vk_dev,
                        CStr::from_bytes_with_nul(b"vkCreateImage\0").unwrap(),
                    ),
                    load_dev_proc::<FnDestroyImage>(
                        get_dev_proc,
                        vk_dev,
                        CStr::from_bytes_with_nul(b"vkDestroyImage\0").unwrap(),
                    ),
                    load_dev_proc::<FnGetImageMemReqs>(
                        get_dev_proc,
                        vk_dev,
                        CStr::from_bytes_with_nul(b"vkGetImageMemoryRequirements\0").unwrap(),
                    ),
                    load_dev_proc::<FnAllocateMemory>(
                        get_dev_proc,
                        vk_dev,
                        CStr::from_bytes_with_nul(b"vkAllocateMemory\0").unwrap(),
                    ),
                    load_dev_proc::<FnFreeMemory>(
                        get_dev_proc,
                        vk_dev,
                        CStr::from_bytes_with_nul(b"vkFreeMemory\0").unwrap(),
                    ),
                    load_dev_proc::<FnBindImageMemory>(
                        get_dev_proc,
                        vk_dev,
                        CStr::from_bytes_with_nul(b"vkBindImageMemory\0").unwrap(),
                    ),
                    load_dev_proc::<FnMapMemory>(
                        get_dev_proc,
                        vk_dev,
                        CStr::from_bytes_with_nul(b"vkMapMemory\0").unwrap(),
                    ),
                    load_dev_proc::<FnUnmapMemory>(
                        get_dev_proc,
                        vk_dev,
                        CStr::from_bytes_with_nul(b"vkUnmapMemory\0").unwrap(),
                    ),
                    load_dev_proc::<FnGetImageSubresourceLayout>(
                        get_dev_proc,
                        vk_dev,
                        CStr::from_bytes_with_nul(b"vkGetImageSubresourceLayout\0").unwrap(),
                    ),
                    load_dev_proc::<FnGetMemoryFdKHR>(
                        get_dev_proc,
                        vk_dev,
                        CStr::from_bytes_with_nul(b"vkGetMemoryFdKHR\0").unwrap(),
                    ),
                )
            };

            let modifiers = [DRM_FORMAT_MOD_LINEAR];
            let mod_list = VkImageDrmFormatModifierListCreateInfoEXT {
                s_type: VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
                p_next: std::ptr::null(),
                drm_format_modifier_count: modifiers.len() as u32,
                p_drm_format_modifiers: modifiers.as_ptr(),
            };
            let ext_img_info = VkExternalMemoryImageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
                p_next: (&mod_list as *const VkImageDrmFormatModifierListCreateInfoEXT).cast(),
                handle_types: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
            };
            let img_info = VkImageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                p_next: (&ext_img_info as *const VkExternalMemoryImageCreateInfo).cast(),
                flags: 0,
                image_type: VK_IMAGE_TYPE_2D,
                format: VK_FORMAT_B8G8R8A8_UNORM,
                extent: VkExtent3D {
                    width: w,
                    height: h,
                    depth: 1,
                },
                mip_levels: 1,
                array_layers: 1,
                samples: VK_SAMPLE_COUNT_1_BIT,
                tiling: VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
                usage: VK_IMAGE_USAGE_SAMPLED_BIT,
                sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
                queue_family_index_count: 0,
                p_queue_family_indices: std::ptr::null(),
                initial_layout: VK_IMAGE_LAYOUT_UNDEFINED,
            };

            let mut vk_image: VkImage = 0;
            let vr = unsafe { create_image(vk_dev, &img_info, std::ptr::null(), &mut vk_image) };
            assert_eq!(vr, VK_SUCCESS, "vkCreateImage(DRM_FORMAT_MOD_LINEAR) failed: {vr}");

            let mut mem_reqs = VkMemoryRequirements::default();
            unsafe { get_img_mem_reqs(vk_dev, vk_image, &mut mem_reqs) };

            let mut mem_props = VkPhysicalDeviceMemoryProperties::default();
            unsafe { get_phys_mem_props(vk_phys, &mut mem_props) };

            let want_flags =
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            let mem_type_idx = (0..mem_props.memory_type_count)
                .find(|&i| {
                    (mem_reqs.memory_type_bits & (1u32 << i)) != 0
                        && (mem_props.memory_types[i as usize].property_flags & want_flags)
                            == want_flags
                })
                .expect("host-visible coherent memory type for linear DMA-BUF image");

            let dedicated = VkMemoryDedicatedAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
                p_next: std::ptr::null(),
                image: vk_image,
                buffer: 0,
            };
            let export_alloc = VkExportMemoryAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
                p_next: (&dedicated as *const VkMemoryDedicatedAllocateInfo).cast(),
                handle_types: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
            };
            let alloc_info = VkMemoryAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                p_next: (&export_alloc as *const VkExportMemoryAllocateInfo).cast(),
                allocation_size: mem_reqs.size,
                memory_type_index: mem_type_idx,
            };

            let mut vk_memory: u64 = 0;
            let vr =
                unsafe { allocate_memory(vk_dev, &alloc_info, std::ptr::null(), &mut vk_memory) };
            assert_eq!(vr, VK_SUCCESS, "vkAllocateMemory(export DMA-BUF) failed: {vr}");

            let vr = unsafe { bind_img_mem(vk_dev, vk_image, vk_memory, 0) };
            assert_eq!(vr, VK_SUCCESS, "vkBindImageMemory failed: {vr}");

            let sub = VkImageSubresource {
                aspect_mask: VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT,
                mip_level: 0,
                array_layer: 0,
            };
            let mut layout = VkSubresourceLayout::default();
            unsafe { get_subresource_layout(vk_dev, vk_image, &sub, &mut layout) };
            assert!(
                layout.row_pitch >= (w as u64) * 4,
                "row_pitch={} too small for width={w}",
                layout.row_pitch
            );

            let mut mapped: *mut c_void = std::ptr::null_mut();
            let vr = unsafe { map_memory(vk_dev, vk_memory, 0, VK_WHOLE_SIZE, 0, &mut mapped) };
            assert_eq!(vr, VK_SUCCESS, "vkMapMemory failed: {vr}");
            assert!(!mapped.is_null());

            let row_bytes = (w as usize) * 4;
            unsafe {
                let base = (mapped as *mut u8).add(layout.offset as usize);
                for y in 0..h as usize {
                    let dst = base.add(y * layout.row_pitch as usize);
                    let src = bgra.as_ptr().add(y * row_bytes);
                    std::ptr::copy_nonoverlapping(src, dst, row_bytes);
                }
                unmap_memory(vk_dev, vk_memory);
            }

            let fd_info = VkMemoryGetFdInfoKHR {
                s_type: VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
                p_next: std::ptr::null(),
                memory: vk_memory,
                handle_type: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
            };
            let mut raw_fd: c_int = -1;
            let vr = unsafe { get_memory_fd(vk_dev, &fd_info, &mut raw_fd) };
            assert_eq!(vr, VK_SUCCESS, "vkGetMemoryFdKHR failed: {vr}");
            assert!(raw_fd >= 0);

            let frame = DmaBufFrame {
                fd: unsafe { OwnedFd::from_raw_fd(raw_fd) },
                width: w,
                height: h,
                format: DRM_FORMAT_XRGB8888,
                modifier: DRM_FORMAT_MOD_LINEAR,
                num_planes: 1,
                offsets: [layout.offset as u32, 0, 0, 0],
                pitches: [layout.row_pitch as u32, 0, 0, 0],
            };

            ExportedVkDmaBuf {
                _vk_lib: vk_lib,
                pw_lib,
                pw_device,
                vk_device: vk_dev,
                vk_image,
                vk_memory,
                destroy_image,
                free_memory,
                frame,
            }
        }

        #[test]
        fn test_dmabuf_zero_copy_encode_decode() {
            let _guard = DISABLE_TEST_LOCK.read().unwrap();
            assert!(
                is_available(),
                "PyroWave Vulkan library/GPU must be available for DMA-BUF zero-copy test"
            );

            // 1) 1280x720 I420 zero-copy DMA-BUF roundtrip (cold + warm frame).
            let (w, h) = (1280usize, 720usize);
            let bgra = make_synthetic_bgra(w, h);
            let exported = export_bgra_dmabuf(w as u32, h as u32, &bgra);

            let cfg = EncoderCfg::PyroWave(PyroWaveEncoderConfig {
                width: w,
                height: h,
                quality: 1.0,
                keyframe_interval: None,
                packet_boundary: None,
            });
            let mut enc = PyroWaveEncoder::new(cfg, false).expect("create I420 PyroWave encoder");
            assert!(
                enc.input_dmabuf(),
                "PyroWaveEncoder should advertise DMA-BUF support by default on Linux"
            );

            let vf1 = enc
                .encode_to_message(EncodeInput::DmaBuf(&exported.frame), 0)
                .expect("zero-copy DMA-BUF encode frame 1");
            let stats1 = enc.stats();
            let frames1 = match vf1.union {
                Some(video_frame::Union::Pyrowaves(p)) => p.frames,
                other => panic!("expected Pyrowaves VideoFrame, got {:?}", other),
            };
            assert!(!frames1.is_empty());

            let mut dec = PyroWaveDecoder::new().expect("create decoder");
            let mut rgb = ImageRgb::new(ImageFormat::ARGB, 1);
            let t_dec = Instant::now();
            let decoded = dec.decode(&frames1, &mut rgb, false).expect("decode DMA-BUF frame 1");
            let dec_us = t_dec.elapsed().as_micros();
            assert!(decoded);
            assert_eq!((rgb.w, rgb.h), (w, h));
            assert_eq!(dec.chroma(), Chroma::I420);

            let psnr1 = compute_psnr_argb(&bgra, &rgb.raw, w, h);
            println!(
                "[test_dmabuf_zero_copy_encode_decode] I420 frame1(cold) {w}x{h} encode={}us decode={}us bytes={} packets={} RGB_PSNR={:.2}dB",
                stats1.last_encode_us, dec_us, stats1.last_frame_bytes, stats1.last_packet_count, psnr1
            );
            assert!(
                psnr1 > 25.0,
                "expected DMA-BUF I420 frame1 RGB PSNR > 25 dB, got {:.2}",
                psnr1
            );

            // Second frame measures warm zero-copy encode latency and confirms fd reuse safety.
            let vf2 = enc
                .encode_to_message(EncodeInput::DmaBuf(&exported.frame), 33)
                .expect("zero-copy DMA-BUF encode frame 2");
            let stats2 = enc.stats();
            let frames2 = match vf2.union {
                Some(video_frame::Union::Pyrowaves(p)) => p.frames,
                other => panic!("expected Pyrowaves VideoFrame, got {:?}", other),
            };
            let t_dec2 = Instant::now();
            let decoded2 = dec.decode(&frames2, &mut rgb, false).expect("decode DMA-BUF frame 2");
            let dec2_us = t_dec2.elapsed().as_micros();
            assert!(decoded2);
            let psnr2 = compute_psnr_argb(&bgra, &rgb.raw, w, h);
            println!(
                "[test_dmabuf_zero_copy_encode_decode] I420 frame2(warm) {w}x{h} encode={}us decode={}us bytes={} packets={} RGB_PSNR={:.2}dB",
                stats2.last_encode_us, dec2_us, stats2.last_frame_bytes, stats2.last_packet_count, psnr2
            );
            assert!(
                psnr2 > 25.0,
                "expected DMA-BUF I420 frame2 RGB PSNR > 25 dB, got {:.2}",
                psnr2
            );
            assert!(enc.input_dmabuf());

            // 2) 640x360 I444 zero-copy DMA-BUF roundtrip.
            let (w444, h444) = (640usize, 360usize);
            let desktop = make_synthetic_i444_desktop(w444, h444);
            let exported444 = export_bgra_dmabuf(w444 as u32, h444 as u32, &desktop);
            let cfg444 = EncoderCfg::PyroWave(PyroWaveEncoderConfig {
                width: w444,
                height: h444,
                quality: 1.5,
                keyframe_interval: None,
                packet_boundary: None,
            });
            let mut enc444 =
                PyroWaveEncoder::new(cfg444, true).expect("create I444 PyroWave encoder");
            let vf444 = enc444
                .encode_to_message(EncodeInput::DmaBuf(&exported444.frame), 66)
                .expect("zero-copy DMA-BUF I444 encode");
            let stats444 = enc444.stats();
            let frames444 = match vf444.union {
                Some(video_frame::Union::Pyrowaves(p)) => p.frames,
                other => panic!("expected Pyrowaves VideoFrame, got {:?}", other),
            };
            let decoded444 = dec
                .decode(&frames444, &mut rgb, false)
                .expect("decode DMA-BUF I444");
            assert!(decoded444);
            assert_eq!((rgb.w, rgb.h), (w444, h444));
            assert_eq!(dec.chroma(), Chroma::I444);
            let psnr444 = compute_psnr_argb(&desktop, &rgb.raw, w444, h444);
            println!(
                "[test_dmabuf_zero_copy_encode_decode] I444 {w444}x{h444} encode={}us bytes={} packets={} RGB_PSNR={:.2}dB",
                stats444.last_encode_us, stats444.last_frame_bytes, stats444.last_packet_count, psnr444
            );
            assert!(
                psnr444 > 25.0,
                "expected DMA-BUF I444 RGB PSNR > 25 dB, got {:.2}",
                psnr444
            );
        }

        #[test]
        fn test_dmabuf_fallback_disables_passthrough() {
            let _guard = DISABLE_TEST_LOCK.read().unwrap();
            assert!(
                is_available(),
                "PyroWave Vulkan library/GPU must be available for DMA-BUF fallback test"
            );

            let (w, h) = (320usize, 240usize);
            let cfg = EncoderCfg::PyroWave(PyroWaveEncoderConfig {
                width: w,
                height: h,
                quality: 1.0,
                keyframe_interval: None,
                packet_boundary: None,
            });
            let mut enc = PyroWaveEncoder::new(cfg, false).expect("create PyroWave encoder");
            assert!(enc.input_dmabuf());

            // Open a benign fd (/dev/null) with an invalid DRM modifier so Vulkan import rejects it.
            let file = std::fs::File::open("/dev/null").expect("open /dev/null");
            let bad_frame = DmaBufFrame {
                fd: OwnedFd::from(file),
                width: w as u32,
                height: h as u32,
                format: DRM_FORMAT_XRGB8888,
                modifier: 0x00FF_FFFF_FFFF_FFFE,
                num_planes: 1,
                offsets: [0; 4],
                pitches: [(w * 4) as u32, 0, 0, 0],
            };

            let err = enc.encode_to_message(EncodeInput::DmaBuf(&bad_frame), 0);
            assert!(err.is_err(), "invalid DMA-BUF modifier must return error");
            assert!(
                !enc.input_dmabuf(),
                "failed external handle import must disable DMA-BUF passthrough"
            );

            // Subsequent CPU YUV upload on the same encoder must still succeed seamlessly.
            let yuvfmt = enc.yuvfmt();
            let yuv = bgra_to_i420(&make_synthetic_bgra(w, h), &yuvfmt);
            let vf = enc
                .encode_to_message(EncodeInput::YUV(&yuv), 33)
                .expect("CPU YUV fallback after DMA-BUF failure must succeed");
            assert!(matches!(vf.union, Some(video_frame::Union::Pyrowaves(_))));
        }
    }
}
