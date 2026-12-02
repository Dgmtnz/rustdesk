use crate::codec::{base_bitrate, EncoderApi, EncoderCfg};
use crate::common::GoogleImage;
use crate::pyrowave_dl::{self, *};
use crate::{EncodeInput, EncodeYuvFormat, ImageRgb, Pixfmt, STRIDE_ALIGN};
use base::message_proto::{Chroma, EncodedVideoFrame, EncodedVideoFrames, VideoFrame};
use hbb_common::{anyhow::anyhow, bail, bytes::Bytes, log, ResultType};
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

#[inline]
fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

/// Returns whether `libpyrowave-shared` is present, a Vulkan device can be initialized,
/// and PyroWave has not been disabled after a runtime failure.
pub fn is_available() -> bool {
    !PYROWAVE_RUNTIME_DISABLED.load(Ordering::Relaxed) && pyrowave_dl::probe_available()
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
        self.packet_boundary = Some(boundary.max(MIN_PACKET_BOUNDARY));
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
                bail!("pyrowave packet out of bounds: {} > {}", end, self.bitstream_buf.len());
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
            #[cfg(all(windows, feature = "vram"))]
            EncodeInput::Repeat => Ok(Self::create_video_frame(Vec::new())),
            EncodeInput::Texture(_) => {
                bail!("pyrowave cpu encoder does not accept raw texture input")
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

    fn set_quality(&mut self, ratio: f32) -> ResultType<()> {
        self.bitrate_kbps = Self::calc_bitrate_kbps(self.width, self.height, ratio);
        Ok(())
    }

    fn set_fps(&mut self, fps: u32) {
        PyroWaveEncoder::set_fps(self, fps);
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
    plane_y: Vec<u8>,
    plane_u: Vec<u8>,
    plane_v: Vec<u8>,
}

// SAFETY: PyroWaveDecoder exclusively owns its pyrowave_device and pyrowave_decoder handles.
unsafe impl Send for PyroWaveDecoder {}

impl Drop for PyroWaveDecoder {
    fn drop(&mut self) {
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
            plane_y: Vec::new(),
            plane_u: Vec::new(),
            plane_v: Vec::new(),
        })
    }

    pub fn chroma(&self) -> Chroma {
        if self.is_i444 {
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

    fn ensure_decoder(&mut self, width: usize, height: usize, is_i444: bool) -> ResultType<()> {
        if !self.decoder.is_null()
            && self.width == width
            && self.height == height
            && self.is_i444 == is_i444
        {
            return Ok(());
        }

        if width == 0 || height == 0 || width > MAX_DIM || height > MAX_DIM {
            bail!("invalid pyrowave frame dimensions: {width}x{height}");
        }
        if !is_i444 && (width % 2 != 0 || height % 2 != 0) {
            bail!("pyrowave I420 decoder requires even dimensions: {width}x{height}");
        }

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
        log::info!(
            "pyrowave decoder initialized: {width}x{height}, i444={is_i444}, fragment_path={}",
            self.fragment_path
        );
        Ok(())
    }

    /// Pushes PyroWave bitstream packets and decodes into `rgb` when ready.
    /// Returns `Ok(true)` if a frame was decoded into `rgb`, `Ok(false)` if more packets are needed.
    pub fn decode(
        &mut self,
        data: &[EncodedVideoFrame],
        rgb: &mut ImageRgb,
        allow_partial: bool,
    ) -> ResultType<bool> {
        if data.is_empty() {
            return Ok(false);
        }

        let mut saw_sequence_header = false;
        for frame in data {
            if let Some(hdr) = parse_sequence_header(&frame.data) {
                self.ensure_decoder(hdr.width as usize, hdr.height as usize, hdr.is_i444)?;
                saw_sequence_header = true;
                break;
            }
        }

        if self.decoder.is_null() {
            return Ok(false);
        }

        // On reliable ordered transport (allow_partial == false), reset sequence state when a new
        // start-of-frame header arrives so an encoder restart reusing sequence numbers never stalls.
        if !allow_partial && saw_sequence_header {
            unsafe { (self.lib.decoder_clear)(self.decoder) };
        }

        for frame in data {
            if frame.data.is_empty() {
                continue;
            }
            if let Some(hdr) = parse_sequence_header(&frame.data) {
                self.ensure_decoder(hdr.width as usize, hdr.height as usize, hdr.is_i444)?;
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
            return Ok(false);
        }

        let uv_w = if self.is_i444 {
            self.width
        } else {
            self.width / 2
        };
        let cpu_buf = pyrowave_cpu_buffer {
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
        };

        let res = unsafe {
            (self.lib.decoder_decode_cpu_buffer_synchronous)(self.decoder, &cpu_buf)
        };
        if res != PYROWAVE_SUCCESS {
            bail!("pyrowave_decoder_decode_cpu_buffer_synchronous failed: {res}");
        }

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

        Ok(true)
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
        if is_available() {
            assert_eq!(Encoder::negotiated_codec(), CodecFormat::PyroWave);

            // 2b) Runtime disable forces is_available() == false and Check renegotiates away from PyroWave.
            PYROWAVE_RUNTIME_DISABLED.store(true, Ordering::Relaxed);
            assert!(!is_available());
            Encoder::update(EncodingUpdate::Check);
            assert_ne!(
                Encoder::negotiated_codec(),
                CodecFormat::PyroWave,
                "runtime disable + Check must fall back away from PyroWave"
            );
            PYROWAVE_RUNTIME_DISABLED.store(false, Ordering::Relaxed);
            assert!(is_available());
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
}
