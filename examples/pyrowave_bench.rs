use base::message_proto::{video_frame, EncodedVideoFrame};
use hbb_common::{
    anyhow::{anyhow, bail, Context},
    bytes::Bytes,
    tokio::{
        self,
        io::{AsyncReadExt, AsyncWriteExt},
        net::{TcpListener, TcpStream, UdpSocket},
        sync::mpsc,
    },
    ResultType,
};
use librustdesk::pyrowave_udp::{
    PyroWaveUdpClient, PyroWaveUdpServer, MAX_DATAGRAM_BUF,
};
use scrap::{
    aom::{self, AomDecoder, AomEncoder, AomEncoderConfig},
    codec::{base_bitrate, EncoderApi, EncoderCfg},
    pyrowave::{self, PyroWaveDecoder, PyroWaveEncoder, PyroWaveEncoderConfig},
    vpxcodec::{
        self, VpxDecoder, VpxDecoderConfig, VpxEncoder, VpxEncoderConfig, VpxNoOutput,
        VpxVideoCodecId,
    },
    ARGBToI420, ARGBToI444, EncodeInput, EncodeYuvFormat, GoogleImage, ImageFormat, ImageRgb,
    Pixfmt,
};
use std::{
    cmp::Reverse,
    collections::BinaryHeap,
    net::{IpAddr, Ipv4Addr, SocketAddr},
    os::raw::c_int,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

const TARGET_FPS: u32 = 60;
const FRAME_INTERVAL_US: u64 = 1_000_000 / TARGET_FPS as u64; // 16_666 us

const PART_A_W: usize = 1920;
const PART_A_H: usize = 1080;
const PART_A_WARMUP: usize = 3;
const PART_A_WARM_FRAMES: usize = 30;
const PART_A_AV1_WARM_FRAMES: usize = 12;

const PART_B_W: usize = 1280;
const PART_B_H: usize = 720;
const PART_B_WARMUP: usize = 3;
const PART_B_FRAMES: usize = 40;

const TCP_MSS_BYTES: usize = 1200;
const TCP_HEADER_OVERHEAD_BYTES: usize = 40;
const UDP_IP_HEADER_OVERHEAD_BYTES: usize = 28;
const TOKEN_BUCKET_BURST_BYTES: f64 = 5120.0; // ~4 MTU packets

#[derive(Clone, Copy, Debug)]
struct Rect {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

impl Rect {
    fn full(w: usize, h: usize) -> Self {
        Self { x: 0, y: 0, w, h }
    }

    fn text_roi(w: usize, h: usize) -> Self {
        // Anchored inside the code-editor window with crisp 1px syntax-highlighted text.
        Self {
            x: (w * 5) / 100,
            y: (h * 12) / 100,
            w: (w * 52) / 100,
            h: (h * 78) / 100,
        }
    }
}

// ============================================================================
// Synthetic Desktop + Crisp 1px Text/UI Motion Generator
// ============================================================================

/// Compact 5x7 1px-stroke bitmap glyph lookup (rows are 5-bit masks, MSB = left pixel).
fn glyph_5x7(ch: u8) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        b'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        b'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        b'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        b'D' => [0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110],
        b'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        b'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        b'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        b'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        b'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        b'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        b'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        b'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        b'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        b'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        b'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        b'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        b'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        b'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        b'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        b'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        b'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        b'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        b'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        b'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        b'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        b'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        b'0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        b'1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        b'2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        b'3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        b'4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        b'5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        b'6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
        b'7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        b'8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        b'9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110],
        b'(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
        b')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
        b'{' => [0b00110, 0b00100, 0b00100, 0b01000, 0b00100, 0b00100, 0b00110],
        b'}' => [0b01100, 0b00100, 0b00100, 0b00010, 0b00100, 0b00100, 0b01100],
        b'[' => [0b01110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b01110],
        b']' => [0b01110, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01110],
        b':' => [0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000],
        b';' => [0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b01000],
        b'.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        b',' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00100, 0b00100, 0b01000],
        b'-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        b'_' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111],
        b'=' => [0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000],
        b'+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
        b'/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        b'*' => [0b00000, 0b10101, 0b01110, 0b11111, 0b01110, 0b10101, 0b00000],
        b'<' => [0b00010, 0b00100, 0b01000, 0b10000, 0b01000, 0b00100, 0b00010],
        b'>' => [0b01000, 0b00100, 0b00010, 0b00001, 0b00010, 0b00100, 0b01000],
        b'&' => [0b01100, 0b10010, 0b10100, 0b01000, 0b10101, 0b10010, 0b01101],
        b'"' => [0b01010, 0b01010, 0b01010, 0b00000, 0b00000, 0b00000, 0b00000],
        b'#' => [0b01010, 0b11111, 0b01010, 0b01010, 0b11111, 0b01010, 0b00000],
        b'!' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00000, 0b00100],
        _ => [0; 7],
    }
}

#[inline]
fn set_px(buf: &mut [u8], w: usize, h: usize, x: usize, y: usize, r: u8, g: u8, b: u8) {
    if x < w && y < h {
        let idx = (y * w + x) * 4;
        buf[idx] = b;
        buf[idx + 1] = g;
        buf[idx + 2] = r;
        buf[idx + 3] = 255;
    }
}

fn fill_rect(
    buf: &mut [u8],
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    rw: usize,
    rh: usize,
    r: u8,
    g: u8,
    b: u8,
) {
    let x1 = (x0 + rw).min(w);
    let y1 = (y0 + rh).min(h);
    for y in y0..y1 {
        let row = y * w * 4;
        for x in x0..x1 {
            let idx = row + x * 4;
            buf[idx] = b;
            buf[idx + 1] = g;
            buf[idx + 2] = r;
            buf[idx + 3] = 255;
        }
    }
}

fn draw_rect_border(
    buf: &mut [u8],
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    rw: usize,
    rh: usize,
    r: u8,
    g: u8,
    b: u8,
) {
    if rw == 0 || rh == 0 {
        return;
    }
    fill_rect(buf, w, h, x0, y0, rw, 1, r, g, b);
    fill_rect(buf, w, h, x0, y0 + rh - 1, rw, 1, r, g, b);
    fill_rect(buf, w, h, x0, y0, 1, rh, r, g, b);
    fill_rect(buf, w, h, x0 + rw - 1, y0, 1, rh, r, g, b);
}

#[allow(clippy::too_many_arguments)]
fn draw_text_clipped(
    buf: &mut [u8],
    w: usize,
    h: usize,
    clip: Rect,
    x0: isize,
    y0: isize,
    text: &str,
    r: u8,
    g: u8,
    b: u8,
) {
    let mut cx = x0;
    for byte in text.bytes() {
        let glyph = glyph_5x7(byte);
        for (gy, &mask) in glyph.iter().enumerate() {
            let py = y0 + gy as isize;
            if py < clip.y as isize || py >= (clip.y + clip.h) as isize {
                continue;
            }
            for gx in 0..5isize {
                if (mask & (1 << (4 - gx))) != 0 {
                    let px = cx + gx;
                    if px >= clip.x as isize && px < (clip.x + clip.w) as isize {
                        set_px(buf, w, h, px as usize, py as usize, r, g, b);
                    }
                }
            }
        }
        cx += 7; // 5px glyph + 2px spacing (1px-stroke crisp monospace)
    }
}

const CODE_LINES: &[(&str, &str, &str, &str)] = &[
    ("PUB FN ", "ENCODE_FRAME", "(INPUT: &DMABUF, PTS: I64)", " -> RESULT<VIDEOFRAME> {"),
    ("    LET ", "SUBBANDS", " = WAVELET_DWT_97(INPUT, LEVELS);", " // 4:4:4 CHROMA"),
    ("    FOR ", "BLK ", "IN 0..TOTAL_BLOCKS {", " // ZERO-COPY VULKAN COMPUTE"),
    ("        LET ", "QSTEP", " = RATE_CONTROL.COMPUTE_STEP(BLK, TARGET_MBPS);", ""),
    ("        IF ", "PACKET_LEN", " + BLK.BYTES > MTU_BOUNDARY {", " FLUSH_PACKET(); }"),
    ("        EMIT_COEFFS", "(BLK, QSTEP, &MUT BITSTREAM);", " // PROGRESSIVE BAND", ""),
    ("    }", " // END TILE LOOP: PSNR=42.8DB, LATENCY=1.4MS", "", ""),
    ("    LET ", "NONCE", " = SECRETBOX_NONCE(DIR_S2C, SEQ);", " // POLY1305 AEAD"),
    ("    SEND_UDP_MTU", "(SOCKET, SESSION_ID, &NONCE, &PAYLOAD)?;", "", ""),
    ("    METRICS.RECORD", "(SEQ, BYTES, ELAPSED_US);", " // 60 FPS TELEMETRY", ""),
    ("    ASSERT_EQ!", "(CHROMA, CHROMA::I444);", " // CRISP 1PX COLOR TEXT", ""),
    ("}", " // RUSTDESK PYROWAVE TRANSPORT BENCHMARK", "", ""),
];

fn generate_desktop_frame(w: usize, h: usize, frame_idx: usize) -> Vec<u8> {
    let mut bgra = vec![0u8; w * h * 4];

    // 1) Smooth desktop wallpaper gradient + subtle geometric grid
    let shift = (frame_idx * 3) as usize;
    for y in 0..h {
        let gy = (y * 255 / h.max(1)) as u8;
        let row = y * w * 4;
        for x in 0..w {
            let gx = (x * 255 / w.max(1)) as u8;
            let wave = (((x + shift) / 64 + (y / 64)) & 1) as u8 * 8;
            let b = (44u16 + (gx as u16 * 50 / 255) + wave as u16).min(255) as u8;
            let g = (30u16 + (gy as u16 * 42 / 255) + (wave / 2) as u16).min(255) as u8;
            let r = (24u16 + (((gx as u16 + gy as u16) * 28) / 510)).min(255) as u8;
            let idx = row + x * 4;
            bgra[idx] = b;
            bgra[idx + 1] = g;
            bgra[idx + 2] = r;
            bgra[idx + 3] = 255;
        }
    }

    // 2) Top desktop status bar
    let bar_h = (h / 34).max(22);
    fill_rect(&mut bgra, w, h, 0, 0, w, bar_h, 24, 28, 38);
    fill_rect(&mut bgra, w, h, 0, bar_h - 1, w, 1, 68, 86, 118);
    let status = format!(
        "RUSTDESK BENCH  {}X{} @ 60FPS  FRAME {:03}  VULKAN RADV  4:4:4 TEXT TEST",
        w, h, frame_idx
    );
    draw_text_clipped(
        &mut bgra,
        w,
        h,
        Rect::full(w, bar_h),
        14,
        (bar_h.saturating_sub(7) / 2) as isize,
        &status,
        225,
        235,
        248,
    );

    // 3) Code-editor / terminal window containing Text-ROI (dark + light split panes, scrolling 1px text)
    let roi = Rect::text_roi(w, h);
    let win_x = roi.x.saturating_sub(14);
    let win_y = roi.y.saturating_sub(32);
    let win_w = (roi.w + 28).min(w.saturating_sub(win_x));
    let win_h = (roi.h + 46).min(h.saturating_sub(win_y));

    // Title bar & window chrome
    fill_rect(&mut bgra, w, h, win_x, win_y, win_w, 26, 36, 78, 152);
    draw_text_clipped(
        &mut bgra,
        w,
        h,
        Rect {
            x: win_x,
            y: win_y,
            w: win_w,
            h: 26,
        },
        (win_x + 12) as isize,
        (win_y + 9) as isize,
        "EDITOR: PYROWAVE_TRANSPORT.RS [SCROLLING 1PX SYNTAX TEXT]",
        245,
        248,
        255,
    );

    let split_y = roi.y + roi.h * 58 / 100;
    // Dark theme top pane
    fill_rect(
        &mut bgra,
        w,
        h,
        win_x,
        win_y + 26,
        win_w,
        split_y.saturating_sub(win_y + 26),
        20,
        24,
        32,
    );
    // Light theme bottom pane (high-contrast red/blue/green text on white strongly tests 4:4:4 vs 4:2:0!)
    fill_rect(
        &mut bgra,
        w,
        h,
        win_x,
        split_y,
        win_w,
        (win_y + win_h).saturating_sub(split_y),
        244,
        246,
        250,
    );
    // Thin 1px pane separator & gutter line
    fill_rect(&mut bgra, w, h, win_x, split_y, win_w, 1, 80, 120, 210);
    let gutter_x = roi.x + 38;
    fill_rect(&mut bgra, w, h, gutter_x, roi.y, 1, roi.h, 70, 82, 104);
    draw_rect_border(&mut bgra, w, h, win_x, win_y, win_w, win_h, 96, 128, 192);

    // Subtle 1px column ruler lines inside editor
    for col in [roi.x + 260, roi.x + 520, roi.x + 780] {
        if col < roi.x + roi.w {
            fill_rect(&mut bgra, w, h, col, roi.y, 1, roi.h, 42, 48, 62);
        }
    }

    // Active line highlight bar moving vertically with scroll
    let line_h = 13usize;
    let scroll_px = frame_idx * 2;
    let dark_clip = Rect {
        x: roi.x,
        y: roi.y,
        w: roi.w,
        h: split_y.saturating_sub(roi.y + 2),
    };
    let light_clip = Rect {
        x: roi.x,
        y: split_y + 3,
        w: roi.w,
        h: (roi.y + roi.h).saturating_sub(split_y + 3),
    };

    let active_row = (frame_idx / 2) % 16;
    let active_y = dark_clip.y + ((active_row * line_h) % dark_clip.h.max(1));
    if active_y + line_h < dark_clip.y + dark_clip.h {
        fill_rect(&mut bgra, w, h, roi.x, active_y, roi.w, line_h, 34, 42, 60);
    }

    // Render scrolling high-contrast colored 1px text in dark pane
    let num_dark_lines = dark_clip.h / line_h + 3;
    let line_offset = scroll_px / line_h;
    let sub_px = (scroll_px % line_h) as isize;
    for i in 0..num_dark_lines {
        let logical_line = i + line_offset;
        let py = dark_clip.y as isize + (i * line_h) as isize - sub_px;
        let ln_str = format!("{:03}", (logical_line % 999) + 1);
        draw_text_clipped(
            &mut bgra,
            w,
            h,
            dark_clip,
            (roi.x + 4) as isize,
            py,
            &ln_str,
            125,
            138,
            165,
        );
        let (kw, ident, body, comment) = CODE_LINES[logical_line % CODE_LINES.len()];
        let mut tx = (gutter_x + 8) as isize;
        // Saturated syntax colors on dark background
        draw_text_clipped(&mut bgra, w, h, dark_clip, tx, py, kw, 240, 62, 92);
        tx += (kw.len() * 7) as isize;
        draw_text_clipped(&mut bgra, w, h, dark_clip, tx, py, ident, 38, 224, 240);
        tx += (ident.len() * 7) as isize;
        draw_text_clipped(&mut bgra, w, h, dark_clip, tx, py, body, 245, 224, 62);
        tx += (body.len() * 7) as isize;
        draw_text_clipped(&mut bgra, w, h, dark_clip, tx, py, comment, 62, 235, 118);
    }

    // Blinking cursor in dark pane
    if (frame_idx / 4) % 2 == 0 {
        let cur_x = gutter_x + 12 + ((frame_idx * 7) % (roi.w.saturating_sub(80).max(1)));
        let cur_y = active_y.min(dark_clip.y + dark_clip.h.saturating_sub(10));
        fill_rect(&mut bgra, w, h, cur_x, cur_y, 2, 10, 255, 70, 210);
    }

    // Render scrolling high-contrast saturated 1px text in light pane (terminal / diff view)
    let num_light_lines = light_clip.h / line_h + 3;
    for i in 0..num_light_lines {
        let logical_line = i + line_offset + 5;
        let py = light_clip.y as isize + (i * line_h) as isize - sub_px;
        let tag = if logical_line % 3 == 0 {
            "+DIFF"
        } else if logical_line % 3 == 1 {
            "-LOSS"
        } else {
            " INFO"
        };
        let (tr, tg, tb) = match logical_line % 3 {
            0 => (16, 148, 44),
            1 => (218, 24, 38),
            _ => (22, 68, 215),
        };
        draw_text_clipped(
            &mut bgra,
            w,
            h,
            light_clip,
            (roi.x + 2) as isize,
            py,
            tag,
            tr,
            tg,
            tb,
        );
        let (_, ident, body, _) = CODE_LINES[logical_line % CODE_LINES.len()];
        let detail = format!(
            "F{:03} {} {} [RTT={:02}MS]",
            frame_idx,
            ident,
            body,
            (logical_line * 7) % 150
        );
        draw_text_clipped(
            &mut bgra,
            w,
            h,
            light_clip,
            (gutter_x + 8) as isize,
            py,
            &detail,
            tr,
            tg,
            tb,
        );
    }

    // 4) Moving animated UI panel on the right half (gradients, 1px grid, live waveform, moving block)
    let right_x0 = win_x + win_w + 24;
    let avail_w = w.saturating_sub(right_x0 + 24);
    let panel_w = (avail_w * 78 / 100).max(240).min(avail_w);
    let panel_h = (h * 56 / 100).max(220);
    let travel_x = avail_w.saturating_sub(panel_w).max(1);
    let travel_y = h
        .saturating_sub(bar_h + panel_h + 48)
        .max(1);

    let px = right_x0 + ((frame_idx * 9) % travel_x);
    let phase = (frame_idx as f64) * 0.22;
    let py = bar_h + 24 + (((phase.sin() * 0.5 + 0.5) * travel_y as f64) as usize);

    // Panel body + title bar
    fill_rect(&mut bgra, w, h, px, py, panel_w, 24, 52, 42, 112);
    fill_rect(&mut bgra, w, h, px, py + 24, panel_w, panel_h - 24, 26, 30, 40);
    draw_rect_border(&mut bgra, w, h, px, py, panel_w, panel_h, 190, 145, 255);
    draw_text_clipped(
        &mut bgra,
        w,
        h,
        Rect {
            x: px,
            y: py,
            w: panel_w,
            h: 24,
        },
        (px + 8) as isize,
        (py + 8) as isize,
        "GPU TELEMETRY + MOTION",
        250,
        245,
        255,
    );

    // Smooth color gradient box inside moving panel
    let grad_x = px + 14;
    let grad_y = py + 36;
    let grad_w = panel_w.saturating_sub(28);
    let grad_h = (panel_h * 34 / 100).max(60);
    for dy in 0..grad_h {
        let y = grad_y + dy;
        if y >= h {
            break;
        }
        for dx in 0..grad_w {
            let x = grad_x + dx;
            if x >= w {
                break;
            }
            let r = (((dx + frame_idx * 6) % grad_w.max(1)) * 255 / grad_w.max(1)) as u8;
            let g = (dy * 255 / grad_h.max(1)) as u8;
            let b = 255u8.saturating_sub(r / 2);
            set_px(&mut bgra, w, h, x, y, r, g, b);
        }
    }
    draw_rect_border(&mut bgra, w, h, grad_x, grad_y, grad_w, grad_h, 230, 230, 240);

    // Thin 1px oscilloscope grid + animated multi-color waveforms
    let plot_x = grad_x;
    let plot_y = grad_y + grad_h + 16;
    let plot_w = grad_w;
    let plot_h = (py + panel_h).saturating_sub(plot_y + 18);
    if plot_w > 16 && plot_h > 24 {
        fill_rect(&mut bgra, w, h, plot_x, plot_y, plot_w, plot_h, 14, 18, 24);
        // 1px grid lines every 24 px
        let mut gx = plot_x + 24;
        while gx < plot_x + plot_w {
            fill_rect(&mut bgra, w, h, gx, plot_y, 1, plot_h, 38, 52, 68);
            gx += 24;
        }
        let mut gy = plot_y + 20;
        while gy < plot_y + plot_h {
            fill_rect(&mut bgra, w, h, plot_x, gy, plot_w, 1, 38, 52, 68);
            gy += 20;
        }
        draw_rect_border(&mut bgra, w, h, plot_x, plot_y, plot_w, plot_h, 88, 112, 142);

        // Two crisp 1px-thick moving sine/triangle traces in vivid cyan & red-orange
        let mid_y = plot_y + plot_h / 2;
        let amp = (plot_h as f64) * 0.38;
        for dx in 0..plot_w {
            let t = (dx as f64) * 0.045 + (frame_idx as f64) * 0.35;
            let y1 = (mid_y as f64 + t.sin() * amp).round() as usize;
            let y2 = (mid_y as f64 + (t * 1.7 + 1.1).cos() * (amp * 0.72)).round() as usize;
            set_px(&mut bgra, w, h, plot_x + dx, y1, 30, 235, 245);
            set_px(&mut bgra, w, h, plot_x + dx, y2, 248, 72, 54);
        }
    }

    bgra
}

// ============================================================================
// Metrics, Conversion, and Stats Helpers
// ============================================================================

fn compute_psnr_bgra_rect(a: &[u8], b: &[u8], w: usize, rect: Rect) -> f64 {
    let mut sum_sq: u64 = 0;
    for y in rect.y..(rect.y + rect.h) {
        let row_off = y * w * 4;
        for x in rect.x..(rect.x + rect.w) {
            let idx = row_off + x * 4;
            let db = a[idx] as i32 - b[idx] as i32;
            let dg = a[idx + 1] as i32 - b[idx + 1] as i32;
            let dr = a[idx + 2] as i32 - b[idx + 2] as i32;
            sum_sq += (db * db + dg * dg + dr * dr) as u64;
        }
    }
    let samples = (rect.w * rect.h * 3) as f64;
    let mse = sum_sq as f64 / samples;
    if mse <= 1e-12 {
        99.99
    } else {
        10.0 * (255.0 * 255.0 / mse).log10()
    }
}

fn percentile(values: &[f64], p: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    if sorted.len() == 1 {
        return sorted[0];
    }
    let rank = (p.clamp(0.0, 100.0) / 100.0) * (sorted.len() - 1) as f64;
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    let frac = rank - lo as f64;
    sorted[lo] + (sorted[hi] - sorted[lo]) * frac
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}

fn convert_bgra_to_yuv(bgra: &[u8], fmt: &EncodeYuvFormat, yuv: &mut Vec<u8>) -> ResultType<()> {
    match fmt.pixfmt {
        Pixfmt::I420 => {
            let stride_y = fmt.stride[0];
            let stride_uv = fmt.stride[1];
            let needed = (fmt.v + stride_uv * (fmt.h / 2)).max(fmt.h * stride_y * 2);
            if yuv.len() < needed {
                yuv.resize(needed, 0);
            }
            let res = unsafe {
                ARGBToI420(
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
            if res != 0 {
                bail!("ARGBToI420 failed: {res}");
            }
        }
        Pixfmt::I444 => {
            let stride_y = fmt.stride[0];
            let stride_u = fmt.stride[1];
            let stride_v = fmt.stride[2];
            let needed = fmt.v + stride_v * fmt.h;
            if yuv.len() < needed {
                yuv.resize(needed, 0);
            }
            let res = unsafe {
                ARGBToI444(
                    bgra.as_ptr(),
                    (fmt.w * 4) as c_int,
                    yuv.as_mut_ptr(),
                    stride_y as c_int,
                    yuv[fmt.u..].as_mut_ptr(),
                    stride_u as c_int,
                    yuv[fmt.v..].as_mut_ptr(),
                    stride_v as c_int,
                    fmt.w as c_int,
                    fmt.h as c_int,
                )
            };
            if res != 0 {
                bail!("ARGBToI444 failed: {res}");
            }
        }
        other => bail!("unsupported yuvfmt pixfmt: {other:?}"),
    }
    Ok(())
}

fn set_pyrowave_bitrate_kbps(kbps: u32) {
    std::env::set_var("RUSTDESK_PYROWAVE_BITRATE_KBPS", kbps.to_string());
}

fn clear_pyrowave_bitrate_override() {
    std::env::remove_var("RUSTDESK_PYROWAVE_BITRATE_KBPS");
}

fn decode_vpx_frames(
    dec: &mut VpxDecoder,
    frames: &[EncodedVideoFrame],
    rgb: &mut ImageRgb,
) -> ResultType<bool> {
    let mut last_frame = vpxcodec::Image::new();
    for pkt in frames {
        for img in dec.decode(&pkt.data)? {
            drop(last_frame);
            last_frame = img;
        }
    }
    for img in dec.flush()? {
        drop(last_frame);
        last_frame = img;
    }
    if last_frame.is_null() {
        Ok(false)
    } else {
        last_frame.to(rgb);
        Ok(true)
    }
}

fn decode_aom_frames(
    dec: &mut AomDecoder,
    frames: &[EncodedVideoFrame],
    rgb: &mut ImageRgb,
) -> ResultType<bool> {
    let mut last_frame = aom::Image::new();
    for pkt in frames {
        for img in dec.decode(&pkt.data)? {
            drop(last_frame);
            last_frame = img;
        }
    }
    for img in dec.flush()? {
        drop(last_frame);
        last_frame = img;
    }
    if last_frame.is_null() {
        Ok(false)
    } else {
        last_frame.to(rgb);
        Ok(true)
    }
}

// ============================================================================
// Vulkan DRM-Modifier DMA-BUF Exporter (Linux + drm)
// ============================================================================

#[cfg(all(target_os = "linux", feature = "drm"))]
mod dmabuf_export {
    use super::*;
    use scrap::pyrowave_dl::{self, *};
    use scrap::DmaBufFrame;
    use std::ffi::CStr;
    use std::os::raw::{c_char, c_void};
    use std::os::unix::io::{FromRawFd, OwnedFd};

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
    const DRM_FORMAT_XRGB8888: u32 = 0x3432_5258;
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

    type FnGetInstanceProcAddr = unsafe extern "C" fn(VkInstance, *const c_char) -> *const c_void;
    type FnGetDeviceProcAddr = unsafe extern "C" fn(VkDevice, *const c_char) -> *const c_void;
    type FnGetPhysMemProps =
        unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties);
    type FnCreateImage =
        unsafe extern "C" fn(VkDevice, *const VkImageCreateInfo, *const c_void, *mut VkImage) -> i32;
    type FnDestroyImage = unsafe extern "C" fn(VkDevice, VkImage, *const c_void);
    type FnGetImageMemReqs = unsafe extern "C" fn(VkDevice, VkImage, *mut VkMemoryRequirements);
    type FnAllocateMemory =
        unsafe extern "C" fn(VkDevice, *const VkMemoryAllocateInfo, *const c_void, *mut u64) -> i32;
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

    pub struct ExportedVkDmaBuf {
        _vk_lib: hbb_common::libloading::Library,
        pw_lib: &'static PyroWaveLib,
        pw_device: pyrowave_device,
        vk_device: VkDevice,
        vk_image: VkImage,
        vk_memory: u64,
        mapped: *mut u8,
        offset: usize,
        row_pitch: usize,
        width: usize,
        height: usize,
        unmap_memory: FnUnmapMemory,
        destroy_image: FnDestroyImage,
        free_memory: FnFreeMemory,
        pub frame: DmaBufFrame,
    }

    impl Drop for ExportedVkDmaBuf {
        fn drop(&mut self) {
            unsafe {
                if !self.mapped.is_null() {
                    (self.unmap_memory)(self.vk_device, self.vk_memory);
                    self.mapped = std::ptr::null_mut();
                }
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
    ) -> ResultType<T> {
        let ptr = get_dev_proc(dev, name.as_ptr());
        if ptr.is_null() {
            bail!("missing Vulkan device proc {:?}", name.to_str());
        }
        Ok(std::mem::transmute_copy(&ptr))
    }

    impl ExportedVkDmaBuf {
        pub fn new(w: u32, h: u32) -> ResultType<Self> {
            let pw_lib =
                pyrowave_dl::load().ok_or_else(|| anyhow!("libpyrowave-shared not loaded"))?;
            let mut pw_device: pyrowave_device = std::ptr::null_mut();
            let res = unsafe { (pw_lib.create_default_device)(&mut pw_device) };
            if res != PYROWAVE_SUCCESS || pw_device.is_null() {
                bail!("exporter pyrowave_create_default_device failed: {res}");
            }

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
            if vk_inst.is_null() || vk_phys.is_null() || vk_dev.is_null() {
                unsafe { (pw_lib.device_destroy)(pw_device) };
                bail!("failed to query Vulkan handles from PyroWave device");
            }

            let vk_lib = unsafe { hbb_common::libloading::Library::new("libvulkan.so.1") }
                .context("dlopen libvulkan.so.1")?;
            let get_inst_proc: FnGetInstanceProcAddr = unsafe {
                *vk_lib
                    .get(b"vkGetInstanceProcAddr\0")
                    .context("vkGetInstanceProcAddr")?
            };
            let get_dev_proc: FnGetDeviceProcAddr = unsafe {
                *vk_lib
                    .get(b"vkGetDeviceProcAddr\0")
                    .context("vkGetDeviceProcAddr")?
            };

            let get_phys_mem_props: FnGetPhysMemProps = unsafe {
                let p = get_inst_proc(
                    vk_inst,
                    CStr::from_bytes_with_nul(b"vkGetPhysicalDeviceMemoryProperties\0")
                        .unwrap()
                        .as_ptr(),
                );
                if p.is_null() {
                    bail!("missing vkGetPhysicalDeviceMemoryProperties");
                }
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
                    )?,
                    load_dev_proc::<FnDestroyImage>(
                        get_dev_proc,
                        vk_dev,
                        CStr::from_bytes_with_nul(b"vkDestroyImage\0").unwrap(),
                    )?,
                    load_dev_proc::<FnGetImageMemReqs>(
                        get_dev_proc,
                        vk_dev,
                        CStr::from_bytes_with_nul(b"vkGetImageMemoryRequirements\0").unwrap(),
                    )?,
                    load_dev_proc::<FnAllocateMemory>(
                        get_dev_proc,
                        vk_dev,
                        CStr::from_bytes_with_nul(b"vkAllocateMemory\0").unwrap(),
                    )?,
                    load_dev_proc::<FnFreeMemory>(
                        get_dev_proc,
                        vk_dev,
                        CStr::from_bytes_with_nul(b"vkFreeMemory\0").unwrap(),
                    )?,
                    load_dev_proc::<FnBindImageMemory>(
                        get_dev_proc,
                        vk_dev,
                        CStr::from_bytes_with_nul(b"vkBindImageMemory\0").unwrap(),
                    )?,
                    load_dev_proc::<FnMapMemory>(
                        get_dev_proc,
                        vk_dev,
                        CStr::from_bytes_with_nul(b"vkMapMemory\0").unwrap(),
                    )?,
                    load_dev_proc::<FnUnmapMemory>(
                        get_dev_proc,
                        vk_dev,
                        CStr::from_bytes_with_nul(b"vkUnmapMemory\0").unwrap(),
                    )?,
                    load_dev_proc::<FnGetImageSubresourceLayout>(
                        get_dev_proc,
                        vk_dev,
                        CStr::from_bytes_with_nul(b"vkGetImageSubresourceLayout\0").unwrap(),
                    )?,
                    load_dev_proc::<FnGetMemoryFdKHR>(
                        get_dev_proc,
                        vk_dev,
                        CStr::from_bytes_with_nul(b"vkGetMemoryFdKHR\0").unwrap(),
                    )?,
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
            if vr != VK_SUCCESS {
                bail!("vkCreateImage(DRM_FORMAT_MOD_LINEAR) failed: {vr}");
            }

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
                .ok_or_else(|| anyhow!("no host-visible coherent memory type for DMA-BUF"))?;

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
            if vr != VK_SUCCESS {
                bail!("vkAllocateMemory(export DMA-BUF) failed: {vr}");
            }

            let vr = unsafe { bind_img_mem(vk_dev, vk_image, vk_memory, 0) };
            if vr != VK_SUCCESS {
                bail!("vkBindImageMemory failed: {vr}");
            }

            let sub = VkImageSubresource {
                aspect_mask: VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT,
                mip_level: 0,
                array_layer: 0,
            };
            let mut layout = VkSubresourceLayout::default();
            unsafe { get_subresource_layout(vk_dev, vk_image, &sub, &mut layout) };

            let mut mapped_raw: *mut c_void = std::ptr::null_mut();
            let vr = unsafe { map_memory(vk_dev, vk_memory, 0, VK_WHOLE_SIZE, 0, &mut mapped_raw) };
            if vr != VK_SUCCESS || mapped_raw.is_null() {
                bail!("vkMapMemory failed: {vr}");
            }

            let fd_info = VkMemoryGetFdInfoKHR {
                s_type: VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
                p_next: std::ptr::null(),
                memory: vk_memory,
                handle_type: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
            };
            let mut raw_fd: c_int = -1;
            let vr = unsafe { get_memory_fd(vk_dev, &fd_info, &mut raw_fd) };
            if vr != VK_SUCCESS || raw_fd < 0 {
                bail!("vkGetMemoryFdKHR failed: {vr}");
            }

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

            Ok(Self {
                _vk_lib: vk_lib,
                pw_lib,
                pw_device,
                vk_device: vk_dev,
                vk_image,
                vk_memory,
                mapped: mapped_raw as *mut u8,
                offset: layout.offset as usize,
                row_pitch: layout.row_pitch as usize,
                width: w as usize,
                height: h as usize,
                unmap_memory,
                destroy_image,
                free_memory,
                frame,
            })
        }

        pub fn write_bgra(&self, bgra: &[u8]) {
            let row_bytes = self.width * 4;
            debug_assert_eq!(bgra.len(), row_bytes * self.height);
            unsafe {
                let base = self.mapped.add(self.offset);
                for y in 0..self.height {
                    std::ptr::copy_nonoverlapping(
                        bgra.as_ptr().add(y * row_bytes),
                        base.add(y * self.row_pitch),
                        row_bytes,
                    );
                }
            }
        }
    }
}

// ============================================================================
// Part A: Codec Pipeline Benchmark (1920x1080 @ 60 fps)
// ============================================================================

struct PartARow {
    codec: String,
    chroma: &'static str,
    target_mbps: u32,
    actual_mbps: f64,
    yuv_p50_ms: Option<f64>,
    enc_p50_ms: f64,
    enc_p95_ms: f64,
    dec_p50_ms: f64,
    dec_p95_ms: f64,
    full_psnr_db: f64,
    roi_psnr_db: f64,
}

fn bench_pyrowave_cpu(
    frames: &[Vec<u8>],
    w: usize,
    h: usize,
    roi: Rect,
    i444: bool,
    target_mbps: u32,
) -> ResultType<PartARow> {
    set_pyrowave_bitrate_kbps(target_mbps * 1000);
    let cfg = EncoderCfg::PyroWave(PyroWaveEncoderConfig {
        width: w,
        height: h,
        quality: 1.0,
        keyframe_interval: None,
        packet_boundary: None,
    });
    let mut enc = PyroWaveEncoder::new(cfg, i444)?;
    enc.set_fps(TARGET_FPS);
    clear_pyrowave_bitrate_override();

    let yuvfmt = enc.yuvfmt();
    let mut yuv = Vec::new();
    let mut dec = PyroWaveDecoder::new()?;
    let mut rgb = ImageRgb::new(ImageFormat::ARGB, 1);

    let full_rect = Rect::full(w, h);
    let mut yuv_ms = Vec::with_capacity(PART_A_WARM_FRAMES);
    let mut enc_ms = Vec::with_capacity(PART_A_WARM_FRAMES);
    let mut dec_ms = Vec::with_capacity(PART_A_WARM_FRAMES);
    let mut full_psnrs = Vec::with_capacity(PART_A_WARM_FRAMES);
    let mut roi_psnrs = Vec::with_capacity(PART_A_WARM_FRAMES);
    let mut total_bytes: usize = 0;

    for (idx, bgra) in frames
        .iter()
        .take(PART_A_WARMUP + PART_A_WARM_FRAMES)
        .enumerate()
    {
        let pts = (idx as i64 * 1000) / TARGET_FPS as i64;
        let t_yuv = Instant::now();
        convert_bgra_to_yuv(bgra, &yuvfmt, &mut yuv)?;
        let dt_yuv = t_yuv.elapsed().as_secs_f64() * 1000.0;

        let t_enc = Instant::now();
        let vf = enc.encode_to_message(EncodeInput::YUV(&yuv), pts)?;
        let dt_enc = t_enc.elapsed().as_secs_f64() * 1000.0;

        let pkts = match vf.union {
            Some(video_frame::Union::Pyrowaves(p)) => p.frames,
            other => bail!("unexpected PyroWave output: {other:?}"),
        };
        let frame_bytes: usize = pkts.iter().map(|p| p.data.len()).sum();

        let t_dec = Instant::now();
        let decoded = dec.decode(&pkts, &mut rgb, false)?;
        let dt_dec = t_dec.elapsed().as_secs_f64() * 1000.0;
        if !decoded {
            bail!("PyroWave CPU decode returned false on frame {idx}");
        }

        if idx >= PART_A_WARMUP {
            yuv_ms.push(dt_yuv);
            enc_ms.push(dt_enc);
            dec_ms.push(dt_dec);
            total_bytes += frame_bytes;
            full_psnrs.push(compute_psnr_bgra_rect(bgra, &rgb.raw, w, full_rect));
            roi_psnrs.push(compute_psnr_bgra_rect(bgra, &rgb.raw, w, roi));
        }
    }

    let actual_mbps = (total_bytes as f64 * 8.0) / (PART_A_WARM_FRAMES as f64 / TARGET_FPS as f64) / 1e6;
    Ok(PartARow {
        codec: "PyroWave CPU".to_string(),
        chroma: if i444 { "I444" } else { "I420" },
        target_mbps,
        actual_mbps,
        yuv_p50_ms: Some(percentile(&yuv_ms, 50.0)),
        enc_p50_ms: percentile(&enc_ms, 50.0),
        enc_p95_ms: percentile(&enc_ms, 95.0),
        dec_p50_ms: percentile(&dec_ms, 50.0),
        dec_p95_ms: percentile(&dec_ms, 95.0),
        full_psnr_db: mean(&full_psnrs),
        roi_psnr_db: mean(&roi_psnrs),
    })
}

#[cfg(all(target_os = "linux", feature = "drm"))]
fn bench_pyrowave_dmabuf(
    frames: &[Vec<u8>],
    w: usize,
    h: usize,
    roi: Rect,
    i444: bool,
    target_mbps: u32,
) -> ResultType<PartARow> {
    let exported = dmabuf_export::ExportedVkDmaBuf::new(w as u32, h as u32)?;

    set_pyrowave_bitrate_kbps(target_mbps * 1000);
    let cfg = EncoderCfg::PyroWave(PyroWaveEncoderConfig {
        width: w,
        height: h,
        quality: 1.0,
        keyframe_interval: None,
        packet_boundary: None,
    });
    let mut enc = PyroWaveEncoder::new(cfg, i444)?;
    enc.set_fps(TARGET_FPS);
    clear_pyrowave_bitrate_override();

    let mut dec = PyroWaveDecoder::new()?;
    let mut rgb = ImageRgb::new(ImageFormat::ARGB, 1);

    let full_rect = Rect::full(w, h);
    let mut enc_ms = Vec::with_capacity(PART_A_WARM_FRAMES);
    let mut dec_ms = Vec::with_capacity(PART_A_WARM_FRAMES);
    let mut full_psnrs = Vec::with_capacity(PART_A_WARM_FRAMES);
    let mut roi_psnrs = Vec::with_capacity(PART_A_WARM_FRAMES);
    let mut total_bytes: usize = 0;

    for (idx, bgra) in frames
        .iter()
        .take(PART_A_WARMUP + PART_A_WARM_FRAMES)
        .enumerate()
    {
        // Populate compositor scanout buffer before starting zero-copy encode timer.
        exported.write_bgra(bgra);
        let pts = (idx as i64 * 1000) / TARGET_FPS as i64;

        let t_enc = Instant::now();
        let vf = enc.encode_to_message(EncodeInput::DmaBuf(&exported.frame), pts)?;
        let dt_enc = t_enc.elapsed().as_secs_f64() * 1000.0;

        let pkts = match vf.union {
            Some(video_frame::Union::Pyrowaves(p)) => p.frames,
            other => bail!("unexpected PyroWave DMA-BUF output: {other:?}"),
        };
        let frame_bytes: usize = pkts.iter().map(|p| p.data.len()).sum();

        let t_dec = Instant::now();
        let decoded = dec.decode(&pkts, &mut rgb, false)?;
        let dt_dec = t_dec.elapsed().as_secs_f64() * 1000.0;
        if !decoded {
            bail!("PyroWave DMA-BUF decode returned false on frame {idx}");
        }

        if idx >= PART_A_WARMUP {
            enc_ms.push(dt_enc);
            dec_ms.push(dt_dec);
            total_bytes += frame_bytes;
            full_psnrs.push(compute_psnr_bgra_rect(bgra, &rgb.raw, w, full_rect));
            roi_psnrs.push(compute_psnr_bgra_rect(bgra, &rgb.raw, w, roi));
        }
    }

    let actual_mbps = (total_bytes as f64 * 8.0) / (PART_A_WARM_FRAMES as f64 / TARGET_FPS as f64) / 1e6;
    Ok(PartARow {
        codec: "PyroWave DMA-BUF".to_string(),
        chroma: if i444 { "I444" } else { "I420" },
        target_mbps,
        actual_mbps,
        yuv_p50_ms: None,
        enc_p50_ms: percentile(&enc_ms, 50.0),
        enc_p95_ms: percentile(&enc_ms, 95.0),
        dec_p50_ms: percentile(&dec_ms, 50.0),
        dec_p95_ms: percentile(&dec_ms, 95.0),
        full_psnr_db: mean(&full_psnrs),
        roi_psnr_db: mean(&roi_psnrs),
    })
}

fn bench_vp9(
    frames: &[Vec<u8>],
    w: usize,
    h: usize,
    roi: Rect,
    i444: bool,
    target_mbps: u32,
) -> ResultType<PartARow> {
    let quality = (target_mbps as f32 * 1000.0) / base_bitrate(w as u32, h as u32) as f32;
    let cfg = EncoderCfg::VPX(VpxEncoderConfig {
        width: w as u32,
        height: h as u32,
        quality,
        codec: VpxVideoCodecId::VP9,
        keyframe_interval: None,
    });
    let mut enc = VpxEncoder::new(cfg, i444)?;
    let yuvfmt = enc.yuvfmt();
    let mut yuv = Vec::new();
    let mut dec = VpxDecoder::new(VpxDecoderConfig {
        codec: VpxVideoCodecId::VP9,
    })?;
    let mut rgb = ImageRgb::new(ImageFormat::ARGB, 1);

    let full_rect = Rect::full(w, h);
    let mut yuv_ms = Vec::with_capacity(PART_A_WARM_FRAMES);
    let mut enc_ms = Vec::with_capacity(PART_A_WARM_FRAMES);
    let mut dec_ms = Vec::with_capacity(PART_A_WARM_FRAMES);
    let mut full_psnrs = Vec::with_capacity(PART_A_WARM_FRAMES);
    let mut roi_psnrs = Vec::with_capacity(PART_A_WARM_FRAMES);
    let mut total_bytes: usize = 0;

    for (idx, bgra) in frames
        .iter()
        .take(PART_A_WARMUP + PART_A_WARM_FRAMES)
        .enumerate()
    {
        let pts = (idx as i64 * 1000) / TARGET_FPS as i64;
        let t_yuv = Instant::now();
        convert_bgra_to_yuv(bgra, &yuvfmt, &mut yuv)?;
        let dt_yuv = t_yuv.elapsed().as_secs_f64() * 1000.0;

        let t_enc = Instant::now();
        let res = enc.encode_to_message(EncodeInput::YUV(&yuv), pts);
        let dt_enc = t_enc.elapsed().as_secs_f64() * 1000.0;

        let vf = match res {
            Ok(v) => v,
            Err(e) if e.downcast_ref::<VpxNoOutput>().is_some() => {
                // VP9 CBR dropped a frame; skip decode and evaluate held framebuffer if warm.
                if idx >= PART_A_WARMUP {
                    yuv_ms.push(dt_yuv);
                    enc_ms.push(dt_enc);
                    if rgb.raw.len() == bgra.len() {
                        full_psnrs.push(compute_psnr_bgra_rect(bgra, &rgb.raw, w, full_rect));
                        roi_psnrs.push(compute_psnr_bgra_rect(bgra, &rgb.raw, w, roi));
                    }
                }
                continue;
            }
            Err(e) => return Err(e),
        };

        let pkts = match vf.union {
            Some(video_frame::Union::Vp9s(p)) => p.frames,
            other => bail!("unexpected VP9 output: {other:?}"),
        };
        let frame_bytes: usize = pkts.iter().map(|p| p.data.len()).sum();

        let t_dec = Instant::now();
        let decoded = decode_vpx_frames(&mut dec, &pkts, &mut rgb)?;
        let dt_dec = t_dec.elapsed().as_secs_f64() * 1000.0;

        if idx >= PART_A_WARMUP {
            yuv_ms.push(dt_yuv);
            enc_ms.push(dt_enc);
            total_bytes += frame_bytes;
            if decoded {
                dec_ms.push(dt_dec);
                full_psnrs.push(compute_psnr_bgra_rect(bgra, &rgb.raw, w, full_rect));
                roi_psnrs.push(compute_psnr_bgra_rect(bgra, &rgb.raw, w, roi));
            }
        }
    }

    let actual_mbps = (total_bytes as f64 * 8.0) / (PART_A_WARM_FRAMES as f64 / TARGET_FPS as f64) / 1e6;
    Ok(PartARow {
        codec: "VP9".to_string(),
        chroma: if i444 { "I444" } else { "I420" },
        target_mbps,
        actual_mbps,
        yuv_p50_ms: Some(percentile(&yuv_ms, 50.0)),
        enc_p50_ms: percentile(&enc_ms, 50.0),
        enc_p95_ms: percentile(&enc_ms, 95.0),
        dec_p50_ms: percentile(&dec_ms, 50.0),
        dec_p95_ms: percentile(&dec_ms, 95.0),
        full_psnr_db: mean(&full_psnrs),
        roi_psnr_db: mean(&roi_psnrs),
    })
}

fn bench_av1(
    frames: &[Vec<u8>],
    w: usize,
    h: usize,
    roi: Rect,
    i444: bool,
    target_mbps: u32,
) -> ResultType<PartARow> {
    let quality = (target_mbps as f32 * 1000.0) / base_bitrate(w as u32, h as u32) as f32;
    let cfg = EncoderCfg::AOM(AomEncoderConfig {
        width: w as u32,
        height: h as u32,
        quality,
        keyframe_interval: None,
    });
    let mut enc = AomEncoder::new(cfg, i444)?;
    let yuvfmt = enc.yuvfmt();
    let mut yuv = Vec::new();
    let mut dec = AomDecoder::new()?;
    let mut rgb = ImageRgb::new(ImageFormat::ARGB, 1);

    let full_rect = Rect::full(w, h);
    let mut yuv_ms = Vec::with_capacity(PART_A_AV1_WARM_FRAMES);
    let mut enc_ms = Vec::with_capacity(PART_A_AV1_WARM_FRAMES);
    let mut dec_ms = Vec::with_capacity(PART_A_AV1_WARM_FRAMES);
    let mut full_psnrs = Vec::with_capacity(PART_A_AV1_WARM_FRAMES);
    let mut roi_psnrs = Vec::with_capacity(PART_A_AV1_WARM_FRAMES);
    let mut total_bytes: usize = 0;

    for (idx, bgra) in frames
        .iter()
        .take(PART_A_WARMUP + PART_A_AV1_WARM_FRAMES)
        .enumerate()
    {
        let pts = (idx as i64 * 1000) / TARGET_FPS as i64;
        let t_yuv = Instant::now();
        convert_bgra_to_yuv(bgra, &yuvfmt, &mut yuv)?;
        let dt_yuv = t_yuv.elapsed().as_secs_f64() * 1000.0;

        let t_enc = Instant::now();
        let vf = enc.encode_to_message(EncodeInput::YUV(&yuv), pts)?;
        let dt_enc = t_enc.elapsed().as_secs_f64() * 1000.0;

        let pkts = match vf.union {
            Some(video_frame::Union::Av1s(p)) => p.frames,
            other => bail!("unexpected AV1 output: {other:?}"),
        };
        let frame_bytes: usize = pkts.iter().map(|p| p.data.len()).sum();

        let t_dec = Instant::now();
        let decoded = decode_aom_frames(&mut dec, &pkts, &mut rgb)?;
        let dt_dec = t_dec.elapsed().as_secs_f64() * 1000.0;

        if idx >= PART_A_WARMUP {
            yuv_ms.push(dt_yuv);
            enc_ms.push(dt_enc);
            total_bytes += frame_bytes;
            if decoded {
                dec_ms.push(dt_dec);
                full_psnrs.push(compute_psnr_bgra_rect(bgra, &rgb.raw, w, full_rect));
                roi_psnrs.push(compute_psnr_bgra_rect(bgra, &rgb.raw, w, roi));
            }
        }
    }

    let actual_mbps =
        (total_bytes as f64 * 8.0) / (PART_A_AV1_WARM_FRAMES as f64 / TARGET_FPS as f64) / 1e6;
    Ok(PartARow {
        codec: format!("AV1 ({PART_A_AV1_WARM_FRAMES}f)"),
        chroma: if i444 { "I444" } else { "I420" },
        target_mbps,
        actual_mbps,
        yuv_p50_ms: Some(percentile(&yuv_ms, 50.0)),
        enc_p50_ms: percentile(&enc_ms, 50.0),
        enc_p95_ms: percentile(&enc_ms, 95.0),
        dec_p50_ms: percentile(&dec_ms, 50.0),
        dec_p95_ms: percentile(&dec_ms, 95.0),
        full_psnr_db: mean(&full_psnrs),
        roi_psnr_db: mean(&roi_psnrs),
    })
}

fn run_part_a() -> ResultType<()> {
    let total_frames = PART_A_WARMUP + PART_A_WARM_FRAMES;
    let roi = Rect::text_roi(PART_A_W, PART_A_H);
    let frames: Vec<Vec<u8>> = (0..total_frames)
        .map(|i| generate_desktop_frame(PART_A_W, PART_A_H, i))
        .collect();

    let mut rows = Vec::new();

    for &mbps in &[20u32, 50, 150, 300] {
        rows.push(bench_pyrowave_cpu(&frames, PART_A_W, PART_A_H, roi, false, mbps)?);
    }
    for &mbps in &[30u32, 80, 200, 350] {
        rows.push(bench_pyrowave_cpu(&frames, PART_A_W, PART_A_H, roi, true, mbps)?);
    }

    #[cfg(all(target_os = "linux", feature = "drm"))]
    {
        rows.push(bench_pyrowave_dmabuf(&frames, PART_A_W, PART_A_H, roi, false, 150)?);
        rows.push(bench_pyrowave_dmabuf(&frames, PART_A_W, PART_A_H, roi, true, 200)?);
    }

    for &mbps in &[5u32, 20, 50] {
        rows.push(bench_vp9(&frames, PART_A_W, PART_A_H, roi, false, mbps)?);
    }
    for &mbps in &[5u32, 20, 50] {
        rows.push(bench_vp9(&frames, PART_A_W, PART_A_H, roi, true, mbps)?);
    }

    for &mbps in &[5u32, 20] {
        rows.push(bench_av1(&frames, PART_A_W, PART_A_H, roi, false, mbps)?);
    }
    for &mbps in &[5u32, 20] {
        rows.push(bench_av1(&frames, PART_A_W, PART_A_H, roi, true, mbps)?);
    }

    println!("## Part A — Codec Pipeline Benchmark ({PART_A_W}x{PART_A_H} @ {TARGET_FPS} fps target, {PART_A_WARM_FRAMES} warm frames after {PART_A_WARMUP} warmup; AV1 {PART_A_AV1_WARM_FRAMES} warm frames)");
    println!("Text-ROI: x={}, y={}, {}x{} (scrolling 1px syntax-highlighted dark+light panes)\n", roi.x, roi.y, roi.w, roi.h);
    println!("| Codec | Chroma | Target Mbps | Actual Mbps | BGRA->YUV P50 ms | Encode P50 / P95 ms | Total Enc P50 ms | Decode P50 / P95 ms | Full RGB PSNR dB | Text-ROI RGB PSNR dB |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for r in &rows {
        let yuv_str = match r.yuv_p50_ms {
            Some(v) => format!("{v:.2}"),
            None => "0.00 (DMA-BUF)".to_string(),
        };
        let total_enc_p50 = r.yuv_p50_ms.unwrap_or(0.0) + r.enc_p50_ms;
        println!(
            "| {} | {} | {} | {:.1} | {} | {:.2} / {:.2} | {:.2} | {:.2} / {:.2} | {:.2} | {:.2} |",
            r.codec,
            r.chroma,
            r.target_mbps,
            r.actual_mbps,
            yuv_str,
            r.enc_p50_ms,
            r.enc_p95_ms,
            total_enc_p50,
            r.dec_p50_ms,
            r.dec_p95_ms,
            r.full_psnr_db,
            r.roi_psnr_db
        );
    }
    println!();
    Ok(())
}

// ============================================================================
// Part B: Real Loopback Network & Long-Distance Transport Benchmark
// ============================================================================

#[derive(Clone, Copy)]
struct NetworkProfile {
    name: &'static str,
    rtt_ms: f64,
    jitter_ms: f64,
    loss_pct: f64,
    bw_mbps: f64,
    seed: u64,
}

#[derive(Clone, Copy)]
enum TransportCodec {
    PyroWaveUdp { i444: bool, target_mbps: u32 },
    PyroWaveTcp { i444: bool, target_mbps: u32 },
    Vp9Tcp { i444: bool, target_mbps: u32 },
}

impl TransportCodec {
    fn label(&self) -> String {
        match *self {
            Self::PyroWaveUdp { i444, target_mbps } => format!(
                "PyroWave-UDP {} ({target_mbps}M)",
                if i444 { "I444" } else { "I420" }
            ),
            Self::PyroWaveTcp { i444, target_mbps } => format!(
                "PyroWave-TCP {} ({target_mbps}M)",
                if i444 { "I444" } else { "I420" }
            ),
            Self::Vp9Tcp { i444, target_mbps } => format!(
                "VP9-TCP {} ({target_mbps}M)",
                if i444 { "I444" } else { "I420" }
            ),
        }
    }
}

/// Deterministic SplitMix64 PRNG for identical, reproducible loss & jitter draws.
struct DetRng(u64);

impl DetRng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }

    fn uniform_signed(&mut self) -> f64 {
        self.next_f64() * 2.0 - 1.0
    }
}

/// Shared Token-Bucket + Correlated-Jitter + Deterministic-Loss link impairment model.
struct LinkImpairment {
    bytes_per_sec: f64,
    burst_bytes: f64,
    tokens: f64,
    last_refill: Instant,
    one_way_ms: f64,
    rtt_ms: f64,
    jitter_ms: f64,
    loss_prob: f64,
    jitter_state_ms: f64,
    last_pkt_time: Instant,
    rng: DetRng,
}

impl LinkImpairment {
    fn new(profile: NetworkProfile, start: Instant) -> Self {
        Self {
            bytes_per_sec: profile.bw_mbps * 1_000_000.0 / 8.0,
            burst_bytes: TOKEN_BUCKET_BURST_BYTES,
            tokens: TOKEN_BUCKET_BURST_BYTES,
            last_refill: start,
            one_way_ms: profile.rtt_ms * 0.5,
            rtt_ms: profile.rtt_ms,
            jitter_ms: profile.jitter_ms,
            loss_prob: profile.loss_pct / 100.0,
            jitter_state_ms: 0.0,
            last_pkt_time: start,
            rng: DetRng::new(profile.seed),
        }
    }

    fn schedule_wire_tx(&mut self, now: Instant, wire_bytes: usize) -> Instant {
        let dt = now.saturating_duration_since(self.last_refill).as_secs_f64();
        self.tokens = (self.tokens + dt * self.bytes_per_sec).min(self.burst_bytes);
        self.last_refill = now;
        self.tokens -= wire_bytes as f64;
        if self.tokens >= 0.0 {
            now
        } else {
            let wait_s = (-self.tokens) / self.bytes_per_sec;
            now + Duration::from_secs_f64(wait_s)
        }
    }

    fn consume_retransmit_bytes(&mut self, wire_bytes: usize) {
        self.tokens -= wire_bytes as f64;
    }

    fn sample_one_way_delay(&mut self, now: Instant) -> Duration {
        // Ornstein-Uhlenbeck correlated queue delay (tau = 20 ms) + 15% per-packet micro-jitter.
        let dt_ms = now
            .saturating_duration_since(self.last_pkt_time)
            .as_secs_f64()
            * 1000.0;
        self.last_pkt_time = now;
        let alpha = (-dt_ms / 20.0).exp();
        let innovation = (1.0 - alpha * alpha).max(0.0).sqrt();
        let macro_step = self.rng.uniform_signed() * self.jitter_ms * 0.85;
        self.jitter_state_ms = (alpha * self.jitter_state_ms + innovation * macro_step)
            .clamp(-self.jitter_ms * 0.85, self.jitter_ms * 0.85);
        let micro = self.rng.uniform_signed() * self.jitter_ms * 0.15;
        let total_ms = (self.one_way_ms + self.jitter_state_ms + micro).max(0.05);
        Duration::from_secs_f64(total_ms / 1000.0)
    }

    fn is_lost(&mut self) -> bool {
        self.loss_prob > 0.0 && self.rng.next_f64() < self.loss_prob
    }

    fn rtt(&self) -> Duration {
        Duration::from_secs_f64(self.rtt_ms / 1000.0)
    }
}

/// Sub-millisecond accurate blocking wait for dedicated pacing / relay OS threads.
fn sleep_until_precise_sync(target: Instant) {
    loop {
        let now = Instant::now();
        if now >= target {
            return;
        }
        let rem = target.duration_since(now);
        if rem > Duration::from_micros(1500) {
            std::thread::sleep(rem - Duration::from_micros(1000));
        } else {
            while Instant::now() < target {
                std::hint::spin_loop();
            }
            return;
        }
    }
}

#[cfg(unix)]
fn configure_udp_bufs(socket: &UdpSocket, bytes: c_int) {
    use std::os::unix::io::AsRawFd;
    let fd = socket.as_raw_fd();
    let len = std::mem::size_of_val(&bytes) as hbb_common::libc::socklen_t;
    unsafe {
        let _ = hbb_common::libc::setsockopt(
            fd,
            hbb_common::libc::SOL_SOCKET,
            hbb_common::libc::SO_RCVBUF,
            (&bytes as *const c_int).cast(),
            len,
        );
        let _ = hbb_common::libc::setsockopt(
            fd,
            hbb_common::libc::SOL_SOCKET,
            hbb_common::libc::SO_SNDBUF,
            (&bytes as *const c_int).cast(),
            len,
        );
    }
}

#[cfg(not(unix))]
fn configure_udp_bufs(_socket: &UdpSocket, _bytes: c_int) {}

struct PartBRow {
    profile: &'static str,
    transport_codec: String,
    actual_mbps: f64,
    lat_p50_ms: f64,
    lat_p95_ms: f64,
    lat_p99_ms: f64,
    effective_fps: f64,
    complete: u64,
    partial: u64,
    dropped: u64,
    full_psnr_db: f64,
    roi_psnr_db: f64,
}

async fn run_pyrowave_udp_profile(
    profile: NetworkProfile,
    frames: &[Vec<u8>],
    roi: Rect,
    i444: bool,
    target_mbps: u32,
    conn_id: i32,
) -> ResultType<PartBRow> {
    let loopback = IpAddr::V4(Ipv4Addr::LOCALHOST);
    std::env::remove_var("RUSTDESK_PYROWAVE_UDP_DEADLINE_MS");
    std::env::remove_var("RUSTDESK_PYROWAVE_UDP_ALLOW_PARTIAL");
    std::env::remove_var("RUSTDESK_PYROWAVE_UDP_MTU");

    let (mut client, client_cfg) = PyroWaveUdpClient::new(false, Some(loopback)).await?;
    let (mut server, server_cfg) =
        PyroWaveUdpServer::new(&client_cfg, loopback, Some(loopback), conn_id).await?;
    let server_addr = SocketAddr::new(loopback, server.socket().local_addr()?.port());

    // Real loopback UDP impairment relay sitting between server and client.
    // Size relay socket buffers to 4 MB so bursty 200 Mbps frames never suffer kernel drops
    // unrelated to the modeled link impairment.
    let relay_sock = UdpSocket::bind(SocketAddr::new(loopback, 0)).await?;
    configure_udp_bufs(&relay_sock, 4 * 1024 * 1024);
    let relay_port = relay_sock.local_addr()?.port();

    let mut client_view_cfg = server_cfg.clone();
    client_view_cfg.udp_port = relay_port as u32;

    // 1) Real encrypted PING/PONG handshake via relay (unimpaired control handshake).
    client.on_server_config(&client_view_cfg).await?;
    let mut hs_buf = [0u8; MAX_DATAGRAM_BUF];
    let (n, client_addr) =
        tokio::time::timeout(Duration::from_secs(2), relay_sock.recv_from(&mut hs_buf)).await??;
    relay_sock.send_to(&hs_buf[..n], server_addr).await?;

    let (n, src) =
        tokio::time::timeout(Duration::from_secs(2), server.socket().recv_from(&mut hs_buf))
            .await??;
    let pong = server
        .on_datagram(&hs_buf[..n], src)
        .ok_or_else(|| anyhow!("server did not respond with PONG"))?;
    server.send_raw(&pong, src).await?;

    let (n, _s) =
        tokio::time::timeout(Duration::from_secs(2), relay_sock.recv_from(&mut hs_buf)).await??;
    relay_sock.send_to(&hs_buf[..n], client_addr).await?;

    let (n, src) =
        tokio::time::timeout(Duration::from_secs(2), client.socket().recv_from(&mut hs_buf))
            .await??;
    let _ = client.on_datagram(&hs_buf[..n], src, Instant::now());
    if !client.is_ready() || !server.is_ready() {
        bail!("PyroWave UDP handshake did not reach ready state");
    }

    // 2) Create & warm up PyroWave encoder + decoder on warmup frames locally so
    //    transport stats & timings measure steady-state streaming across the 40 frames.
    set_pyrowave_bitrate_kbps(target_mbps * 1000);
    let cfg = EncoderCfg::PyroWave(PyroWaveEncoderConfig {
        width: PART_B_W,
        height: PART_B_H,
        quality: 1.0,
        keyframe_interval: None,
        packet_boundary: Some(server.packet_boundary()),
    });
    let mut enc = PyroWaveEncoder::new(cfg, i444)?;
    enc.set_fps(TARGET_FPS);
    clear_pyrowave_bitrate_override();
    let yuvfmt = enc.yuvfmt();
    let mut dec = PyroWaveDecoder::new()?;
    let mut warmup_rgb = ImageRgb::new(ImageFormat::ARGB, 1);
    let mut warmup_yuv = Vec::new();

    for (idx, bgra) in frames.iter().take(PART_B_WARMUP).enumerate() {
        convert_bgra_to_yuv(bgra, &yuvfmt, &mut warmup_yuv)?;
        let vf = enc.encode_to_message(EncodeInput::YUV(&warmup_yuv), idx as i64)?;
        if let Some(video_frame::Union::Pyrowaves(p)) = vf.union {
            let _ = dec.decode(&p.frames, &mut warmup_rgb, false)?;
        }
    }

    // 3) Launch decoupled two-thread impaired UDP relay on dedicated OS threads
    //    (zero tokio worker contention, microsecond pacing, zero unintended kernel drops).
    let std_relay_rx = relay_sock.into_std()?;
    std_relay_rx.set_nonblocking(false)?;
    std_relay_rx.set_read_timeout(Some(Duration::from_millis(25)))?;
    let std_relay_tx = std_relay_rx.try_clone()?;

    let (tx_sched, rx_sched) = std::sync::mpsc::channel::<(Instant, u64, Vec<u8>)>();
    let stop_relay = Arc::new(AtomicBool::new(false));
    let stop_relay_rx = stop_relay.clone();

    let relay_ingress = std::thread::spawn(move || {
        let mut impair = LinkImpairment::new(profile, Instant::now());
        let mut buf = [0u8; MAX_DATAGRAM_BUF];
        let mut seq: u64 = 0;
        loop {
            match std_relay_rx.recv_from(&mut buf) {
                Ok((n, from)) => {
                    if from == server_addr {
                        let now = Instant::now();
                        let tx_done =
                            impair.schedule_wire_tx(now, n + UDP_IP_HEADER_OVERHEAD_BYTES);
                        let owd = impair.sample_one_way_delay(tx_done);
                        if !impair.is_lost() {
                            seq += 1;
                            let deliver_at = tx_done + owd;
                            if tx_sched.send((deliver_at, seq, buf[..n].to_vec())).is_err() {
                                break;
                            }
                        }
                    } else if from == client_addr {
                        let _ = std_relay_rx.send_to(&buf[..n], server_addr);
                    }
                }
                Err(e)
                    if e.kind() == std::io::ErrorKind::WouldBlock
                        || e.kind() == std::io::ErrorKind::TimedOut =>
                {
                    if stop_relay_rx.load(Ordering::Relaxed) {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });

    let relay_egress = std::thread::spawn(move || {
        let mut heap: BinaryHeap<Reverse<(Instant, u64, Vec<u8>)>> = BinaryHeap::new();
        let mut closed = false;
        loop {
            while let Ok(item) = rx_sched.try_recv() {
                heap.push(Reverse(item));
            }
            if let Some(&Reverse((due, _, _))) = heap.peek() {
                let now = Instant::now();
                if now >= due {
                    let Reverse((_, _, dg)) = heap.pop().unwrap();
                    let _ = std_relay_tx.send_to(&dg, client_addr);
                    continue;
                }
                let rem = due.duration_since(now);
                if rem <= Duration::from_micros(1500) {
                    sleep_until_precise_sync(due);
                    let Reverse((_, _, dg)) = heap.pop().unwrap();
                    let _ = std_relay_tx.send_to(&dg, client_addr);
                } else {
                    match rx_sched.recv_timeout(rem - Duration::from_micros(1000)) {
                        Ok(item) => heap.push(Reverse(item)),
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => closed = true,
                    }
                }
            } else if closed {
                break;
            } else {
                match rx_sched.recv() {
                    Ok(item) => heap.push(Reverse(item)),
                    Err(_) => closed = true,
                }
            }
        }
    });

    // 4) Run 40-frame 60 fps pipeline mirroring RustDesk's real decoupled architecture:
    //    - Dedicated OS thread encodes frames at 60 fps pacing -> async UDP sender task.
    //    - Pure non-blocking async UDP receiver task runs FrameAssembler -> dedicated OS decoder thread.
    //    - PSNR computed post-run so live streaming latency has zero measurement overhead.
    let send_frames: Vec<Vec<u8>> = frames[PART_B_WARMUP..PART_B_WARMUP + PART_B_FRAMES].to_vec();
    let recv_frames = send_frames.clone();

    let (enc_tx, mut enc_rx) = mpsc::unbounded_channel::<base::message_proto::VideoFrame>();
    let (cap_tx, cap_rx) = std::sync::mpsc::channel::<(usize, Instant)>();
    let sender_done = Arc::new(AtomicBool::new(false));
    let sender_done_rx = sender_done.clone();

    let enc_thread = std::thread::spawn(move || -> ResultType<(Instant, Instant, usize)> {
        let mut yuv_buf = Vec::new();
        let mut total_encoded_bytes = 0usize;
        let stream_start = Instant::now();
        for (i, bgra) in send_frames.iter().enumerate() {
            let scheduled = stream_start + Duration::from_micros(i as u64 * FRAME_INTERVAL_US);
            sleep_until_precise_sync(scheduled);
            let cap_ts = Instant::now();
            let _ = cap_tx.send((i, cap_ts));

            convert_bgra_to_yuv(bgra, &yuvfmt, &mut yuv_buf)?;
            let vf = enc.encode_to_message(EncodeInput::YUV(&yuv_buf), i as i64)?;
            if let Some(video_frame::Union::Pyrowaves(p)) = &vf.union {
                total_encoded_bytes += p.frames.iter().map(|f| f.data.len()).sum::<usize>();
            }
            if enc_tx.send(vf).is_err() {
                break;
            }
        }
        let send_end = Instant::now();
        Ok((stream_start, send_end, total_encoded_bytes))
    });

    let udp_sender_task: tokio::task::JoinHandle<ResultType<()>> = tokio::spawn(async move {
        while let Some(vf) = enc_rx.recv().await {
            let sent = server.send_video_frame(&vf).await?;
            if !sent {
                bail!("PyroWaveUdpServer::send_video_frame returned false");
            }
        }
        sender_done.store(true, Ordering::Release);
        Ok(())
    });

    let (asm_tx, asm_rx) = std::sync::mpsc::channel::<librustdesk::pyrowave_udp::AssembledFrame>();

    let dec_thread = std::thread::spawn(
        move || -> ResultType<(Vec<f64>, Vec<(usize, Vec<u8>)>, u64, u64, Option<Instant>)> {
            let mut cap_times: Vec<Option<Instant>> = vec![None; PART_B_FRAMES];
            let mut latencies_ms = Vec::with_capacity(PART_B_FRAMES);
            let mut decoded_frames: Vec<(usize, Vec<u8>)> = Vec::with_capacity(PART_B_FRAMES);
            let mut dec_complete = 0u64;
            let mut dec_partial = 0u64;
            let mut last_rx_done: Option<Instant> = None;
            let mut rgb = ImageRgb::new(ImageFormat::ARGB, 1);

            while let Ok(assembled) = asm_rx.recv() {
                while let Ok((idx, ts)) = cap_rx.try_recv() {
                    if idx < cap_times.len() {
                        cap_times[idx] = Some(ts);
                    }
                }
                let frame_idx = assembled.frames.first().map(|f| f.pts as usize).unwrap_or(0);
                let is_partial = assembled.partial;
                let vf = assembled.into_video_frame();
                let pkts = match vf.union {
                    Some(video_frame::Union::Pyrowaves(p)) => p.frames,
                    _ => continue,
                };
                let decoded = dec.decode(&pkts, &mut rgb, is_partial)?;
                if decoded && frame_idx < PART_B_FRAMES {
                    let done_now = Instant::now();
                    last_rx_done = Some(done_now);
                    if let Some(t_cap) = cap_times[frame_idx] {
                        latencies_ms
                            .push(done_now.saturating_duration_since(t_cap).as_secs_f64() * 1000.0);
                    }
                    decoded_frames.push((frame_idx, rgb.raw.clone()));
                    if is_partial {
                        dec_partial += 1;
                    } else {
                        dec_complete += 1;
                    }
                }
            }

            Ok((
                latencies_ms,
                decoded_frames,
                dec_complete,
                dec_partial,
                last_rx_done,
            ))
        },
    );

    let udp_receiver_task: tokio::task::JoinHandle<ResultType<()>> = tokio::spawn(async move {
        let mut rx_buf = [0u8; MAX_DATAGRAM_BUF];
        let mut done_since: Option<Instant> = None;
        let drain_budget = Duration::from_secs_f64(
            (profile.rtt_ms + profile.jitter_ms * 2.0 + 80.0) / 1000.0,
        );

        loop {
            if sender_done_rx.load(Ordering::Acquire) {
                let ds = *done_since.get_or_insert_with(Instant::now);
                let st = client.stats();
                let accounted = st.frames_complete + st.frames_partial + st.frames_dropped;
                if accounted >= PART_B_FRAMES as u64 && client.next_deadline().is_none() {
                    break;
                }
                if ds.elapsed() >= drain_budget {
                    for f in client.flush_expired(
                        Instant::now() + client.deadline() + Duration::from_millis(1),
                    ) {
                        let _ = asm_tx.send(f);
                    }
                    break;
                }
            }

            let wake = match client.next_deadline() {
                Some(dl) => dl.saturating_duration_since(Instant::now()),
                None => Duration::from_millis(2),
            };

            tokio::select! {
                recv_res = client.socket().recv_from(&mut rx_buf) => {
                    let (n, src) = recv_res?;
                    if let Some(assembled) = client.on_datagram(&rx_buf[..n], src, Instant::now()) {
                        let _ = asm_tx.send(assembled);
                    }
                }
                _ = tokio::time::sleep(wake.min(Duration::from_millis(2))) => {
                    for assembled in client.flush_expired(Instant::now()) {
                        let _ = asm_tx.send(assembled);
                    }
                }
            }
        }
        drop(asm_tx);
        Ok(())
    });

    let (stream_start, send_end, total_encoded_bytes) =
        enc_thread.join().map_err(|_| anyhow!("enc_thread panicked"))??;
    udp_sender_task.await??;
    udp_receiver_task.await??;
    let (latencies_ms, decoded_frames, complete, partial, last_rx_done) =
        dec_thread.join().map_err(|_| anyhow!("dec_thread panicked"))??;

    stop_relay.store(true, Ordering::Relaxed);
    let _ = relay_ingress.join();
    let _ = relay_egress.join();

    // Compute Full RGB PSNR and Text-ROI RGB PSNR post-run (zero live streaming distortion).
    let full_rect = Rect::full(PART_B_W, PART_B_H);
    let mut full_psnrs = Vec::with_capacity(decoded_frames.len());
    let mut roi_psnrs = Vec::with_capacity(decoded_frames.len());
    for (frame_idx, dec_raw) in &decoded_frames {
        full_psnrs.push(compute_psnr_bgra_rect(
            &recv_frames[*frame_idx],
            dec_raw,
            PART_B_W,
            full_rect,
        ));
        roi_psnrs.push(compute_psnr_bgra_rect(
            &recv_frames[*frame_idx],
            dec_raw,
            PART_B_W,
            roi,
        ));
    }

    let dropped = (PART_B_FRAMES as u64).saturating_sub(complete + partial);
    let decoded_count = complete + partial;
    let nominal_s = PART_B_FRAMES as f64 / TARGET_FPS as f64;
    let send_span_s = send_end
        .saturating_duration_since(stream_start)
        .as_secs_f64()
        .max(nominal_s);
    let actual_mbps = (total_encoded_bytes as f64 * 8.0) / send_span_s / 1e6;

    let eff_span_s = last_rx_done
        .map(|t| {
            (t.saturating_duration_since(stream_start).as_secs_f64() - profile.rtt_ms / 2000.0)
                .max(nominal_s)
        })
        .unwrap_or(nominal_s);
    let effective_fps = decoded_count as f64 / eff_span_s;

    Ok(PartBRow {
        profile: profile.name,
        transport_codec: TransportCodec::PyroWaveUdp { i444, target_mbps }.label(),
        actual_mbps,
        lat_p50_ms: percentile(&latencies_ms, 50.0),
        lat_p95_ms: percentile(&latencies_ms, 95.0),
        lat_p99_ms: percentile(&latencies_ms, 99.0),
        effective_fps,
        complete,
        partial,
        dropped,
        full_psnr_db: mean(&full_psnrs),
        roi_psnr_db: mean(&roi_psnrs),
    })
}

async fn write_tcp_frame(
    stream: &mut TcpStream,
    frame_idx: u32,
    pkts: &[EncodedVideoFrame],
) -> ResultType<usize> {
    let mut payload_len = 4usize; // packet count u32
    for p in pkts {
        payload_len += 4 + p.data.len();
    }
    let mut buf = Vec::with_capacity(8 + payload_len);
    buf.extend_from_slice(&frame_idx.to_le_bytes());
    buf.extend_from_slice(&(payload_len as u32).to_le_bytes());
    buf.extend_from_slice(&(pkts.len() as u32).to_le_bytes());
    let mut encoded_bytes = 0usize;
    for p in pkts {
        encoded_bytes += p.data.len();
        buf.extend_from_slice(&(p.data.len() as u32).to_le_bytes());
        buf.extend_from_slice(&p.data);
    }
    stream.write_all(&buf).await?;
    Ok(encoded_bytes)
}

async fn read_tcp_frame(stream: &mut TcpStream) -> ResultType<Option<(usize, Vec<EncodedVideoFrame>)>> {
    let mut hdr = [0u8; 8];
    match stream.read_exact(&mut hdr).await {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e.into()),
    }
    let frame_idx = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
    let payload_len = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
    let mut body = vec![0u8; payload_len];
    stream.read_exact(&mut body).await?;
    let pkt_count = u32::from_le_bytes(body[0..4].try_into().unwrap()) as usize;
    let mut off = 4usize;
    let mut pkts = Vec::with_capacity(pkt_count);
    for _ in 0..pkt_count {
        let len = u32::from_le_bytes(body[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        pkts.push(EncodedVideoFrame {
            data: Bytes::copy_from_slice(&body[off..off + len]),
            key: true,
            pts: frame_idx as i64,
            ..Default::default()
        });
        off += len;
    }
    Ok(Some((frame_idx, pkts)))
}

async fn run_tcp_profile(
    profile: NetworkProfile,
    frames: &[Vec<u8>],
    roi: Rect,
    kind: TransportCodec,
) -> ResultType<PartBRow> {
    // Set up real loopback TCP connection pair: sender -> relay_in -> [impairment] -> relay_out -> receiver.
    let listener_in = TcpListener::bind("127.0.0.1:0").await?;
    let listener_out = TcpListener::bind("127.0.0.1:0").await?;
    let addr_in = listener_in.local_addr()?;
    let addr_out = listener_out.local_addr()?;

    let (sender_stream_res, relay_in_res, recv_stream_res, relay_out_res) = tokio::join!(
        TcpStream::connect(addr_in),
        listener_in.accept(),
        TcpStream::connect(addr_out),
        listener_out.accept(),
    );
    let mut sender_stream = sender_stream_res?;
    let (mut relay_in, _) = relay_in_res?;
    let mut recv_stream = recv_stream_res?;
    let (relay_out, _) = relay_out_res?;
    sender_stream.set_nodelay(true)?;
    relay_in.set_nodelay(true)?;
    recv_stream.set_nodelay(true)?;
    relay_out.set_nodelay(true)?;

    // Decoupled impaired TCP relay:
    // - Async ingress reads 1200 B segments continuously, applying identical token-bucket +
    //   propagation + jitter + PRNG packet loss with 1*RTT retransmission stall and strict
    //   in-order HOL blocking.
    // - Dedicated egress OS thread releases segments at exact scheduled in-order delivery times.
    let std_relay_out = relay_out.into_std()?;
    std_relay_out.set_nonblocking(false)?;
    std_relay_out.set_nodelay(true)?;

    let (tx_seg, rx_seg) = std::sync::mpsc::channel::<(Instant, Vec<u8>)>();
    let relay_ingress: tokio::task::JoinHandle<ResultType<()>> = tokio::spawn(async move {
        let mut impair = LinkImpairment::new(profile, Instant::now());
        let mut buf = [0u8; TCP_MSS_BYTES];
        let mut in_order_floor = Instant::now();
        loop {
            let n = relay_in.read(&mut buf).await?;
            if n == 0 {
                break;
            }
            let now = Instant::now();
            let wire_bytes = n + TCP_HEADER_OVERHEAD_BYTES;
            let tx_done = impair.schedule_wire_tx(now, wire_bytes);
            let owd = impair.sample_one_way_delay(tx_done);

            // Reliable TCP retransmission: each loss of this 1200 B segment stalls delivery by
            // 1 * RTT and consumes retransmission bytes on the bottleneck link.
            let mut retransmits = 0u32;
            while impair.is_lost() && retransmits < 16 {
                retransmits += 1;
                impair.consume_retransmit_bytes(wire_bytes);
            }
            let seg_arrival = tx_done + owd + impair.rtt().mul_f64(retransmits as f64);
            // Strict TCP in-order byte-stream head-of-line blocking:
            in_order_floor = in_order_floor.max(seg_arrival);
            if tx_seg.send((in_order_floor, buf[..n].to_vec())).is_err() {
                break;
            }
        }
        Ok(())
    });

    let relay_egress = std::thread::spawn(move || -> ResultType<()> {
        use std::io::Write;
        let mut out = std_relay_out;
        while let Ok((due, seg)) = rx_seg.recv() {
            sleep_until_precise_sync(due);
            out.write_all(&seg)?;
        }
        let _ = out.shutdown(std::net::Shutdown::Write);
        Ok(())
    });

    // Warm up encoder & decoder in lockstep on the 3 warmup frames before timed 40-frame stream.
    enum EncState {
        PyroWave(PyroWaveEncoder),
        Vp9(VpxEncoder),
    }
    enum DecState {
        PyroWave(PyroWaveDecoder),
        Vp9(VpxDecoder),
    }

    let (mut enc_state, mut dec_state, yuvfmt) = match kind {
        TransportCodec::PyroWaveTcp { i444, target_mbps } => {
            set_pyrowave_bitrate_kbps(target_mbps * 1000);
            let cfg = EncoderCfg::PyroWave(PyroWaveEncoderConfig {
                width: PART_B_W,
                height: PART_B_H,
                quality: 1.0,
                keyframe_interval: None,
                packet_boundary: None,
            });
            let mut enc = PyroWaveEncoder::new(cfg, i444)?;
            enc.set_fps(TARGET_FPS);
            clear_pyrowave_bitrate_override();
            let fmt = enc.yuvfmt();
            let dec = PyroWaveDecoder::new()?;
            (EncState::PyroWave(enc), DecState::PyroWave(dec), fmt)
        }
        TransportCodec::Vp9Tcp { i444, target_mbps } => {
            let quality =
                (target_mbps as f32 * 1000.0) / base_bitrate(PART_B_W as u32, PART_B_H as u32) as f32;
            let cfg = EncoderCfg::VPX(VpxEncoderConfig {
                width: PART_B_W as u32,
                height: PART_B_H as u32,
                quality,
                codec: VpxVideoCodecId::VP9,
                keyframe_interval: None,
            });
            let enc = VpxEncoder::new(cfg, i444)?;
            let fmt = enc.yuvfmt();
            let dec = VpxDecoder::new(VpxDecoderConfig {
                codec: VpxVideoCodecId::VP9,
            })?;
            (EncState::Vp9(enc), DecState::Vp9(dec), fmt)
        }
        TransportCodec::PyroWaveUdp { .. } => unreachable!(),
    };

    let mut warmup_rgb = ImageRgb::new(ImageFormat::ARGB, 1);
    let mut warmup_yuv = Vec::new();
    for (idx, bgra) in frames.iter().take(PART_B_WARMUP).enumerate() {
        let pts = (idx as i64 * 1000) / TARGET_FPS as i64;
        convert_bgra_to_yuv(bgra, &yuvfmt, &mut warmup_yuv)?;
        match (&mut enc_state, &mut dec_state) {
            (EncState::PyroWave(enc), DecState::PyroWave(dec)) => {
                let vf = enc.encode_to_message(EncodeInput::YUV(&warmup_yuv), pts)?;
                if let Some(video_frame::Union::Pyrowaves(p)) = vf.union {
                    let _ = dec.decode(&p.frames, &mut warmup_rgb, false)?;
                }
            }
            (EncState::Vp9(enc), DecState::Vp9(dec)) => {
                if let Ok(vf) = enc.encode_to_message(EncodeInput::YUV(&warmup_yuv), pts) {
                    if let Some(video_frame::Union::Vp9s(p)) = vf.union {
                        let _ = decode_vpx_frames(dec, &p.frames, &mut warmup_rgb)?;
                    }
                }
            }
            _ => unreachable!(),
        }
    }

    let send_frames: Vec<Vec<u8>> = frames[PART_B_WARMUP..PART_B_WARMUP + PART_B_FRAMES].to_vec();
    let recv_frames = send_frames.clone();
    let (cap_tx, cap_rx) = std::sync::mpsc::channel::<(usize, Instant)>();
    let (enc_tx, mut enc_rx) = mpsc::unbounded_channel::<(u32, Vec<EncodedVideoFrame>)>();

    let enc_thread = std::thread::spawn(move || -> ResultType<(Instant, Instant, usize)> {
        let mut yuv_buf = Vec::new();
        let mut total_encoded_bytes = 0usize;
        let stream_start = Instant::now();
        for (i, bgra) in send_frames.iter().enumerate() {
            let scheduled = stream_start + Duration::from_micros(i as u64 * FRAME_INTERVAL_US);
            sleep_until_precise_sync(scheduled);
            let cap_ts = Instant::now();
            let _ = cap_tx.send((i, cap_ts));

            convert_bgra_to_yuv(bgra, &yuvfmt, &mut yuv_buf)?;
            let pts = ((PART_B_WARMUP + i) as i64 * 1000) / TARGET_FPS as i64;
            match &mut enc_state {
                EncState::PyroWave(enc) => {
                    let vf = enc.encode_to_message(EncodeInput::YUV(&yuv_buf), pts)?;
                    if let Some(video_frame::Union::Pyrowaves(p)) = vf.union {
                        total_encoded_bytes +=
                            p.frames.iter().map(|f| f.data.len()).sum::<usize>();
                        if enc_tx.send((i as u32, p.frames)).is_err() {
                            break;
                        }
                    }
                }
                EncState::Vp9(enc) => match enc.encode_to_message(EncodeInput::YUV(&yuv_buf), pts) {
                    Ok(vf) => {
                        if let Some(video_frame::Union::Vp9s(p)) = vf.union {
                            total_encoded_bytes +=
                                p.frames.iter().map(|f| f.data.len()).sum::<usize>();
                            if enc_tx.send((i as u32, p.frames)).is_err() {
                                break;
                            }
                        }
                    }
                    Err(e) if e.downcast_ref::<VpxNoOutput>().is_some() => {}
                    Err(e) => return Err(e),
                },
            }
        }
        let send_end = Instant::now();
        Ok((stream_start, send_end, total_encoded_bytes))
    });

    let tcp_sender_task: tokio::task::JoinHandle<ResultType<()>> = tokio::spawn(async move {
        while let Some((frame_idx, pkts)) = enc_rx.recv().await {
            let _ = write_tcp_frame(&mut sender_stream, frame_idx, &pkts).await?;
        }
        sender_stream.shutdown().await?;
        Ok(())
    });

    let (rx_frame_tx, rx_frame_rx) = std::sync::mpsc::channel::<(usize, Vec<EncodedVideoFrame>)>();

    let dec_thread = std::thread::spawn(
        move || -> ResultType<(Vec<f64>, Vec<(usize, Vec<u8>)>, u64, Option<Instant>)> {
            let mut cap_times: Vec<Option<Instant>> = vec![None; PART_B_FRAMES];
            let mut latencies_ms = Vec::with_capacity(PART_B_FRAMES);
            let mut decoded_frames: Vec<(usize, Vec<u8>)> = Vec::with_capacity(PART_B_FRAMES);
            let mut complete = 0u64;
            let mut last_rx_done: Option<Instant> = None;
            let mut rgb = ImageRgb::new(ImageFormat::ARGB, 1);

            while let Ok((frame_idx, pkts)) = rx_frame_rx.recv() {
                while let Ok((idx, ts)) = cap_rx.try_recv() {
                    if idx < cap_times.len() {
                        cap_times[idx] = Some(ts);
                    }
                }
                let decoded = match &mut dec_state {
                    DecState::PyroWave(dec) => dec.decode(&pkts, &mut rgb, false)?,
                    DecState::Vp9(dec) => decode_vpx_frames(dec, &pkts, &mut rgb)?,
                };
                if decoded && frame_idx < PART_B_FRAMES {
                    let done_now = Instant::now();
                    last_rx_done = Some(done_now);
                    if let Some(t_cap) = cap_times[frame_idx] {
                        latencies_ms
                            .push(done_now.saturating_duration_since(t_cap).as_secs_f64() * 1000.0);
                    }
                    decoded_frames.push((frame_idx, rgb.raw.clone()));
                    complete += 1;
                }
            }
            Ok((latencies_ms, decoded_frames, complete, last_rx_done))
        },
    );

    let tcp_receiver_task: tokio::task::JoinHandle<ResultType<()>> = tokio::spawn(async move {
        while let Some((frame_idx, pkts)) = read_tcp_frame(&mut recv_stream).await? {
            if rx_frame_tx.send((frame_idx, pkts)).is_err() {
                break;
            }
        }
        drop(rx_frame_tx);
        Ok(())
    });

    let (stream_start, send_end, total_encoded_bytes) =
        enc_thread.join().map_err(|_| anyhow!("enc_thread panicked"))??;
    tcp_sender_task.await??;
    tcp_receiver_task.await??;
    let (latencies_ms, decoded_frames, complete, last_rx_done) =
        dec_thread.join().map_err(|_| anyhow!("dec_thread panicked"))??;
    relay_ingress.await??;
    relay_egress.join().map_err(|_| anyhow!("relay_egress panicked"))??;

    // Compute Full RGB PSNR and Text-ROI RGB PSNR post-run.
    let full_rect = Rect::full(PART_B_W, PART_B_H);
    let mut full_psnrs = Vec::with_capacity(decoded_frames.len());
    let mut roi_psnrs = Vec::with_capacity(decoded_frames.len());
    for (frame_idx, dec_raw) in &decoded_frames {
        full_psnrs.push(compute_psnr_bgra_rect(
            &recv_frames[*frame_idx],
            dec_raw,
            PART_B_W,
            full_rect,
        ));
        roi_psnrs.push(compute_psnr_bgra_rect(
            &recv_frames[*frame_idx],
            dec_raw,
            PART_B_W,
            roi,
        ));
    }

    let dropped = (PART_B_FRAMES as u64).saturating_sub(complete);
    let nominal_s = PART_B_FRAMES as f64 / TARGET_FPS as f64;
    let send_span_s = send_end.saturating_duration_since(stream_start).as_secs_f64().max(nominal_s);
    let actual_mbps = (total_encoded_bytes as f64 * 8.0) / send_span_s / 1e6;

    let eff_span_s = last_rx_done
        .map(|t| (t.saturating_duration_since(stream_start).as_secs_f64() - profile.rtt_ms / 2000.0).max(nominal_s))
        .unwrap_or(nominal_s);
    let effective_fps = complete as f64 / eff_span_s;

    Ok(PartBRow {
        profile: profile.name,
        transport_codec: kind.label(),
        actual_mbps,
        lat_p50_ms: percentile(&latencies_ms, 50.0),
        lat_p95_ms: percentile(&latencies_ms, 95.0),
        lat_p99_ms: percentile(&latencies_ms, 99.0),
        effective_fps,
        complete,
        partial: 0,
        dropped,
        full_psnr_db: mean(&full_psnrs),
        roi_psnr_db: mean(&roi_psnrs),
    })
}

async fn run_part_b() -> ResultType<()> {
    let total_frames = PART_B_WARMUP + PART_B_FRAMES;
    let roi = Rect::text_roi(PART_B_W, PART_B_H);
    let frames: Vec<Vec<u8>> = (0..total_frames)
        .map(|i| generate_desktop_frame(PART_B_W, PART_B_H, i))
        .collect();

    let scenarios: &[(NetworkProfile, &[TransportCodec])] = &[
        (
            NetworkProfile {
                name: "LAN 1GbE (0.5ms, 0% loss, 800M)",
                rtt_ms: 0.5,
                jitter_ms: 0.1,
                loss_pct: 0.0,
                bw_mbps: 800.0,
                seed: 0x1001,
            },
            &[
                TransportCodec::PyroWaveUdp {
                    i444: true,
                    target_mbps: 200,
                },
                TransportCodec::PyroWaveTcp {
                    i444: true,
                    target_mbps: 200,
                },
                TransportCodec::Vp9Tcp {
                    i444: true,
                    target_mbps: 30,
                },
            ],
        ),
        (
            NetworkProfile {
                name: "Regional Fiber WAN (25ms, 0.2% loss, 150M)",
                rtt_ms: 25.0,
                jitter_ms: 2.0,
                loss_pct: 0.2,
                bw_mbps: 150.0,
                seed: 0x2002,
            },
            &[
                TransportCodec::PyroWaveUdp {
                    i444: false,
                    target_mbps: 80,
                },
                TransportCodec::PyroWaveTcp {
                    i444: false,
                    target_mbps: 80,
                },
                TransportCodec::PyroWaveUdp {
                    i444: true,
                    target_mbps: 80,
                },
                TransportCodec::Vp9Tcp {
                    i444: false,
                    target_mbps: 20,
                },
            ],
        ),
        (
            NetworkProfile {
                name: "Long-Distance WAN (60ms, 1.0% loss, 50M)",
                rtt_ms: 60.0,
                jitter_ms: 5.0,
                loss_pct: 1.0,
                bw_mbps: 50.0,
                seed: 0x3003,
            },
            &[
                TransportCodec::PyroWaveUdp {
                    i444: false,
                    target_mbps: 35,
                },
                TransportCodec::PyroWaveTcp {
                    i444: false,
                    target_mbps: 35,
                },
                TransportCodec::Vp9Tcp {
                    i444: false,
                    target_mbps: 12,
                },
            ],
        ),
        (
            NetworkProfile {
                name: "Intercontinental Lossy WAN (150ms, 3.0% loss, 25M)",
                rtt_ms: 150.0,
                jitter_ms: 12.0,
                loss_pct: 3.0,
                bw_mbps: 25.0,
                seed: 0x4004,
            },
            &[
                TransportCodec::PyroWaveUdp {
                    i444: false,
                    target_mbps: 18,
                },
                TransportCodec::PyroWaveTcp {
                    i444: false,
                    target_mbps: 18,
                },
                TransportCodec::Vp9Tcp {
                    i444: false,
                    target_mbps: 8,
                },
            ],
        ),
    ];

    let mut rows = Vec::new();
    let mut conn_id = -95000i32;

    for &(profile, codecs) in scenarios {
        for &codec in codecs {
            let row = match codec {
                TransportCodec::PyroWaveUdp { i444, target_mbps } => {
                    conn_id -= 1;
                    run_pyrowave_udp_profile(profile, &frames, roi, i444, target_mbps, conn_id)
                        .await?
                }
                TransportCodec::PyroWaveTcp { .. } | TransportCodec::Vp9Tcp { .. } => {
                    run_tcp_profile(profile, &frames, roi, codec).await?
                }
            };
            rows.push(row);
        }
    }

    println!("## Part B — Real Network & Long-Distance Transport Benchmark ({PART_B_W}x{PART_B_H} @ {TARGET_FPS} fps, {PART_B_FRAMES} frames/profile)");
    println!("Loopback `PyroWaveUdpServer`/`PyroWaveUdpClient` (8 ms partial deadline, MTU 1280) vs loopback `TcpStream` (1200 B MSS, 1*RTT SACK retransmit + HOL blocking), shared token-bucket + OU jitter + deterministic PRNG loss.\n");
    println!("| Profile | Transport+Codec | Actual Mbps | E2E Frame Latency P50 / P95 / P99 ms | Effective FPS | Complete/Partial/Dropped | Full RGB PSNR dB | Text-ROI PSNR dB |");
    println!("|---|---|---:|---:|---:|---:|---:|---:|");
    for r in &rows {
        println!(
            "| {} | {} | {:.1} | {:.2} / {:.2} / {:.2} | {:.1} | {}/{}/{} | {:.2} | {:.2} |",
            r.profile,
            r.transport_codec,
            r.actual_mbps,
            r.lat_p50_ms,
            r.lat_p95_ms,
            r.lat_p99_ms,
            r.effective_fps,
            r.complete,
            r.partial,
            r.dropped,
            r.full_psnr_db,
            r.roi_psnr_db
        );
    }
    println!();
    Ok(())
}

// ============================================================================
// CLI Entrypoint
// ============================================================================

#[tokio::main]
async fn main() -> ResultType<()> {
    let mut do_a = false;
    let mut do_b = false;

    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--part-a" => do_a = true,
            "--part-b" => do_b = true,
            "-h" | "--help" => {
                println!("Usage: pyrowave_bench [--part-a] [--part-b]");
                println!("  Default (no flags): runs both Part A and Part B.");
                return Ok(());
            }
            other => bail!("unknown argument: {other} (expected --part-a, --part-b, or --help)"),
        }
    }
    if !do_a && !do_b {
        do_a = true;
        do_b = true;
    }

    if !pyrowave::is_available() {
        bail!("PyroWave Vulkan library/GPU is not available (check RUSTDESK_PYROWAVE_LIB)");
    }

    let t0 = Instant::now();
    println!("# PyroWave Comparative Hardware & Transport Benchmark\n");

    if do_a {
        run_part_a()?;
    }
    if do_b {
        run_part_b().await?;
    }

    println!("Total benchmark wall time: {:.2} s", t0.elapsed().as_secs_f64());
    Ok(())
}
