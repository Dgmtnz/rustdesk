use base::message_proto::{
    video_frame, EncodedVideoFrame, EncodedVideoFrames, PyroWaveUdpConfig, VideoFrame,
};
use hbb_common::{
    anyhow::anyhow,
    bail,
    bytes::Bytes,
    lazy_static, log,
    sodiumoxide::{
        self,
        crypto::secretbox::{self, Key, Nonce},
        randombytes,
    },
    tokio::net::UdpSocket,
    ResultType,
};
use std::{
    collections::{BTreeMap, HashMap},
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Mutex, Once,
    },
    time::{Duration, Instant},
};

pub const MAGIC: [u8; 2] = *b"PW";
pub const DEFAULT_UDP_MTU: u32 = 1280;
pub const MIN_UDP_MTU: u32 = 576;
pub const MAX_UDP_MTU: u32 = 1500;
pub const UDP_HEADER_OVERHEAD: usize = 100;
pub const DEFAULT_PARTIAL_DEADLINE_MS: u64 = 8;
pub const MAX_DATAGRAM_BUF: usize = 2048;

const MSG_PING: u8 = 1;
const MSG_PONG: u8 = 2;
const MSG_VIDEO_PKT: u8 = 3;

const DIR_CLIENT_TO_SERVER: u8 = 1;
const DIR_SERVER_TO_CLIENT: u8 = 2;

const OUTER_HEADER_LEN: usize = 2 + 8 + secretbox::NONCEBYTES; // MAGIC + session_id + nonce = 34
const CTRL_PLAINTEXT_LEN: usize = 1 + 8; // msg_type + token = 9
const VIDEO_PKT_HEADER_LEN: usize = 1 + 1 + 4 + 2 + 2 + 1 + 8; // 19
const VIDEO_DATAGRAM_OVERHEAD: usize =
    OUTER_HEADER_LEN + secretbox::MACBYTES + VIDEO_PKT_HEADER_LEN; // 69

const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(2);
const SERVER_PEER_TIMEOUT: Duration = Duration::from_secs(15);
#[cfg(unix)]
const UDP_SOCKET_BUF_BYTES: hbb_common::libc::c_int = 2 * 1024 * 1024;

#[cfg(unix)]
fn configure_udp_socket_buffers(socket: &UdpSocket) {
    use std::os::unix::io::AsRawFd;
    let fd = socket.as_raw_fd();
    let val = UDP_SOCKET_BUF_BYTES;
    let len = std::mem::size_of_val(&val) as hbb_common::libc::socklen_t;
    unsafe {
        let _ = hbb_common::libc::setsockopt(
            fd,
            hbb_common::libc::SOL_SOCKET,
            hbb_common::libc::SO_RCVBUF,
            (&val as *const hbb_common::libc::c_int).cast(),
            len,
        );
        let _ = hbb_common::libc::setsockopt(
            fd,
            hbb_common::libc::SOL_SOCKET,
            hbb_common::libc::SO_SNDBUF,
            (&val as *const hbb_common::libc::c_int).cast(),
            len,
        );
    }
}

#[cfg(not(unix))]
fn configure_udp_socket_buffers(_socket: &UdpSocket) {}

static SODIUM_INIT: Once = Once::new();

fn ensure_sodium_init() {
    SODIUM_INIT.call_once(|| {
        let _ = sodiumoxide::init();
    });
}

lazy_static::lazy_static! {
    static ref ACTIVE_UDP_PEERS: Mutex<HashMap<i32, usize>> = Mutex::new(HashMap::new());
}
static ACTIVE_UDP_BOUNDARY: AtomicUsize = AtomicUsize::new(0);

pub fn register_udp_peer(conn_id: i32, packet_boundary: usize) {
    let mut peers = ACTIVE_UDP_PEERS.lock().unwrap();
    peers.insert(conn_id, packet_boundary.max(1));
    let min_boundary = peers.values().copied().min().unwrap_or(0);
    ACTIVE_UDP_BOUNDARY.store(min_boundary, Ordering::Relaxed);
}

pub fn unregister_udp_peer(conn_id: i32) {
    let mut peers = ACTIVE_UDP_PEERS.lock().unwrap();
    if peers.remove(&conn_id).is_some() {
        let min_boundary = peers.values().copied().min().unwrap_or(0);
        ACTIVE_UDP_BOUNDARY.store(min_boundary, Ordering::Relaxed);
    }
}

pub fn active_packet_boundary() -> Option<usize> {
    match ACTIVE_UDP_BOUNDARY.load(Ordering::Relaxed) {
        0 => None,
        v => Some(v),
    }
}

pub fn env_allow_relay() -> bool {
    std::env::var("RUSTDESK_PYROWAVE_ALLOW_RELAY")
        .map_or(false, |v| {
            let v = v.trim();
            v == "1" || v.eq_ignore_ascii_case("true")
        })
}

pub fn env_partial_deadline() -> Duration {
    let ms = std::env::var("RUSTDESK_PYROWAVE_UDP_DEADLINE_MS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map(|v| v.clamp(1, 500))
        .unwrap_or(DEFAULT_PARTIAL_DEADLINE_MS);
    Duration::from_millis(ms)
}

fn env_udp_mtu() -> u32 {
    std::env::var("RUSTDESK_PYROWAVE_UDP_MTU")
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .map(|v| v.clamp(MIN_UDP_MTU, MAX_UDP_MTU))
        .unwrap_or(DEFAULT_UDP_MTU)
}

fn env_allow_partial_frame() -> bool {
    std::env::var("RUSTDESK_PYROWAVE_UDP_ALLOW_PARTIAL")
        .ok()
        .map(|v| {
            let v = v.trim();
            !(v == "0" || v.eq_ignore_ascii_case("false"))
        })
        .unwrap_or(true)
}

pub fn parse_peer_ip(peer_id: &str) -> Option<IpAddr> {
    let trimmed = peer_id.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(ip) = trimmed.parse::<IpAddr>() {
        return Some(normalize_ip(ip));
    }
    if let Ok(addr) = trimmed.parse::<SocketAddr>() {
        return Some(normalize_ip(addr.ip()));
    }
    if let Some(stripped) = trimmed.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        if let Ok(ip) = stripped.parse::<IpAddr>() {
            return Some(normalize_ip(ip));
        }
    }
    None
}

pub async fn resolve_peer_ip(peer_id: &str, prefer_ipv6: bool) -> Option<IpAddr> {
    if let Some(ip) = parse_peer_ip(peer_id) {
        return Some(ip);
    }
    let trimmed = peer_id.trim();
    if trimmed.is_empty() || trimmed.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let lookup_target = if hbb_common::is_domain_port_str(trimmed) || trimmed.contains(':') {
        trimmed.to_owned()
    } else if trimmed.contains('.') || trimmed.eq_ignore_ascii_case("localhost") {
        format!("{trimmed}:0")
    } else {
        return None;
    };
    let resolved = hbb_common::tokio::time::timeout(
        Duration::from_millis(500),
        hbb_common::tokio::net::lookup_host(lookup_target),
    )
    .await
    .ok()?
    .ok()?;
    let mut fallback = None;
    for addr in resolved {
        let ip = normalize_ip(addr.ip());
        if ip.is_unspecified() {
            continue;
        }
        if ip.is_ipv6() == prefer_ipv6 {
            return Some(ip);
        }
        if fallback.is_none() {
            fallback = Some(ip);
        }
    }
    fallback
}

#[inline]
fn normalize_ip(ip: IpAddr) -> IpAddr {
    hbb_common::try_into_v4(SocketAddr::new(ip, 0)).ip()
}

#[inline]
fn gen_session_id() -> u64 {
    ensure_sodium_init();
    loop {
        let mut buf = [0u8; 8];
        randombytes::randombytes_into(&mut buf);
        let id = u64::from_le_bytes(buf);
        if id != 0 {
            return id;
        }
    }
}

struct NonceGenerator {
    prefix: [u8; 16],
    counter: u64,
}

impl NonceGenerator {
    fn new(direction: u8) -> Self {
        ensure_sodium_init();
        let mut prefix = [0u8; 16];
        randombytes::randombytes_into(&mut prefix);
        prefix[0] = direction;
        Self { prefix, counter: 0 }
    }

    fn next(&mut self) -> Nonce {
        let mut raw = [0u8; secretbox::NONCEBYTES];
        raw[..16].copy_from_slice(&self.prefix);
        raw[16..24].copy_from_slice(&self.counter.to_le_bytes());
        self.counter = self.counter.wrapping_add(1);
        Nonce(raw)
    }
}

pub fn seal_datagram(session_id: u64, key: &Key, nonce: &Nonce, plaintext: &[u8]) -> Vec<u8> {
    let ciphertext = secretbox::seal(plaintext, nonce, key);
    let mut out = Vec::with_capacity(OUTER_HEADER_LEN + ciphertext.len());
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&session_id.to_le_bytes());
    out.extend_from_slice(&nonce.0);
    out.extend_from_slice(&ciphertext);
    out
}

pub fn open_datagram(
    expected_session_id: u64,
    expected_dir: u8,
    key: &Key,
    datagram: &[u8],
) -> Option<Vec<u8>> {
    if datagram.len() < OUTER_HEADER_LEN + secretbox::MACBYTES {
        return None;
    }
    if datagram[0..2] != MAGIC {
        return None;
    }
    let session_id = u64::from_le_bytes(datagram[2..10].try_into().ok()?);
    if session_id != expected_session_id {
        return None;
    }
    if datagram[10] != expected_dir {
        return None;
    }
    let nonce = Nonce::from_slice(&datagram[10..OUTER_HEADER_LEN])?;
    secretbox::open(&datagram[OUTER_HEADER_LEN..], &nonce, key).ok()
}

fn encode_ctrl(msg_type: u8, token: u64) -> [u8; CTRL_PLAINTEXT_LEN] {
    let mut buf = [0u8; CTRL_PLAINTEXT_LEN];
    buf[0] = msg_type;
    buf[1..9].copy_from_slice(&token.to_le_bytes());
    buf
}

fn decode_ctrl(plaintext: &[u8]) -> Option<(u8, u64)> {
    if plaintext.len() != CTRL_PLAINTEXT_LEN {
        return None;
    }
    let token = u64::from_le_bytes(plaintext[1..9].try_into().ok()?);
    Some((plaintext[0], token))
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PyroWaveUdpStats {
    pub packets_sent: u64,
    pub packets_received: u64,
    pub packets_auth_dropped: u64,
    pub frames_complete: u64,
    pub frames_partial: u64,
    pub frames_dropped: u64,
    pub bytes_sent: u64,
    pub bytes_received: u64,
}

#[derive(Debug, Clone)]
pub struct AssembledFrame {
    pub display: u8,
    pub frames: Vec<EncodedVideoFrame>,
    pub partial: bool,
}

impl AssembledFrame {
    pub fn into_video_frame(self) -> VideoFrame {
        let mut vf = VideoFrame::new();
        vf.display = self.display as i32;
        let pyrowaves = EncodedVideoFrames {
            frames: self.frames.into(),
            ..Default::default()
        };
        vf.set_pyrowaves(pyrowaves);
        vf
    }
}

#[inline]
fn is_seq_newer(seq: u32, reference: u32) -> bool {
    let diff = seq.wrapping_sub(reference);
    diff != 0 && diff < (1u32 << 31)
}

struct PendingFrame {
    frame_seq: u32,
    pkt_total: u16,
    first_seen: Instant,
    last_seen: Instant,
    has_sequence_header: bool,
    packets: BTreeMap<u16, EncodedVideoFrame>,
}

impl PendingFrame {
    fn new(frame_seq: u32, pkt_total: u16, now: Instant) -> Self {
        Self {
            frame_seq,
            pkt_total,
            first_seen: now,
            last_seen: now,
            has_sequence_header: false,
            packets: BTreeMap::new(),
        }
    }

    fn insert(&mut self, pkt_idx: u16, pts_ms: i64, payload: &[u8], now: Instant) {
        if self.packets.contains_key(&pkt_idx) {
            return;
        }
        if now > self.last_seen {
            self.last_seen = now;
        }
        if pkt_idx == 0 && scrap::pyrowave::parse_sequence_header(payload).is_some() {
            self.has_sequence_header = true;
        }
        self.packets.insert(
            pkt_idx,
            EncodedVideoFrame {
                data: Bytes::copy_from_slice(payload),
                key: true,
                pts: pts_ms,
                ..Default::default()
            },
        );
    }

    /// Expires `idle_deadline` after the last packet of this frame arrived, capped at a bounded
    /// total span from `first_seen` so long WAN frame serializations are not prematurely truncated.
    fn expire_at(&self, idle_deadline: Duration) -> Instant {
        let max_span = (idle_deadline * 4).max(Duration::from_millis(32));
        (self.last_seen + idle_deadline).min(self.first_seen + max_span)
    }

    fn is_complete(&self) -> bool {
        self.packets.len() == self.pkt_total as usize
    }

    fn into_assembled(self, display: u8, partial: bool) -> AssembledFrame {
        AssembledFrame {
            display,
            frames: self.packets.into_values().collect(),
            partial,
        }
    }
}

#[derive(Default)]
struct DisplayAssemblyState {
    last_seq: Option<u32>,
    pending: Option<PendingFrame>,
}

pub struct FrameAssembler {
    allow_partial_frame: bool,
    displays: HashMap<u8, DisplayAssemblyState>,
}

impl FrameAssembler {
    pub fn new(allow_partial_frame: bool) -> Self {
        Self {
            allow_partial_frame,
            displays: HashMap::new(),
        }
    }

    pub fn set_allow_partial_frame(&mut self, allow: bool) {
        self.allow_partial_frame = allow;
    }

    pub fn next_deadline(&self, deadline: Duration) -> Option<Instant> {
        self.displays
            .values()
            .filter_map(|s| s.pending.as_ref().map(|p| p.expire_at(deadline)))
            .min()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_packet(
        &mut self,
        display: u8,
        frame_seq: u32,
        pkt_idx: u16,
        pkt_total: u16,
        pts_ms: i64,
        payload: &[u8],
        now: Instant,
        stats: &mut PyroWaveUdpStats,
    ) -> Option<AssembledFrame> {
        if pkt_total == 0 || pkt_idx >= pkt_total || payload.is_empty() {
            return None;
        }

        let state = self.displays.entry(display).or_default();

        if let Some(pending) = state.pending.as_mut() {
            if frame_seq == pending.frame_seq {
                if pkt_total != pending.pkt_total {
                    return None;
                }
                pending.insert(pkt_idx, pts_ms, payload, now);
                if pending.is_complete() {
                    let done = state.pending.take().unwrap();
                    state.last_seq = Some(done.frame_seq);
                    stats.frames_complete += 1;
                    return Some(done.into_assembled(display, false));
                }
                return None;
            }

            if !is_seq_newer(frame_seq, pending.frame_seq) {
                return None;
            }

            // A newer frame arrived while the current frame is still incomplete.
            let old = state.pending.take().unwrap();
            state.last_seq = Some(old.frame_seq);

            // If the incoming newer frame is already complete (single packet), prefer it over
            // emitting a stale partial frame.
            if pkt_total == 1 {
                stats.frames_dropped += 1;
                let mut fresh = PendingFrame::new(frame_seq, pkt_total, now);
                fresh.insert(pkt_idx, pts_ms, payload, now);
                state.last_seq = Some(frame_seq);
                stats.frames_complete += 1;
                return Some(fresh.into_assembled(display, false));
            }

            let flushed = if self.allow_partial_frame
                && !old.packets.is_empty()
                && old.has_sequence_header
            {
                stats.frames_partial += 1;
                Some(old.into_assembled(display, true))
            } else {
                stats.frames_dropped += 1;
                None
            };

            let mut fresh = PendingFrame::new(frame_seq, pkt_total, now);
            fresh.insert(pkt_idx, pts_ms, payload, now);
            state.pending = Some(fresh);
            return flushed;
        }

        if let Some(last) = state.last_seq {
            if !is_seq_newer(frame_seq, last) {
                return None;
            }
        }

        let mut fresh = PendingFrame::new(frame_seq, pkt_total, now);
        fresh.insert(pkt_idx, pts_ms, payload, now);
        if fresh.is_complete() {
            state.last_seq = Some(frame_seq);
            stats.frames_complete += 1;
            return Some(fresh.into_assembled(display, false));
        }
        state.pending = Some(fresh);
        None
    }

    pub fn flush_expired(
        &mut self,
        now: Instant,
        deadline: Duration,
        stats: &mut PyroWaveUdpStats,
    ) -> Vec<AssembledFrame> {
        let mut out = Vec::new();
        for (&display, state) in self.displays.iter_mut() {
            let expired = state
                .pending
                .as_ref()
                .map_or(false, |p| now >= p.expire_at(deadline));
            if !expired {
                continue;
            }
            let pending = state.pending.take().unwrap();
            state.last_seq = Some(pending.frame_seq);
            if self.allow_partial_frame
                && !pending.packets.is_empty()
                && pending.has_sequence_header
            {
                stats.frames_partial += 1;
                out.push(pending.into_assembled(display, true));
            } else {
                stats.frames_dropped += 1;
            }
        }
        out
    }
}

pub struct PyroWaveUdpServer {
    conn_id: i32,
    socket: UdpSocket,
    key: Key,
    session_id: u64,
    mtu: u32,
    packet_boundary: usize,
    peer_addr: Option<SocketAddr>,
    ready: bool,
    last_seen: Option<Instant>,
    nonce_gen: NonceGenerator,
    frame_seqs: HashMap<u8, u32>,
    stats: PyroWaveUdpStats,
}

impl Drop for PyroWaveUdpServer {
    fn drop(&mut self) {
        unregister_udp_peer(self.conn_id);
    }
}

impl PyroWaveUdpServer {
    pub async fn new(
        client_cfg: &PyroWaveUdpConfig,
        peer_ip: IpAddr,
        local_ip: Option<IpAddr>,
        conn_id: i32,
    ) -> ResultType<(Self, PyroWaveUdpConfig)> {
        ensure_sodium_init();
        if client_cfg.session_key.len() != secretbox::KEYBYTES {
            bail!(
                "invalid PyroWave UDP session_key length: {} (expected {})",
                client_cfg.session_key.len(),
                secretbox::KEYBYTES
            );
        }
        if client_cfg.session_id == 0 {
            bail!("invalid PyroWave UDP session_id: 0");
        }
        if !(MIN_UDP_MTU..=MAX_UDP_MTU).contains(&client_cfg.mtu) {
            bail!(
                "invalid PyroWave UDP mtu: {} (expected {}..={})",
                client_cfg.mtu,
                MIN_UDP_MTU,
                MAX_UDP_MTU
            );
        }

        let key = Key::from_slice(&client_cfg.session_key)
            .ok_or_else(|| anyhow!("failed to construct secretbox key"))?;
        let peer_ip = normalize_ip(peer_ip);
        let bind_addr = match peer_ip {
            IpAddr::V4(_) => SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0),
            IpAddr::V6(_) => SocketAddr::new(IpAddr::V6(Ipv6Addr::UNSPECIFIED), 0),
        };
        let socket = UdpSocket::bind(bind_addr).await?;
        configure_udp_socket_buffers(&socket);
        let local_port = socket.local_addr()?.port();
        let packet_boundary = (client_cfg.mtu as usize).saturating_sub(UDP_HEADER_OVERHEAD);

        let host_hint = local_ip
            .map(normalize_ip)
            .filter(|ip| !ip.is_unspecified() && ip.is_ipv4() == peer_ip.is_ipv4())
            .map(|ip| ip.to_string())
            .unwrap_or_default();

        let reply_cfg = PyroWaveUdpConfig {
            udp_port: local_port as u32,
            session_key: Bytes::new(),
            session_id: client_cfg.session_id,
            allow_partial_frame: client_cfg.allow_partial_frame,
            mtu: client_cfg.mtu,
            host_hint,
            ..Default::default()
        };

        Ok((
            Self {
                conn_id,
                socket,
                key,
                session_id: client_cfg.session_id,
                mtu: client_cfg.mtu,
                packet_boundary,
                peer_addr: None,
                ready: false,
                last_seen: None,
                nonce_gen: NonceGenerator::new(DIR_SERVER_TO_CLIENT),
                frame_seqs: HashMap::new(),
                stats: PyroWaveUdpStats::default(),
            },
            reply_cfg,
        ))
    }

    pub fn socket(&self) -> &UdpSocket {
        &self.socket
    }

    pub fn is_ready(&self) -> bool {
        self.ready
    }

    pub fn packet_boundary(&self) -> usize {
        self.packet_boundary
    }

    pub fn stats(&self) -> PyroWaveUdpStats {
        self.stats
    }

    pub fn on_datagram(&mut self, data: &[u8], src: SocketAddr) -> Option<Vec<u8>> {
        self.stats.bytes_received += data.len() as u64;
        let Some(plaintext) = open_datagram(self.session_id, DIR_CLIENT_TO_SERVER, &self.key, data)
        else {
            self.stats.packets_auth_dropped += 1;
            return None;
        };
        self.stats.packets_received += 1;

        let (msg_type, token) = decode_ctrl(&plaintext)?;
        if msg_type != MSG_PING {
            return None;
        }
        let first_ready = !self.ready;
        self.peer_addr = Some(src);
        self.ready = true;
        self.last_seen = Some(Instant::now());
        register_udp_peer(self.conn_id, self.packet_boundary);
        if first_ready {
            log::info!(
                "#{} PyroWave UDP peer ready at {} (boundary={})",
                self.conn_id,
                src,
                self.packet_boundary
            );
        }
        let pong = encode_ctrl(MSG_PONG, token);
        let nonce = self.nonce_gen.next();
        Some(seal_datagram(self.session_id, &self.key, &nonce, &pong))
    }

    pub async fn send_raw(&mut self, data: &[u8], dst: SocketAddr) -> ResultType<()> {
        let sent = self.socket.send_to(data, dst).await?;
        self.stats.packets_sent += 1;
        self.stats.bytes_sent += sent as u64;
        Ok(())
    }

    pub async fn send_video_frame(&mut self, vf: &VideoFrame) -> ResultType<bool> {
        if !self.ready {
            return Ok(false);
        }
        let Some(last_seen) = self.last_seen else {
            return Ok(false);
        };
        if last_seen.elapsed() > SERVER_PEER_TIMEOUT {
            log::info!(
                "#{} PyroWave UDP keepalive expired; falling back to TCP",
                self.conn_id
            );
            self.ready = false;
            unregister_udp_peer(self.conn_id);
            return Ok(false);
        }
        let Some(peer_addr) = self.peer_addr else {
            return Ok(false);
        };

        let Some(video_frame::Union::Pyrowaves(pyrowaves)) = &vf.union else {
            return Ok(false);
        };
        if vf.display < 0 || vf.display > u8::MAX as i32 {
            return Ok(false);
        }
        let pkt_total = pyrowaves.frames.len();
        if pkt_total == 0 || pkt_total > u16::MAX as usize {
            return Ok(false);
        }
        let max_payload = (self.mtu as usize).saturating_sub(VIDEO_DATAGRAM_OVERHEAD);
        if !pyrowaves
            .frames
            .iter()
            .all(|f| !f.data.is_empty() && f.data.len() <= max_payload)
        {
            return Ok(false);
        }

        let display = vf.display as u8;
        let seq_entry = self.frame_seqs.entry(display).or_insert(0);
        *seq_entry = seq_entry.wrapping_add(1);
        let frame_seq = *seq_entry;
        let pkt_total_u16 = pkt_total as u16;

        let mut plaintext = Vec::with_capacity(VIDEO_PKT_HEADER_LEN + max_payload);
        for (idx, pkt) in pyrowaves.frames.iter().enumerate() {
            plaintext.clear();
            plaintext.push(MSG_VIDEO_PKT);
            plaintext.push(display);
            plaintext.extend_from_slice(&frame_seq.to_le_bytes());
            plaintext.extend_from_slice(&(idx as u16).to_le_bytes());
            plaintext.extend_from_slice(&pkt_total_u16.to_le_bytes());
            plaintext.push(0u8);
            plaintext.extend_from_slice(&pkt.pts.to_le_bytes());
            plaintext.extend_from_slice(&pkt.data);

            let nonce = self.nonce_gen.next();
            let datagram = seal_datagram(self.session_id, &self.key, &nonce, &plaintext);
            let sent = self.socket.send_to(&datagram, peer_addr).await?;
            self.stats.packets_sent += 1;
            self.stats.bytes_sent += sent as u64;
        }

        self.stats.frames_complete += 1;
        Ok(true)
    }
}

pub struct PyroWaveUdpClient {
    socket: UdpSocket,
    key: Key,
    session_id: u64,
    known_peer_ip: Option<IpAddr>,
    server_addr: Option<SocketAddr>,
    ready: bool,
    deadline: Duration,
    last_ping_sent: Option<Instant>,
    ping_token: u64,
    prev_ping_token: u64,
    nonce_gen: NonceGenerator,
    assembler: FrameAssembler,
    stats: PyroWaveUdpStats,
}

impl PyroWaveUdpClient {
    pub async fn new(
        ipv6: bool,
        known_peer_ip: Option<IpAddr>,
    ) -> ResultType<(Self, PyroWaveUdpConfig)> {
        ensure_sodium_init();
        let bind_addr = if ipv6 {
            SocketAddr::new(IpAddr::V6(Ipv6Addr::UNSPECIFIED), 0)
        } else {
            SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0)
        };
        let socket = UdpSocket::bind(bind_addr).await?;
        configure_udp_socket_buffers(&socket);
        let local_port = socket.local_addr()?.port();
        let key = secretbox::gen_key();
        let session_id = gen_session_id();
        let mtu = env_udp_mtu();
        let allow_partial_frame = env_allow_partial_frame();
        let deadline = env_partial_deadline();

        let cfg = PyroWaveUdpConfig {
            udp_port: local_port as u32,
            session_key: Bytes::copy_from_slice(&key.0),
            session_id,
            allow_partial_frame,
            mtu,
            host_hint: String::new(),
            ..Default::default()
        };

        Ok((
            Self {
                socket,
                key,
                session_id,
                known_peer_ip: known_peer_ip.map(normalize_ip),
                server_addr: None,
                ready: false,
                deadline,
                last_ping_sent: None,
                ping_token: 0,
                prev_ping_token: 0,
                nonce_gen: NonceGenerator::new(DIR_CLIENT_TO_SERVER),
                assembler: FrameAssembler::new(allow_partial_frame),
                stats: PyroWaveUdpStats::default(),
            },
            cfg,
        ))
    }

    pub fn socket(&self) -> &UdpSocket {
        &self.socket
    }

    pub fn is_ready(&self) -> bool {
        self.ready
    }

    pub fn deadline(&self) -> Duration {
        self.deadline
    }

    pub fn next_deadline(&self) -> Option<Instant> {
        self.assembler.next_deadline(self.deadline)
    }

    pub fn stats(&self) -> PyroWaveUdpStats {
        self.stats
    }

    fn next_ping_token(&mut self) -> u64 {
        self.prev_ping_token = self.ping_token;
        self.ping_token = self.ping_token.wrapping_add(1);
        if self.ping_token == 0 {
            self.ping_token = 1;
        }
        self.ping_token
    }

    fn is_expected_pong_token(&self, token: u64) -> bool {
        token != 0 && (token == self.ping_token || token == self.prev_ping_token)
    }

    fn build_ping_with_token(&mut self, token: u64) -> Vec<u8> {
        let ping = encode_ctrl(MSG_PING, token);
        let nonce = self.nonce_gen.next();
        seal_datagram(self.session_id, &self.key, &nonce, &ping)
    }

    pub async fn on_server_config(
        &mut self,
        cfg: &PyroWaveUdpConfig,
    ) -> ResultType<Option<SocketAddr>> {
        if cfg.session_id != self.session_id {
            bail!(
                "PyroWave UDP session_id mismatch: got {}, expected {}",
                cfg.session_id,
                self.session_id
            );
        }
        if cfg.udp_port == 0 || cfg.udp_port > u16::MAX as u32 {
            bail!("invalid server PyroWave UDP port: {}", cfg.udp_port);
        }
        self.assembler.set_allow_partial_frame(cfg.allow_partial_frame);

        let port = cfg.udp_port as u16;
        let local_is_v6 = self.socket.local_addr()?.is_ipv6();
        let mut candidates = Vec::new();

        if let Some(hint_ip) = parse_peer_ip(&cfg.host_hint) {
            if !hint_ip.is_unspecified() && hint_ip.is_ipv6() == local_is_v6 {
                candidates.push(SocketAddr::new(hint_ip, port));
            }
        }
        if let Some(known_ip) = self.known_peer_ip {
            if !known_ip.is_unspecified() && known_ip.is_ipv6() == local_is_v6 {
                let addr = SocketAddr::new(known_ip, port);
                if !candidates.contains(&addr) {
                    candidates.push(addr);
                }
            }
        }

        let primary = candidates.first().copied();
        if let Some(primary_addr) = primary {
            self.server_addr = Some(primary_addr);
            let token = self.next_ping_token();
            for addr in candidates {
                let ping = self.build_ping_with_token(token);
                if let Ok(sent) = self.socket.send_to(&ping, addr).await {
                    self.stats.packets_sent += 1;
                    self.stats.bytes_sent += sent as u64;
                }
            }
            self.last_ping_sent = Some(Instant::now());
        }
        Ok(primary)
    }

    pub fn on_datagram(
        &mut self,
        data: &[u8],
        src: SocketAddr,
        now: Instant,
    ) -> Option<AssembledFrame> {
        self.stats.bytes_received += data.len() as u64;
        let Some(plaintext) = open_datagram(self.session_id, DIR_SERVER_TO_CLIENT, &self.key, data)
        else {
            self.stats.packets_auth_dropped += 1;
            return None;
        };
        self.stats.packets_received += 1;

        let &msg_type = plaintext.first()?;
        match msg_type {
            MSG_PONG => {
                let (_, token) = decode_ctrl(&plaintext)?;
                if !self.is_expected_pong_token(token) {
                    return None;
                }
                let first_ready = !self.ready;
                self.ready = true;
                self.server_addr = Some(src);
                if first_ready {
                    log::info!("PyroWave UDP client ready (server={src})");
                }
                None
            }
            MSG_VIDEO_PKT => {
                if plaintext.len() <= VIDEO_PKT_HEADER_LEN {
                    return None;
                }
                if !self.ready {
                    self.ready = true;
                    self.server_addr = Some(src);
                }
                let display = plaintext[1];
                let frame_seq = u32::from_le_bytes(plaintext[2..6].try_into().ok()?);
                let pkt_idx = u16::from_le_bytes(plaintext[6..8].try_into().ok()?);
                let pkt_total = u16::from_le_bytes(plaintext[8..10].try_into().ok()?);
                let _flags = plaintext[10];
                let pts_ms = i64::from_le_bytes(plaintext[11..19].try_into().ok()?);
                let payload = &plaintext[19..];
                self.assembler.push_packet(
                    display,
                    frame_seq,
                    pkt_idx,
                    pkt_total,
                    pts_ms,
                    payload,
                    now,
                    &mut self.stats,
                )
            }
            _ => None,
        }
    }

    pub fn flush_expired(&mut self, now: Instant) -> Vec<AssembledFrame> {
        self.assembler
            .flush_expired(now, self.deadline, &mut self.stats)
    }

    pub fn maybe_ping(&mut self, now: Instant) -> Option<(SocketAddr, Vec<u8>)> {
        let addr = self.server_addr?;
        if let Some(last) = self.last_ping_sent {
            if now.saturating_duration_since(last) < KEEPALIVE_INTERVAL {
                return None;
            }
        }
        self.last_ping_sent = Some(now);
        let token = self.next_ping_token();
        Some((addr, self.build_ping_with_token(token)))
    }

    pub async fn send_keepalive_if_due(&mut self, now: Instant) {
        if let Some((addr, ping)) = self.maybe_ping(now) {
            if let Ok(sent) = self.socket.send_to(&ping, addr).await {
                self.stats.packets_sent += 1;
                self.stats.bytes_sent += sent as u64;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hbb_common::tokio;
    use scrap::{
        codec::{EncoderApi, EncoderCfg},
        pyrowave::{self, PyroWaveDecoder, PyroWaveEncoder, PyroWaveEncoderConfig},
        EncodeInput, EncodeYuvFormat, ImageFormat, ImageRgb,
    };
    use std::os::raw::c_int;

    fn make_seq_header_payload(width: u32, height: u32, seq: u8, extra: &[u8]) -> Vec<u8> {
        let w0: u32 = ((width - 1) & 0x3FFF)
            | (((height - 1) & 0x3FFF) << 14)
            | (((seq as u32) & 0x7) << 28)
            | (1 << 31);
        let w1: u32 = 16; // code=0 (START_OF_FRAME), total_blocks=16
        let mut out = Vec::with_capacity(8 + extra.len());
        out.extend_from_slice(&w0.to_le_bytes());
        out.extend_from_slice(&w1.to_le_bytes());
        out.extend_from_slice(extra);
        out
    }

    static TEST_REGISTRY_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    #[tokio::test]
    async fn test_udp_crypto_roundtrip_and_tamper_rejection() {
        let _registry_guard = TEST_REGISTRY_LOCK.lock().await;
        ensure_sodium_init();
        let key = secretbox::gen_key();
        let wrong_key = secretbox::gen_key();
        let session_id = 0x1122_3344_5566_7788u64;
        let mut c2s_gen = NonceGenerator::new(DIR_CLIENT_TO_SERVER);
        let mut s2c_gen = NonceGenerator::new(DIR_SERVER_TO_CLIENT);

        // PING roundtrip (client -> server)
        let ping_plain = encode_ctrl(MSG_PING, 0xCAFE_BABE_DEAD_BEEF);
        let n1 = c2s_gen.next();
        let dg1 = seal_datagram(session_id, &key, &n1, &ping_plain);
        let dec1 = open_datagram(session_id, DIR_CLIENT_TO_SERVER, &key, &dg1)
            .expect("valid PING datagram");
        assert_eq!(decode_ctrl(&dec1), Some((MSG_PING, 0xCAFE_BABE_DEAD_BEEF)));
        // Direction mismatch rejected
        assert!(open_datagram(session_id, DIR_SERVER_TO_CLIENT, &key, &dg1).is_none());

        // PONG roundtrip (server -> client)
        let pong_plain = encode_ctrl(MSG_PONG, 0xCAFE_BABE_DEAD_BEEF);
        let n2 = s2c_gen.next();
        assert_ne!(n1.0, n2.0, "nonces must advance monotonically");
        let dg2 = seal_datagram(session_id, &key, &n2, &pong_plain);
        let dec2 = open_datagram(session_id, DIR_SERVER_TO_CLIENT, &key, &dg2)
            .expect("valid PONG datagram");
        assert_eq!(decode_ctrl(&dec2), Some((MSG_PONG, 0xCAFE_BABE_DEAD_BEEF)));
        assert!(open_datagram(session_id, DIR_CLIENT_TO_SERVER, &key, &dg2).is_none());

        // VIDEO_PKT roundtrip (server -> client)
        let mut video_plain = vec![MSG_VIDEO_PKT, 0];
        video_plain.extend_from_slice(&42u32.to_le_bytes());
        video_plain.extend_from_slice(&1u16.to_le_bytes());
        video_plain.extend_from_slice(&5u16.to_le_bytes());
        video_plain.push(0u8);
        video_plain.extend_from_slice(&1234i64.to_le_bytes());
        video_plain.extend_from_slice(&[0xAB; 256]);
        let n3 = s2c_gen.next();
        let dg3 = seal_datagram(session_id, &key, &n3, &video_plain);
        let dec3 = open_datagram(session_id, DIR_SERVER_TO_CLIENT, &key, &dg3)
            .expect("valid VIDEO_PKT datagram");
        assert_eq!(dec3, video_plain);

        // Wrong MAGIC rejected
        let mut bad_magic = dg3.clone();
        bad_magic[0] ^= 0xFF;
        assert!(open_datagram(session_id, DIR_SERVER_TO_CLIENT, &key, &bad_magic).is_none());

        // Wrong session_id rejected (header tamper)
        let mut bad_sid = dg3.clone();
        bad_sid[2] ^= 0x01;
        assert!(open_datagram(session_id, DIR_SERVER_TO_CLIENT, &key, &bad_sid).is_none());
        assert!(open_datagram(session_id ^ 1, DIR_SERVER_TO_CLIENT, &key, &dg3).is_none());

        // Tampered nonce / direction byte rejected
        let mut bad_dir = dg3.clone();
        bad_dir[10] = DIR_CLIENT_TO_SERVER;
        assert!(open_datagram(session_id, DIR_CLIENT_TO_SERVER, &key, &bad_dir).is_none());
        let mut bad_nonce = dg3.clone();
        bad_nonce[11] ^= 0x80;
        assert!(open_datagram(session_id, DIR_SERVER_TO_CLIENT, &key, &bad_nonce).is_none());

        // Tampered ciphertext / MAC rejected
        let mut bad_ct = dg3.clone();
        let last = bad_ct.len() - 1;
        bad_ct[last] ^= 0x01;
        assert!(open_datagram(session_id, DIR_SERVER_TO_CLIENT, &key, &bad_ct).is_none());

        // Wrong key rejected
        assert!(open_datagram(session_id, DIR_SERVER_TO_CLIENT, &wrong_key, &dg3).is_none());

        // Truncated datagram rejected
        assert!(open_datagram(
            session_id,
            DIR_SERVER_TO_CLIENT,
            &key,
            &dg3[..OUTER_HEADER_LEN]
        )
        .is_none());

        // Reflection protection: reflecting a server-signed PONG back to the server from an
        // attacker address must be rejected with packets_auth_dropped incremented and peer_addr
        // left unchanged.
        let loopback = IpAddr::V4(Ipv4Addr::LOCALHOST);
        let (mut client, client_cfg) = PyroWaveUdpClient::new(false, Some(loopback))
            .await
            .expect("create UDP client");
        let (mut server, server_cfg) =
            PyroWaveUdpServer::new(&client_cfg, loopback, Some(loopback), -92002)
                .await
                .expect("create UDP server");
        let client_addr: SocketAddr = "127.0.0.1:41001".parse().unwrap();
        let attacker_addr: SocketAddr = "127.0.0.1:49999".parse().unwrap();

        let _ = client
            .on_server_config(&server_cfg)
            .await
            .expect("on_server_config");
        let valid_ping = client.build_ping_with_token(client.ping_token);
        let server_pong = server
            .on_datagram(&valid_ping, client_addr)
            .expect("server responds with signed PONG");
        assert_eq!(server.peer_addr, Some(client_addr));
        assert_eq!(server.stats().packets_auth_dropped, 0);

        // Reflect server's own PONG back to server from attacker_addr
        assert!(server.on_datagram(&server_pong, attacker_addr).is_none());
        assert_eq!(server.stats().packets_auth_dropped, 1);
        assert_eq!(server.peer_addr, Some(client_addr));

        // Client rejects PONG with mismatched ping token, accepts matching token
        let wrong_token_pong = {
            let plain = encode_ctrl(MSG_PONG, client.ping_token.wrapping_add(99));
            let nonce = server.nonce_gen.next();
            seal_datagram(server.session_id, &server.key, &nonce, &plain)
        };
        let orig_server_addr = client.server_addr;
        assert!(client
            .on_datagram(&wrong_token_pong, attacker_addr, Instant::now())
            .is_none());
        assert!(!client.is_ready());
        assert_eq!(client.server_addr, orig_server_addr);

        let real_server_addr: SocketAddr =
            SocketAddr::new(loopback, server_cfg.udp_port as u16);
        assert!(client
            .on_datagram(&server_pong, real_server_addr, Instant::now())
            .is_none());
        assert!(client.is_ready());
        assert_eq!(client.server_addr, Some(real_server_addr));
    }

    #[test]
    fn test_frame_assembler_complete_partial_and_reordering() {
        let mut asm = FrameAssembler::new(true);
        let mut stats = PyroWaveUdpStats::default();
        let t0 = Instant::now();
        let deadline = Duration::from_millis(8);

        let hdr_pkt = make_seq_header_payload(1280, 720, 1, &[1, 2, 3, 4]);
        let body1 = vec![0x11u8; 32];
        let body2 = vec![0x22u8; 32];

        // 1) Out-of-order + duplicate deduplication -> immediate complete emission in pkt_idx order
        assert!(asm
            .push_packet(0, 10, 2, 3, 100, &body2, t0, &mut stats)
            .is_none());
        // Duplicate pkt_idx 2 must not trigger early completion
        assert!(asm
            .push_packet(0, 10, 2, 3, 100, &body2, t0, &mut stats)
            .is_none());
        assert!(asm
            .push_packet(0, 10, 0, 3, 100, &hdr_pkt, t0, &mut stats)
            .is_none());
        let f1 = asm
            .push_packet(0, 10, 1, 3, 100, &body1, t0, &mut stats)
            .expect("frame 10 should complete on 3rd unique packet");
        assert_eq!(f1.display, 0);
        assert!(!f1.partial);
        assert_eq!(f1.frames.len(), 3);
        assert_eq!(f1.frames[0].data.as_ref(), hdr_pkt.as_slice());
        assert_eq!(f1.frames[1].data.as_ref(), body1.as_slice());
        assert_eq!(f1.frames[2].data.as_ref(), body2.as_slice());
        assert!(f1.frames.iter().all(|f| f.key && f.pts == 100));
        assert_eq!(stats.frames_complete, 1);

        // Stale frame (seq <= 10) must be ignored
        assert!(asm
            .push_packet(0, 9, 0, 1, 90, &hdr_pkt, t0, &mut stats)
            .is_none());
        assert!(asm
            .push_packet(0, 10, 0, 1, 100, &hdr_pkt, t0, &mut stats)
            .is_none());

        // 2) Incomplete frame with sequence header flushed when newer frame arrives
        assert!(asm
            .push_packet(0, 11, 0, 3, 110, &hdr_pkt, t0, &mut stats)
            .is_none());
        assert!(asm
            .push_packet(0, 11, 2, 3, 110, &body2, t0, &mut stats)
            .is_none());
        let partial = asm
            .push_packet(0, 12, 0, 3, 120, &hdr_pkt, t0, &mut stats)
            .expect("newer seq 12 must flush incomplete seq 11 as partial");
        assert!(partial.partial);
        assert_eq!(partial.frames.len(), 2);
        assert_eq!(partial.frames[0].data.as_ref(), hdr_pkt.as_slice());
        assert_eq!(partial.frames[1].data.as_ref(), body2.as_slice());
        assert_eq!(stats.frames_partial, 1);

        // 3) Deadline expiry flushes pending seq 12 as partial
        assert!(asm
            .flush_expired(t0 + Duration::from_millis(5), deadline, &mut stats)
            .is_empty());
        let expired = asm.flush_expired(t0 + Duration::from_millis(9), deadline, &mut stats);
        assert_eq!(expired.len(), 1);
        assert!(expired[0].partial);
        assert_eq!(expired[0].frames.len(), 1);
        assert_eq!(stats.frames_partial, 2);

        // 4) Incomplete frame WITHOUT packet 0 sequence header must be dropped, even if a
        // non-zero packet happens to start with sequence-header-like bytes.
        let t1 = t0 + Duration::from_millis(20);
        assert!(asm
            .push_packet(0, 13, 1, 3, 130, &hdr_pkt, t1, &mut stats)
            .is_none());
        let expired2 = asm.flush_expired(t1 + Duration::from_millis(10), deadline, &mut stats);
        assert!(expired2.is_empty());
        assert_eq!(stats.frames_dropped, 1);

        // 5) u32 wraparound: u32::MAX -> 0 -> 1
        let mut wrap_asm = FrameAssembler::new(true);
        let mut wrap_stats = PyroWaveUdpStats::default();
        let w1 = wrap_asm
            .push_packet(1, u32::MAX, 0, 1, 1, &hdr_pkt, t0, &mut wrap_stats)
            .expect("seq u32::MAX completes");
        assert_eq!(w1.display, 1);
        let w2 = wrap_asm
            .push_packet(1, 0, 0, 1, 2, &hdr_pkt, t0, &mut wrap_stats)
            .expect("wrapped seq 0 is newer than u32::MAX");
        assert_eq!(w2.display, 1);
        assert!(wrap_asm
            .push_packet(1, u32::MAX, 0, 1, 1, &hdr_pkt, t0, &mut wrap_stats)
            .is_none());
        assert_eq!(wrap_stats.frames_complete, 2);

        // 6) allow_partial_frame = false drops incomplete frame even with sequence header
        let mut strict_asm = FrameAssembler::new(false);
        let mut strict_stats = PyroWaveUdpStats::default();
        assert!(strict_asm
            .push_packet(0, 1, 0, 2, 10, &hdr_pkt, t0, &mut strict_stats)
            .is_none());
        assert!(strict_asm
            .flush_expired(t0 + Duration::from_millis(10), deadline, &mut strict_stats)
            .is_empty());
        assert_eq!(strict_stats.frames_partial, 0);
        assert_eq!(strict_stats.frames_dropped, 1);
    }

    fn make_synthetic_bgra(w: usize, h: usize) -> Vec<u8> {
        let mut bgra = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) * 4;
                let gx = (x * 255 / w.max(1)) as u8;
                let gy = (y * 255 / h.max(1)) as u8;
                let bar = if ((x / 32) + (y / 32)) % 2 == 0 { 36 } else { 0 };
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
            scrap::ARGBToI420(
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
        assert_eq!(res, 0, "ARGBToI420 failed: {res}");
        yuv
    }

    fn compute_psnr_plane(
        a: &[u8],
        a_stride: usize,
        b: &[u8],
        b_stride: usize,
        w: usize,
        h: usize,
    ) -> f64 {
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

    #[tokio::test]
    async fn test_udp_loopback_handshake_and_pyrowave_packet_loss_recovery() {
        let _registry_guard = TEST_REGISTRY_LOCK.lock().await;
        assert!(
            pyrowave::is_encode_available() && pyrowave::is_decode_available(),
            "PyroWave Vulkan library/GPU must be available for UDP loopback recovery test"
        );

        let conn_id = -92001;
        let loopback = IpAddr::V4(Ipv4Addr::LOCALHOST);

        let (mut client, client_cfg) = PyroWaveUdpClient::new(false, Some(loopback))
            .await
            .expect("create UDP client");
        let (mut server, server_cfg) =
            PyroWaveUdpServer::new(&client_cfg, loopback, Some(loopback), conn_id)
                .await
                .expect("create UDP server");
        assert_eq!(server.packet_boundary(), 1180);
        assert!(server_cfg.session_key.is_empty());
        assert_eq!(server_cfg.host_hint, "127.0.0.1");

        // 1) Real loopback UDP handshake (PING -> PONG)
        let target = client
            .on_server_config(&server_cfg)
            .await
            .expect("client on_server_config")
            .expect("candidate server addr");
        assert_eq!(target.port(), server_cfg.udp_port as u16);

        let mut buf = [0u8; MAX_DATAGRAM_BUF];
        let (n, src) = tokio::time::timeout(Duration::from_secs(2), server.socket().recv_from(&mut buf))
            .await
            .expect("server recv PING timeout")
            .expect("server recv PING");
        let pong = server
            .on_datagram(&buf[..n], src)
            .expect("server should reply with encrypted PONG");
        assert!(server.is_ready());
        assert_eq!(active_packet_boundary(), Some(1180));
        server.send_raw(&pong, src).await.expect("send PONG");

        let (n, src) = tokio::time::timeout(Duration::from_secs(2), client.socket().recv_from(&mut buf))
            .await
            .expect("client recv PONG timeout")
            .expect("client recv PONG");
        assert!(client.on_datagram(&buf[..n], src, Instant::now()).is_none());
        assert!(client.is_ready());

        // 2) Real GPU PyroWave encode (1280x720, packet_boundary = 1180)
        let (w, h) = (1280, 720);
        let cfg = EncoderCfg::PyroWave(PyroWaveEncoderConfig {
            width: w,
            height: h,
            quality: 1.0,
            keyframe_interval: None,
            packet_boundary: None,
        });
        let mut enc = PyroWaveEncoder::new(cfg, false).expect("create PyroWave encoder");
        EncoderApi::set_packet_boundary(&mut enc, active_packet_boundary().unwrap());
        let yuvfmt = enc.yuvfmt();
        let bgra = make_synthetic_bgra(w, h);
        let yuv = bgra_to_i420(&bgra, &yuvfmt);
        let mut dec = PyroWaveDecoder::new().expect("create PyroWave decoder");

        // Helper to run one frame over real loopback UDP with configurable drop-every-N on non-header packets.
        // `drop_mod == 0` -> 0% loss; `20` -> ~5% loss; `10` -> ~10% loss.
        for &(label, pts, drop_mod) in &[("0%_loss", 100i64, 0usize), ("5%_loss", 133, 20), ("10%_loss", 166, 10)] {
            let t_start = Instant::now();
            let vf = enc
                .encode_to_message(EncodeInput::YUV(&yuv), pts)
                .expect("encode frame");
            let total_pkts = match &vf.union {
                Some(video_frame::Union::Pyrowaves(p)) => p.frames.len(),
                other => panic!("expected Pyrowaves, got {other:?}"),
            };
            assert!(
                total_pkts >= 20,
                "expected >= 20 MTU packets at boundary=1180, got {total_pkts}"
            );

            let (sent_res, raw_dgrams) = tokio::join!(
                server.send_video_frame(&vf),
                async {
                    let mut received = Vec::with_capacity(total_pkts);
                    let mut rx_buf = [0u8; MAX_DATAGRAM_BUF];
                    for _ in 0..total_pkts {
                        let (n, src) = tokio::time::timeout(
                            Duration::from_secs(2),
                            client.socket().recv_from(&mut rx_buf),
                        )
                        .await
                        .expect("recv video datagram timeout")
                        .expect("recv video datagram");
                        received.push((rx_buf[..n].to_vec(), src));
                    }
                    received
                }
            );
            let sent = sent_res.expect("UDP send_video_frame");
            assert!(sent, "UDP server must transmit MTU-sized PyroWave frame");

            // Deliver to client, simulating packet loss on non-header datagrams.
            let mut dropped = 0usize;
            let mut assembled = None;
            let recv_now = Instant::now();
            for (i, (dg, src)) in raw_dgrams.into_iter().enumerate() {
                if drop_mod > 0 && i > 0 && i % drop_mod == drop_mod - 1 {
                    dropped += 1;
                    continue;
                }
                if let Some(frame) = client.on_datagram(&dg, src, recv_now) {
                    assembled = Some(frame);
                }
            }

            if drop_mod == 0 {
                let frame = assembled.expect("0% loss must complete immediately without flush");
                assert!(!frame.partial);
                assembled = Some(frame);
            } else {
                assert!(dropped > 0, "expected >= 1 dropped datagram for {label}");
                assert!(assembled.is_none(), "partial frame should await deadline flush");
                let mut flushed =
                    client.flush_expired(recv_now + client.deadline() + Duration::from_millis(1));
                assert_eq!(flushed.len(), 1, "expected 1 flushed partial frame for {label}");
                let frame = flushed.remove(0);
                assert!(frame.partial);
                assembled = Some(frame);
            }

            let assembled = assembled.unwrap();
            let allow_partial = assembled.partial;
            let vf_out = assembled.into_video_frame();
            let frames_out = match &vf_out.union {
                Some(video_frame::Union::Pyrowaves(p)) => &p.frames,
                _ => unreachable!(),
            };

            let mut rgb = ImageRgb::new(ImageFormat::ARGB, 1);
            let t_dec = Instant::now();
            let decoded = dec
                .decode(frames_out, &mut rgb, allow_partial)
                .expect("decode UDP frame");
            let dec_us = t_dec.elapsed().as_micros();
            let total_us = t_start.elapsed().as_micros();

            assert!(decoded, "expected frame to decode cleanly under {label}");
            assert_eq!((rgb.w, rgb.h), (w, h));
            let (dy, _, _) = dec.last_planes();
            let y_psnr = compute_psnr_plane(&yuv, yuvfmt.stride[0], dy, w, w, h);
            let rgb_psnr = compute_psnr_argb(&bgra, &rgb.raw, w, h);

            println!(
                "[test_udp_loopback {label}] {w}x{h} pkts={total_pkts} dropped={dropped} ({:.1}%) partial={allow_partial} encode={}us decode={}us total={}us Y_PSNR={:.2}dB RGB_PSNR={:.2}dB",
                100.0 * dropped as f64 / total_pkts as f64,
                enc.last_encode_us(),
                dec_us,
                total_us,
                y_psnr,
                rgb_psnr
            );

            assert!(
                y_psnr > 28.0,
                "{label}: expected Y PSNR > 28 dB, got {y_psnr:.2}"
            );
            assert!(
                rgb_psnr > 28.0,
                "{label}: expected RGB PSNR > 28 dB, got {rgb_psnr:.2}"
            );
        }

        let s_stats = server.stats();
        let c_stats = client.stats();
        println!("[test_udp_loopback] server_stats={s_stats:?}");
        println!("[test_udp_loopback] client_stats={c_stats:?}");
        assert_eq!(s_stats.frames_complete, 3);
        assert_eq!(c_stats.frames_complete, 1);
        assert_eq!(c_stats.frames_partial, 2);
        assert_eq!(c_stats.frames_dropped, 0);
        assert_eq!(c_stats.packets_auth_dropped, 0);
        assert_eq!(s_stats.packets_auth_dropped, 0);

        // Verify Drop cleans up active_packet_boundary registry.
        drop(server);
        assert_eq!(active_packet_boundary(), None);
    }
}
