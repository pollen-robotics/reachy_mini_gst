// SPDX-License-Identifier: Apache-2.0

//! A Reachy Mini motor bus on a pty: nine XL330s speaking Dynamixel 2.0,
//! for the tests and for running the daemon without a robot.
//!
//! Present positions echo the goals, so FK of what the sink wrote is the
//! pose the pipeline commanded. A test can set a motor's hardware error
//! register or silence the whole bus.

use std::ffi::{CStr, c_char};
use std::fs::File;
use std::io::{Read, Write};
use std::os::fd::FromRawFd;
use std::sync::{Arc, Mutex};
use std::thread;

unsafe extern "C" {
    fn posix_openpt(flags: i32) -> i32;
    fn grantpt(fd: i32) -> i32;
    fn unlockpt(fd: i32) -> i32;
    fn ptsname(fd: i32) -> *const c_char;
}

pub const IDS: [u8; 9] = [10, 11, 12, 13, 14, 15, 16, 17, 18];
pub const TORQUE_ENABLE: u16 = 64;
pub const HARDWARE_ERROR_STATUS: u16 = 70;
pub const GOAL_PWM: u16 = 100;
pub const GOAL_POSITION: u16 = 116;
pub const PRESENT_POSITION: u16 = 132;
pub const PRESENT_INPUT_VOLTAGE: u16 = 144;

/// The daemon's sleep joints: body yaw, stewart 1..6, antennas (rad).
pub const SLEEP_JOINTS: [f64; 9] = [
    0.0,
    -0.9848156658225817,
    1.2624661884298831,
    -0.24390294527381684,
    0.20555342557667577,
    -1.2363885150358267,
    1.0032234352772091,
    -3.05,
    3.05,
];

/// rustypot's XL330 conversions.
pub fn rad_to_raw(rad: f64) -> i32 {
    (4096.0 * (std::f64::consts::PI + rad) / (2.0 * std::f64::consts::PI)) as i32
}

pub fn raw_to_rad(raw: i32) -> f64 {
    2.0 * std::f64::consts::PI * f64::from(raw) / 4096.0 - std::f64::consts::PI
}

#[derive(Default)]
pub struct Motors {
    /// 256-byte control table per motor, indexed by position in IDS.
    pub regs: Vec<[u8; 256]>,
    /// No motor answers anything while set.
    pub silent: bool,
    /// Instruction packets seen, by instruction byte.
    pub seen: Vec<u8>,
}

impl Motors {
    fn index(id: u8) -> Option<usize> {
        IDS.iter().position(|i| *i == id)
    }

    pub fn reg_u8(&self, id: u8, addr: u16) -> u8 {
        self.regs[Self::index(id).unwrap()][addr as usize]
    }

    pub fn reg_i32(&self, id: u8, addr: u16) -> i32 {
        let r = &self.regs[Self::index(id).unwrap()];
        let a = addr as usize;
        i32::from_le_bytes(r[a..a + 4].try_into().unwrap())
    }

    pub fn set_reg_u8(&mut self, id: u8, addr: u16, v: u8) {
        self.regs[Self::index(id).unwrap()][addr as usize] = v;
    }

    pub fn reg_u16(&self, id: u8, addr: u16) -> u16 {
        let a = addr as usize;
        u16::from_le_bytes(
            self.regs[Self::index(id).unwrap()][a..a + 2]
                .try_into()
                .unwrap(),
        )
    }

    pub fn set_reg_u16(&mut self, id: u8, addr: u16, v: u16) {
        let a = addr as usize;
        self.regs[Self::index(id).unwrap()][a..a + 2].copy_from_slice(&v.to_le_bytes());
    }

    /// Goal positions as the 9 joint angles in rad, bus order.
    pub fn goals(&self) -> [f64; 9] {
        let mut out = [0.0; 9];
        for (o, id) in out.iter_mut().zip(IDS) {
            *o = raw_to_rad(self.reg_i32(id, GOAL_POSITION));
        }
        out
    }

    fn write(&mut self, id: u8, addr: u16, data: &[u8]) {
        let Some(i) = Self::index(id) else { return };
        let a = addr as usize;
        self.regs[i][a..a + data.len()].copy_from_slice(data);
        // A perfect servo: present follows goal at once.
        if addr == GOAL_POSITION {
            let (g, p) = (GOAL_POSITION as usize, PRESENT_POSITION as usize);
            self.regs[i].copy_within(g..g + 4, p);
        }
    }

    fn read(&self, id: u8, addr: u16, len: u16) -> Option<Vec<u8>> {
        let i = Self::index(id)?;
        let a = addr as usize;
        Some(self.regs[i][a..a + len as usize].to_vec())
    }
}

/// The bus: `port` is the slave to hand to the elements, `motors` the
/// registers to inspect or poke.
pub struct Bus {
    pub port: String,
    pub motors: Arc<Mutex<Motors>>,
}

impl Bus {
    /// Motors at the sleep joints, torque off, 5.0 V, no errors.
    pub fn start() -> Bus {
        let mut motors = Motors::default();
        for joint in SLEEP_JOINTS {
            let mut r = [0u8; 256];
            r[GOAL_POSITION as usize..GOAL_POSITION as usize + 4]
                .copy_from_slice(&rad_to_raw(joint).to_le_bytes());
            r[PRESENT_POSITION as usize..PRESENT_POSITION as usize + 4]
                .copy_from_slice(&rad_to_raw(joint).to_le_bytes());
            r[PRESENT_INPUT_VOLTAGE as usize..PRESENT_INPUT_VOLTAGE as usize + 2]
                .copy_from_slice(&50i16.to_le_bytes());
            motors.regs.push(r);
        }
        let motors = Arc::new(Mutex::new(motors));

        const O_RDWR: i32 = 0o2;
        const O_NOCTTY: i32 = 0o400;
        let (master, port) = unsafe {
            let fd = posix_openpt(O_RDWR | O_NOCTTY);
            assert!(fd >= 0 && grantpt(fd) == 0 && unlockpt(fd) == 0);
            let port = CStr::from_ptr(ptsname(fd)).to_str().unwrap().to_owned();
            (File::from_raw_fd(fd), port)
        };
        let worker = motors.clone();
        thread::spawn(move || serve(master, worker));
        Bus { port, motors }
    }
}

/// Reads instruction packets from the master side and answers them.
fn serve(mut master: File, motors: Arc<Mutex<Motors>>) {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 512];
    loop {
        let n = match master.read(&mut chunk) {
            Ok(0) | Err(_) => return,
            Ok(n) => n,
        };
        buf.extend_from_slice(&chunk[..n]);
        while let Some((packet, rest)) = split_packet(&buf) {
            let replies = handle(&packet, &motors);
            buf = rest;
            for r in replies {
                if master.write_all(&r).is_err() {
                    return;
                }
            }
        }
    }
}

/// One complete instruction packet off the front of `buf`, if there is one.
fn split_packet(buf: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    let start = buf.windows(4).position(|w| w == [0xFF, 0xFF, 0xFD, 0x00])?;
    let buf = &buf[start..];
    if buf.len() < 7 {
        return None;
    }
    let len = u16::from_le_bytes([buf[5], buf[6]]) as usize;
    let total = 7 + len;
    (buf.len() >= total).then(|| (buf[..total].to_vec(), buf[total..].to_vec()))
}

fn handle(packet: &[u8], motors: &Arc<Mutex<Motors>>) -> Vec<Vec<u8>> {
    let id = packet[4];
    let instruction = packet[7];
    let body = unstuff(&packet[8..packet.len() - 2]);
    let mut m = motors.lock().unwrap();
    m.seen.push(instruction);
    if m.silent {
        return Vec::new();
    }
    let u16_at = |i: usize| u16::from_le_bytes([body[i], body[i + 1]]);
    match instruction {
        0x02 => m
            .read(id, u16_at(0), u16_at(2))
            .map(|d| vec![status(id, &d)])
            .unwrap_or_default(),
        0x03 => {
            m.write(id, u16_at(0), &body[2..]);
            vec![status(id, &[])]
        }
        // Sync read: one status packet per id, in the order asked.
        0x82 => {
            let (addr, len) = (u16_at(0), u16_at(2));
            body[4..]
                .iter()
                .filter_map(|&id| m.read(id, addr, len).map(|d| status(id, &d)))
                .collect()
        }
        // Sync write: [id, data]* after addr and len; no answer.
        0x83 => {
            let (addr, len) = (u16_at(0), u16_at(2) as usize);
            for block in body[4..].chunks_exact(1 + len) {
                m.write(block[0], addr, &block[1..]);
            }
            Vec::new()
        }
        other => {
            eprintln!("mock bus: unsupported instruction {other:#x}");
            Vec::new()
        }
    }
}

/// A status packet: header, id, length, 0x55, error 0, params, CRC.
fn status(id: u8, params: &[u8]) -> Vec<u8> {
    let params = stuff(params);
    let len = (params.len() + 4) as u16; // instruction + error + crc
    let mut p = vec![0xFF, 0xFF, 0xFD, 0x00, id];
    p.extend(len.to_le_bytes());
    p.push(0x55);
    p.push(0x00);
    p.extend(params);
    let crc = crc16(&p);
    p.extend(crc.to_le_bytes());
    p
}

/// Protocol 2.0 byte stuffing: FF FF FD in the body gets an FD appended.
fn stuff(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 2);
    for &b in data {
        out.push(b);
        if out.ends_with(&[0xFF, 0xFF, 0xFD]) {
            out.push(0xFD);
        }
    }
    out
}

fn unstuff(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let mut i = 0;
    while i < data.len() {
        out.push(data[i]);
        if out.ends_with(&[0xFF, 0xFF, 0xFD]) && data.get(i + 1) == Some(&0xFD) {
            i += 1; // skip the stuffing byte
        }
        i += 1;
    }
    out
}

/// CRC-16/BUYPASS, as the Dynamixel protocol 2.0 uses.
fn crc16(data: &[u8]) -> u16 {
    let mut crc: u16 = 0;
    for &b in data {
        crc ^= u16::from(b) << 8;
        for _ in 0..8 {
            crc = if crc & 0x8000 != 0 {
                (crc << 1) ^ 0x8005
            } else {
                crc << 1
            };
        }
    }
    crc
}
