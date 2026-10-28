// SPDX-License-Identifier: Apache-2.0

//! The ReSpeaker XVF3800 mic array's direction of arrival
//! (media/audio_control_utils.py's ReSpeaker.read("DOA_VALUE_RADIANS")): a
//! USB vendor control read through usbfs, no libusb. Control transfers to
//! the device go beside the audio driver, which holds its interfaces.

use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;
use std::time::Duration;

/// init_respeaker_usb: Pollen's firmware, else the older XMOS one.
const DEVICES: [(&str, &str); 2] = [("38fb", "1001"), ("2886", "001a")];
/// PARAMETERS["DOA_VALUE_RADIANS"]: resid 20, cmdid 19, two floats after a
/// status byte.
const RESID: u16 = 20;
const CMDID: u16 = 19;
const LEN: usize = 9;
const CONTROL_SUCCESS: u8 = 0;
const SERVICER_COMMAND_RETRY: u8 = 64;
/// USBDEVFS_CONTROL: _IOWR('U', 0, struct usbdevfs_ctrltransfer), 24 bytes
/// on 64-bit.
const USBDEVFS_CONTROL: u64 = 0xC018_5500;

#[repr(C)]
struct CtrlTransfer {
    request_type: u8,
    request: u8,
    value: u16,
    index: u16,
    length: u16,
    timeout_ms: u32,
    data: *mut u8,
}

unsafe extern "C" {
    fn ioctl(fd: i32, request: u64, ...) -> i32;
}

pub struct Xvf3800(File);

impl Xvf3800 {
    /// `device` (a /dev/bus/usb node), else the mic array found in sysfs.
    pub fn open(device: Option<&str>) -> io::Result<Self> {
        let path = match device {
            Some(d) => d.to_owned(),
            None => find().ok_or_else(|| {
                io::Error::new(io::ErrorKind::NotFound, "no XVF3800 on the USB bus")
            })?,
        };
        let file = File::options().read(true).write(true).open(&path)?;
        Ok(Self(file))
    }

    /// (angle in radians, speech detected), retried while the device asks.
    pub fn read(&self) -> io::Result<(f64, bool)> {
        let mut buf = [0u8; LEN];
        for _ in 0..100 {
            let mut transfer = CtrlTransfer {
                // CTRL_IN | CTRL_TYPE_VENDOR | CTRL_RECIPIENT_DEVICE.
                request_type: 0xC0,
                request: 0,
                value: 0x80 | CMDID,
                index: RESID,
                length: LEN as u16,
                timeout_ms: 1000,
                data: buf.as_mut_ptr(),
            };
            // SAFETY: a control transfer into `buf`, which outlives the
            // call, on a usbfs fd we own.
            if unsafe { ioctl(self.0.as_raw_fd(), USBDEVFS_CONTROL, &mut transfer) } < 0 {
                return Err(io::Error::last_os_error());
            }
            match buf[0] {
                CONTROL_SUCCESS => return Ok(parse(&buf)),
                SERVICER_COMMAND_RETRY => std::thread::sleep(Duration::from_millis(10)),
                status => {
                    return Err(io::Error::other(format!("status {status}")));
                }
            }
        }
        Err(io::Error::other("still busy after 100 tries"))
    }
}

/// The mic array's usbfs node, from sysfs.
fn find() -> Option<String> {
    let devices: Vec<_> = std::fs::read_dir("/sys/bus/usb/devices")
        .ok()?
        .flatten()
        .collect();
    DEVICES.iter().find_map(|&(vendor, product)| {
        devices.iter().find_map(|dev| {
            let read = |f| std::fs::read_to_string(dev.path().join(f)).ok();
            if read("idVendor")?.trim() != vendor || read("idProduct")?.trim() != product {
                return None;
            }
            let bus: u32 = read("busnum")?.trim().parse().ok()?;
            let num: u32 = read("devnum")?.trim().parse().ok()?;
            Some(format!("/dev/bus/usb/{bus:03}/{num:03}"))
        })
    })
}

/// The two little-endian floats after the status byte.
fn parse(buf: &[u8; LEN]) -> (f64, bool) {
    let float = |i: usize| f32::from_le_bytes(buf[i..i + 4].try_into().unwrap());
    (f64::from(float(1)), float(5) != 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ioctl_struct_is_usbfs_s() {
        // usbdevfs_ctrltransfer on 64-bit, what USBDEVFS_CONTROL encodes.
        assert_eq!(std::mem::size_of::<CtrlTransfer>(), 24);
        assert_eq!((USBDEVFS_CONTROL >> 16) & 0x3fff, 24);
    }

    #[test]
    fn a_reading_is_a_status_then_two_floats() {
        let mut buf = [0u8; LEN];
        buf[1..5].copy_from_slice(&1.5f32.to_le_bytes());
        buf[5..9].copy_from_slice(&1.0f32.to_le_bytes());
        assert_eq!(parse(&buf), (1.5, true));
        buf[5..9].copy_from_slice(&0.0f32.to_le_bytes());
        assert!(!parse(&buf).1);
    }
}
