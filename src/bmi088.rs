// SPDX-License-Identifier: Apache-2.0

//! The Wireless's BMI088 IMU over i2c-dev, as Pollen's bmi088 library sets
//! it up (±3 g, ±500 °/s, 100 Hz bandwidths). One read: acceleration (m/s²),
//! angular rate (rad/s) and temperature (°C), each register block read once.

use std::fs::File;
use std::io::{Read, Write};
use std::os::fd::AsRawFd;

unsafe extern "C" {
    fn ioctl(fd: i32, request: u64, ...) -> i32;
}

/// linux/i2c-dev.h: the address the next read/write goes to.
const I2C_SLAVE: u64 = 0x0703;
const ACC: u16 = 0x18;
const GYRO: u16 = 0x69;
const ACC_LSB_PER_G: f64 = 10920.0;
const GYRO_LSB_PER_DPS: f64 = 65.536;
const G: f64 = 9.80665;

pub struct Bmi088(File);

impl Bmi088 {
    /// Opens `device` (/dev/i2c-4 on the Wireless) and configures both chips.
    pub fn open(device: &str) -> std::io::Result<Bmi088> {
        let mut imu = Bmi088(File::options().read(true).write(true).open(device)?);
        imu.write(ACC, 0x40, 0xA8)?; // 100 Hz
        imu.write(ACC, 0x41, 0x00)?; // ±3 g
        imu.write(GYRO, 0x0F, 0x02)?; // ±500 °/s
        imu.write(GYRO, 0x10, 0x05)?; // 100 Hz
        imu.write(ACC, 0x7D, 0x00)?; // ACC_PWR_CONF: active
        imu.write(ACC, 0x7D, 0x04)?; // the library's ACC_ON, on the same register
        Ok(imu)
    }

    fn select(&self, addr: u16) -> std::io::Result<()> {
        // SAFETY: an ioctl on an fd we own, with an integer argument.
        if unsafe { ioctl(self.0.as_raw_fd(), I2C_SLAVE, u64::from(addr)) } < 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(())
    }

    fn write(&mut self, addr: u16, reg: u8, value: u8) -> std::io::Result<()> {
        self.select(addr)?;
        self.0.write_all(&[reg, value])
    }

    fn read_block<const N: usize>(&mut self, addr: u16, reg: u8) -> std::io::Result<[u8; N]> {
        self.select(addr)?;
        self.0.write_all(&[reg])?;
        let mut buf = [0; N];
        self.0.read_exact(&mut buf)?;
        Ok(buf)
    }

    /// Acceleration (m/s²), angular rate (rad/s), temperature (°C).
    pub fn read(&mut self) -> std::io::Result<[f64; 7]> {
        let acc = xyz(self.read_block(ACC, 0x12)?, ACC_LSB_PER_G / G);
        let gyro = xyz(self.read_block(GYRO, 0x02)?, GYRO_LSB_PER_DPS).map(f64::to_radians);
        let [msb, lsb] = self.read_block(ACC, 0x22)?;
        let t = temperature(msb, lsb);
        Ok([acc[0], acc[1], acc[2], gyro[0], gyro[1], gyro[2], t])
    }
}

/// Three little-endian i16s, divided by `scale`.
fn xyz(b: [u8; 6], scale: f64) -> [f64; 3] {
    [0, 2, 4].map(|i| f64::from(i16::from_le_bytes([b[i], b[i + 1]])) / scale)
}

/// The datasheet's temperature: an 11-bit two's complement, 0.125 °C a
/// step from 23 °C. The bmi088 library left out the sign: below 23 °C it
/// read ~279 °C.
fn temperature(msb: u8, lsb: u8) -> f64 {
    let raw = (i32::from(msb) << 3) | (i32::from(lsb) >> 5);
    let raw = if raw > 1023 { raw - 2048 } else { raw };
    f64::from(raw) * 0.125 + 23.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temperature_is_signed() {
        assert_eq!(temperature(0x2C, 0x80), 23.0 + 356.0 * 0.125);
        assert_eq!(temperature(0, 0), 23.0);
        assert_eq!(temperature(0xFF, 0xE0), 23.0 - 0.125);
        assert_eq!(temperature(0x80, 0x00), 23.0 - 1024.0 * 0.125);
    }

    #[test]
    fn axes_are_signed_little_endian() {
        // ±1 g at ±3 g range.
        let g = xyz([0xA8, 0x2A, 0x58, 0xD5, 0, 0], ACC_LSB_PER_G / G);
        assert!((g[0] - G).abs() < 1e-12 && (g[1] + G).abs() < 1e-12 && g[2] == 0.0);
    }
}
