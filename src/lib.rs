// SPDX-License-Identifier: Apache-2.0

//! GStreamer elements driving Reachy Mini's motors.
//!
//! `filesrc location=move.json ! reachymoveparse ! reachyinterp ! reachyik ! reachyminisink serial-port=...`

use gst::glib;

mod bmi088;
mod camera;
mod kinematics;
pub mod mockbus;
mod motorbus;
mod navcontrol;
pub mod navette;
mod navfloormask;
mod navigator;
mod navscan;
pub mod pose;
mod reachydoasrc;
mod reachyfacetrack;
mod reachyfk;
mod reachygoto;
mod reachyik;
mod reachyimusrc;
mod reachyinterp;
mod reachymadgwick;
mod reachyminisink;
mod reachyminisrc;
mod reachymix;
mod reachymoveparse;
mod reachywobble;
mod ticker;
mod xvf3800;
mod yunettensordec;

/// Head pose (4x4 row-major), body yaw, antennas [right, left]: 19 f64 LE.
pub const TARGET_CAPS: &str = "application/x-reachy-target";
pub const TARGET_LEN: usize = 19;
/// Body yaw, stewart 1..6, antennas [right, left]: 9 f64 LE (motor bus order).
pub const JOINTS_CAPS: &str = "application/x-reachy-joints";
pub const JOINTS_LEN: usize = 9;
/// Acceleration xyz (m/s²), angular rate xyz (rad/s), temperature (°C): 7 f64 LE.
pub const IMU_CAPS: &str = "application/x-reachy-imu";
pub const IMU_LEN: usize = 7;
/// The IMU's 7 values, then the orientation quaternion (w, x, y, z): 11 f64 LE.
pub const IMU_ORIENTATION_CAPS: &str = "application/x-reachy-imu-orientation";
pub const IMU_ORIENTATION_LEN: usize = 11;
/// Direction of arrival, radians in the head's frame (0 left, pi/2 front,
/// pi right), then speech detected (1 or 0): 2 f64 LE.
pub const DOA_CAPS: &str = "application/x-reachy-doa";
pub const DOA_LEN: usize = 2;
/// Head offsets added to the target, set_speech_offsets' order: x, y, z (m),
/// roll, pitch, yaw (rad): 6 f64 LE.
pub const SPEECH_OFFSETS_CAPS: &str = "application/x-reachy-speech-offsets";
pub const SPEECH_OFFSETS_LEN: usize = 6;
// Navette (pollen-robotics/Navette): docs/NAVETTE.md. Frames: x forward,
// y left, theta counter-clockwise; metres, seconds, radians.
/// Navette's scan: the camera height (m), then one row per bearing sector
/// (`sectors` in the caps): bearing (deg, 0 forward, positive left), seen
/// (1 or 0), obstacle (m, inf if none), near (1 or 0), floor (m), closest
/// (m): f64 LE.
pub const NAVETTE_SCAN_CAPS: &str = "application/x-navette-scan";
pub const NAVETTE_SCAN_FIELDS: usize = 6;
/// The base's odometry: pose x, y (m), theta (rad) in the odometry's fixed
/// frame, then the measured speed v (m/s), yaw rate w (rad/s) and forward
/// acceleration a (m/s²): 6 f64 LE.
pub const NAVETTE_ODOMETRY_CAPS: &str = "application/x-navette-odometry";
pub const NAVETTE_ODOMETRY_LEN: usize = 6;
/// One navigation step's output: v (m/s), w (rad/s) to send, after the
/// collision monitor; v_req, w_req the behaviour asked for; the behaviour's
/// state (navette_core::controller::State as its index); finished (1 or 0);
/// blind_stop (1 or 0): 7 f64 LE.
pub const NAVETTE_COMMAND_CAPS: &str = "application/x-navette-command";
pub const NAVETTE_COMMAND_LEN: usize = 7;
/// What the base drives: v (m/s), w (rad/s): 2 f64 LE.
pub const NAVETTE_BASE_CAPS: &str = "application/x-navette-base";
pub const NAVETTE_BASE_LEN: usize = 2;

pub(crate) fn to_bytes(values: &[f64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub(crate) fn from_bytes(bytes: &[u8]) -> Vec<f64> {
    let (chunks, _) = bytes.as_chunks::<8>();
    chunks.iter().map(|c| f64::from_le_bytes(*c)).collect()
}

fn plugin_init(plugin: &gst::Plugin) -> Result<(), glib::BoolError> {
    reachymoveparse::register(plugin)?;
    reachygoto::register(plugin)?;
    reachyinterp::register(plugin)?;
    reachyik::register(plugin)?;
    reachyminisink::register(plugin)?;
    reachyminisrc::register(plugin)?;
    reachyfk::register(plugin)?;
    reachymix::register(plugin)?;
    reachyimusrc::register(plugin)?;
    reachydoasrc::register(plugin)?;
    reachywobble::register(plugin)?;
    reachymadgwick::register(plugin)?;
    yunettensordec::register(plugin)?;
    navfloormask::register(plugin)?;
    navscan::register(plugin)?;
    navigator::register(plugin)?;
    navcontrol::register(plugin)?;
    reachyfacetrack::register(plugin)
}

gst::plugin_define!(
    reachymini,
    env!("CARGO_PKG_DESCRIPTION"),
    plugin_init,
    concat!(env!("CARGO_PKG_VERSION"), "-", env!("COMMIT_ID")),
    "Apache 2.0",
    env!("CARGO_PKG_NAME"),
    env!("CARGO_PKG_NAME"),
    "https://github.com/pollen-robotics",
    env!("BUILD_REL_DATE")
);
