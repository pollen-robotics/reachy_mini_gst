// SPDX-License-Identifier: Apache-2.0

//! The buffers Navette's elements exchange (lib.rs's NAVETTE_* caps), to and
//! from navette-core's types, and the helpers they share. docs/NAVETTE.md.

use navette_core::controller::State;
use navette_core::geometry::Pose2;
use navette_core::navigator::NavOut;
use navette_core::scan::Scan;

use crate::{NAVETTE_SCAN_FIELDS, from_bytes, to_bytes};

fn flag(b: bool) -> f64 {
    if b { 1.0 } else { 0.0 }
}

/// NAVETTE_SCAN_CAPS: the camera height, then a row per sector.
pub fn scan_to_bytes(camera_height: f64, scan: &Scan) -> Vec<u8> {
    let mut values = Vec::with_capacity(1 + scan.len() * NAVETTE_SCAN_FIELDS);
    values.push(camera_height);
    for k in 0..scan.len() {
        values.extend([
            scan.bearing_deg[k],
            flag(scan.seen[k]),
            scan.obstacle[k],
            flag(scan.near[k]),
            scan.floor[k],
            scan.closest[k],
        ]);
    }
    to_bytes(&values)
}

/// (camera height, scan), or None if the bytes aren't a scan.
pub fn scan_from_bytes(bytes: &[u8]) -> Option<(f64, Scan)> {
    let values = from_bytes(bytes);
    let (&camera_height, rows) = values.split_first()?;
    if rows.is_empty() || rows.len() % NAVETTE_SCAN_FIELDS != 0 {
        return None;
    }
    let col = |i: usize| -> Vec<f64> { rows.chunks(NAVETTE_SCAN_FIELDS).map(|r| r[i]).collect() };
    let set = |i: usize| -> Vec<bool> { col(i).into_iter().map(|v| v != 0.0).collect() };
    Some((
        camera_height,
        Scan {
            bearing_deg: col(0),
            seen: set(1),
            obstacle: col(2),
            near: set(3),
            floor: col(4),
            closest: col(5),
        },
    ))
}

/// The base's measurement, NAVETTE_ODOMETRY_CAPS.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Odometry {
    pub pose: Pose2,
    pub v: f64,
    pub w: f64,
    pub a: f64,
}

impl Odometry {
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let [x, y, theta, v, w, a] = from_bytes(bytes)[..] else {
            return None;
        };
        Some(Self {
            pose: Pose2 { x, y, theta },
            v,
            w,
            a,
        })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let p = self.pose;
        to_bytes(&[p.x, p.y, p.theta, self.v, self.w, self.a])
    }
}

/// The behaviours' states, by their index in NAVETTE_COMMAND_CAPS.
pub const STATES: [State; 6] = [
    State::Drive,
    State::Spin,
    State::Look,
    State::Done,
    State::Forward,
    State::Teleop,
];

/// NAVETTE_COMMAND_CAPS.
pub fn command_to_bytes(out: &NavOut) -> Vec<u8> {
    let state = STATES.iter().position(|s| *s == out.state).unwrap_or(0) as f64;
    to_bytes(&[
        out.v,
        out.w,
        out.v_req,
        out.w_req,
        state,
        flag(out.finished),
        flag(out.blind_stop),
    ])
}

pub fn command_from_bytes(bytes: &[u8]) -> Option<NavOut> {
    let [v, w, v_req, w_req, state, finished, blind_stop] = from_bytes(bytes)[..] else {
        return None;
    };
    Some(NavOut {
        v,
        w,
        v_req,
        w_req,
        state: *STATES.get(state as usize)?,
        finished: finished != 0.0,
        blind_stop: blind_stop != 0.0,
    })
}

/// Navette's cap_speed: (v, w) scaled together within the limits, which keeps
/// the curvature w / v, so the base follows the arc the collision monitor
/// checked, only slower (clipping one alone changes the arc).
pub fn cap_speed(v: f64, w: f64, v_max: f64, w_max: f64) -> (f64, f64) {
    let k = 1f64
        .min(if v != 0.0 { v_max / v.abs() } else { 1.0 })
        .min(if w != 0.0 { w_max / w.abs() } else { 1.0 });
    (v * k, w * k)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_round_trips() {
        let scan = Scan {
            bearing_deg: vec![-1.0, 1.0],
            seen: vec![true, false],
            obstacle: vec![0.5, f64::INFINITY],
            near: vec![false, true],
            floor: vec![0.4, 0.0],
            closest: vec![0.2, f64::INFINITY],
        };
        assert_eq!(
            scan_from_bytes(&scan_to_bytes(0.27, &scan)),
            Some((0.27, scan))
        );
        assert_eq!(scan_from_bytes(&[]), None);
    }

    #[test]
    fn command_round_trips_and_caps_keep_the_arc() {
        let out = NavOut {
            v: 0.1,
            w: -0.2,
            v_req: 0.15,
            w_req: -0.2,
            state: State::Teleop,
            finished: false,
            blind_stop: true,
        };
        assert_eq!(command_from_bytes(&command_to_bytes(&out)), Some(out));
        let (v, w) = cap_speed(0.3, 0.4, 0.15, 0.5);
        assert!(
            (v - 0.15).abs() < 1e-12 && (w - 0.2).abs() < 1e-12,
            "{v} {w}"
        );
        assert_eq!(cap_speed(0.0, 1.0, 0.15, 0.5), (0.0, 0.5));
    }
}
