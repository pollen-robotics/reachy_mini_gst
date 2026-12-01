// SPDX-License-Identifier: Apache-2.0

//! navigator on synthetic scans: its commands are navette-core's Navigator
//! stepped on the same scans, times and parameters; forward drives on open
//! floor, slows near a wall and stops inside its clearance; teleop takes the operator's request.

use gst::prelude::*;
use gstreachymini::navette::{Odometry, command_from_bytes, scan_to_bytes};
use navette_core::collision_monitor::SafetyParams;
use navette_core::geometry::Pose2;
use navette_core::navigator::{Behaviour, NavOut, Navigator, NavigatorParams};
use navette_core::scan::Scan;

const H: f64 = 0.27;

fn init() {
    use std::sync::Once;
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        gst::init().unwrap();
        gstreachymini::plugin_register_static().expect("reachymini test");
    });
}

/// 2-degree sectors; the camera sees +-35 deg, floor up to `d` and a wall there.
fn wall_scan(d: f64) -> Scan {
    let bearing_deg: Vec<f64> = (0..180).map(|k| (k as f64 + 0.5) * 2.0 - 180.0).collect();
    let seen: Vec<bool> = bearing_deg.iter().map(|b| b.abs() < 35.0).collect();
    Scan {
        obstacle: seen
            .iter()
            .map(|&s| if s && d < 2.5 { d } else { f64::INFINITY })
            .collect(),
        near: vec![false; 180],
        floor: seen
            .iter()
            .map(|&s| if s { d.min(2.5) } else { 0.0 })
            .collect(),
        closest: seen
            .iter()
            .map(|&s| if s { 0.1 } else { f64::INFINITY })
            .collect(),
        seen,
        bearing_deg,
    }
}

/// The element's defaults: the Reachy Mini on the Poussah base (latency =
/// stale 0.9 + base lag 0.63).
fn robot_params(behaviour: Behaviour, odometry: bool) -> NavigatorParams {
    NavigatorParams {
        safety: SafetyParams {
            radius: 0.13,
            margin: 0.05,
            v_max: 0.4,
            decel: 0.64,
            latency: 0.9 + 0.63,
            unseen_m: 0.35,
            ..SafetyParams::default()
        },
        behaviour,
        odometry,
        ..NavigatorParams::default()
    }
}

/// navette-core stepped as the element steps it: a frame period for the
/// first dt, the speed it allowed last as v_prev while `running`, else 0.
struct Core {
    nav: Navigator,
    last_t: Option<f64>,
    v_prev: f64,
}

impl Core {
    fn new(behaviour: Behaviour, odometry: bool) -> Self {
        Self {
            nav: Navigator::new(robot_params(behaviour, odometry)).unwrap(),
            last_t: None,
            v_prev: 0.0,
        }
    }

    fn step(&mut self, scan: &Scan, ms: u64, odo: &Odometry, running: bool) -> NavOut {
        let t = ms as f64 * 1e-3;
        let dt = self.last_t.map_or(1.0 / 7.5, |l| t - l);
        let v_prev = if running { self.v_prev } else { 0.0 };
        let out = self
            .nav
            .step(t, dt, odo.pose, scan, H, odo.a, odo.v, odo.w, v_prev);
        (self.last_t, self.v_prev) = (Some(t), out.v);
        out
    }
}

fn harness(behaviour: &str) -> (gst::Element, gst_check::Harness) {
    init();
    let e = gst::ElementFactory::make("navigator")
        .property_from_str("behaviour", behaviour)
        .build()
        .unwrap();
    let mut h = gst_check::Harness::with_element(&e, Some("scan"), Some("src"));
    h.set_src_caps_str("application/x-navette-scan");
    (e, h)
}

fn step(h: &mut gst_check::Harness, scan: &Scan, ms: u64) -> NavOut {
    let mut buf = gst::Buffer::from_mut_slice(scan_to_bytes(H, scan));
    buf.get_mut()
        .unwrap()
        .set_pts(gst::ClockTime::from_mseconds(ms));
    h.push(buf).unwrap();
    let out = h.pull().unwrap();
    assert_eq!(out.pts(), Some(gst::ClockTime::from_mseconds(ms)));
    command_from_bytes(&out.map_readable().unwrap()).expect("a command")
}

#[test]
fn forward_is_navette_cores_and_stops_at_a_wall() {
    let (e, mut h) = harness("forward");
    e.set_property("running", true);
    let mut core = Core::new(Behaviour::Forward, false);
    let scans = [2.0, 2.0, 2.0, 2.0, 0.3, 0.15, 0.15];
    let mut outs = Vec::new();
    for (i, &d) in scans.iter().enumerate() {
        let ms = 133 * i as u64;
        let got = step(&mut h, &wall_scan(d), ms);
        let want = core.step(&wall_scan(d), ms, &Odometry::default(), true);
        assert_eq!(got, want, "step {i}");
        outs.push(got);
    }
    assert!(outs[3].v > 0.0, "open floor: drives, {:?}", outs[3]);
    assert!(
        outs[4].v < outs[3].v,
        "wall at 0.3 m: slower, {:?}",
        outs[4]
    );
    assert_eq!(
        outs[6].v, 0.0,
        "wall at 0.15 m, inside the clearance: stopped, {:?}",
        outs[6]
    );
}

#[test]
fn teleop_takes_the_operators_request() {
    let (e, mut h) = harness("teleop");
    let idle = step(&mut h, &wall_scan(2.0), 0);
    assert_eq!((idle.v_req, idle.w_req), (0.0, 0.0), "no request yet");
    e.emit_by_name::<()>("set-request", &[&0.1f64, &0.2f64]);
    let out = step(&mut h, &wall_scan(2.0), 0);
    assert_eq!((out.v_req, out.w_req), (0.1, 0.2), "{out:?}");
}

/// Exploring before START: navette-core with v_prev 0 (nothing is sent).
/// START: a fresh navigator, as Navette's runtime makes one per run, so
/// nothing from the idle steps carries over.
#[test]
fn idle_sends_nothing_and_start_is_a_fresh_navigator() {
    let (e, mut h) = harness("explore");
    let scans = [2.0, 2.0, 1.0, 2.0, 2.0, 1.0, 2.0, 2.0];
    let mut idle = Core::new(Behaviour::Explore, false);
    for (i, &d) in scans.iter().enumerate() {
        let ms = 133 * i as u64;
        let got = step(&mut h, &wall_scan(d), ms);
        assert_eq!(
            got,
            idle.step(&wall_scan(d), ms, &Odometry::default(), false),
            "idle step {i}"
        );
    }

    e.set_property("running", true);
    let mut fresh = Core::new(Behaviour::Explore, false);
    for (i, &d) in scans.iter().enumerate() {
        let ms = 133 * (scans.len() + i) as u64;
        let got = step(&mut h, &wall_scan(d), ms);
        assert_eq!(
            got,
            fresh.step(&wall_scan(d), ms, &Odometry::default(), true),
            "running step {i}"
        );
    }
}

/// The base's odometry reaches the step: forward holds the heading of its
/// first step, so a base turned by 0.1 rad gets a correcting w, as the core.
#[test]
fn odometry_drives_the_step() {
    let (e, mut h) = harness("forward");
    let mut odo_h = gst_check::Harness::with_element(&e, Some("odometry"), None);
    odo_h.set_src_caps_str("application/x-navette-odometry");
    e.set_property("running", true);
    let mut core = Core::new(Behaviour::Forward, true);
    let mut outs = Vec::new();
    for (i, theta) in [0.0, 0.0, 0.1, 0.1].into_iter().enumerate() {
        let odo = Odometry {
            pose: Pose2 {
                x: 0.02 * i as f64,
                y: 0.0,
                theta,
            },
            v: 0.1,
            w: 0.0,
            a: 0.0,
        };
        odo_h
            .push(gst::Buffer::from_mut_slice(odo.to_bytes()))
            .unwrap();
        let ms = 133 * i as u64;
        let got = step(&mut h, &wall_scan(2.0), ms);
        assert_eq!(got, core.step(&wall_scan(2.0), ms, &odo, true), "step {i}");
        outs.push(got);
    }
    assert_eq!(outs[0].w_req, 0.0, "on its heading");
    assert!(
        outs[3].w_req < 0.0,
        "turned 0.1 rad left: corrects right, {:?}",
        outs[3]
    );
}
