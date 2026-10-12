// SPDX-License-Identifier: Apache-2.0

//! `reachymoveparse ! reachyik` without hardware.

use std::path::PathBuf;

/// Joints from the daemon's Python IK (scripts/ik_ref.py) on wake-mini-up.json.
#[rustfmt::skip]
const WAKE_UP_REF: [(usize, [f64; 9]); 3] = [
    (0, [-0.0, -0.17700274898858037, 0.8579158969016403, -0.11119385360752165, 0.036641378460200436, -0.8445982102658558, 0.1859945031384065, -3.049554, 3.049554]),
    (380, [-0.079767, 0.6301781297565839, -0.4808360358230123, 0.3466274941439131, -0.4767684451181379, 0.24788088059113267, -0.3708318665534841, -3.095573, 2.687534]),
    (760, [-0.064427, 0.8367670646878282, -0.7667943767979641, 0.6574741908443059, -0.6901991602650518, 0.7420035178793435, -0.8408951540107994, -0.618194, 0.711767]),
];

fn init() {
    use std::sync::Once;
    static INIT: Once = Once::new();

    INIT.call_once(|| {
        gst::init().unwrap();
        gstreachymini::plugin_register_static().expect("reachymini test");
    });
}

/// wake-mini-up.json from the local HF cache of the emotions library.
fn wake_up_move() -> PathBuf {
    let hub = std::env::var("HF_HUB_CACHE")
        .unwrap_or_else(|_| format!("{}/.cache/huggingface/hub", std::env::var("HOME").unwrap()));
    let snapshots = PathBuf::from(hub)
        .join("datasets--pollen-robotics--reachy-mini-emotions-library/snapshots");
    std::fs::read_dir(&snapshots)
        .ok()
        .and_then(|mut d| d.next())
        .map(|e| e.unwrap().path().join("wake-mini-up.json"))
        .filter(|p| p.exists())
        .unwrap_or_else(|| {
            panic!(
                "wake-mini-up.json not in {snapshots:?}: download pollen-robotics/reachy-mini-emotions-library"
            )
        })
}

/// Pushes a whole move file then EOS through `reachymoveparse ! reachyik`.
fn play(json: &[u8]) -> gst_check::Harness {
    init();
    let mut h = gst_check::Harness::new_parse("reachymoveparse ! reachyik");
    h.set_src_caps_str("application/json");
    assert_eq!(
        h.push(gst::Buffer::from_slice(json.to_vec())),
        Ok(gst::FlowSuccess::Ok)
    );
    assert!(h.push_event(gst::event::Eos::new()));
    h
}

fn pull_all(h: &mut gst_check::Harness) -> Vec<(gst::ClockTime, Vec<f64>)> {
    (0..h.buffers_in_queue())
        .map(|_| {
            let buf = h.pull().expect("Couldn't pull buffer");
            let map = buf.map_readable().expect("Couldn't map buffer readable");
            let joints = map
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| f64::from_le_bytes(*c));
            (buf.pts().unwrap(), joints.collect())
        })
        .collect()
}

#[test]
fn wake_up_matches_python_ik() {
    let json = std::fs::read(wake_up_move()).unwrap();
    let times: Vec<f64> = serde_json::from_value(
        serde_json::from_slice::<serde_json::Value>(&json).unwrap()["time"].take(),
    )
    .unwrap();

    let mut h = play(&json);
    let out = pull_all(&mut h);

    assert_eq!(out.len(), times.len(), "every frame is reachable");
    for ((pts, _), t) in out.iter().zip(&times) {
        assert_eq!(pts.nseconds(), ((t - times[0]) * 1e9).round() as u64);
    }
    for (i, expected) in WAKE_UP_REF {
        for (j, (a, b)) in out[i].1.iter().zip(expected).enumerate() {
            assert!((a - b).abs() < 1e-9, "frame {i} joint {j}: {a} != {b}");
        }
    }
}

#[test]
fn sends_joint_caps_and_time_segment() {
    let json = br#"{"time":[0],"set_target_data":[{"head":[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],"antennas":[0,0]}]}"#;
    let mut h = play(json);

    let (mut caps, mut segment) = (None, None);
    while h.events_in_queue() > 0 {
        let ev = h.pull_event().unwrap();
        match ev.view() {
            gst::EventView::Caps(e) => caps = Some(e.caps_owned()),
            gst::EventView::Segment(e) => segment = Some(e.segment().format()),
            _ => (),
        }
    }
    assert!(
        caps.unwrap()
            .is_strictly_equal(&gst::Caps::new_empty_simple(gstreachymini::JOINTS_CAPS))
    );
    assert_eq!(segment, Some(gst::Format::Time));
    assert_eq!(pull_all(&mut h).len(), 1);
}

#[test]
fn unreachable_frame_is_dropped() {
    let pose = |z: f64| format!("[[1,0,0,0],[0,1,0,0],[0,0,1,{z}],[0,0,0,1]]");
    let frame = |z: f64| format!(r#"{{"head":{},"antennas":[0,0],"body_yaw":0}}"#, pose(z));
    let json = format!(
        r#"{{"time":[0,0.5,1.0],"set_target_data":[{},{},{}]}}"#,
        frame(0.0),
        frame(0.5), // half a metre up: out of reach
        frame(0.0)
    );

    let mut h = play(json.as_bytes());
    let pts: Vec<_> = pull_all(&mut h).iter().map(|(p, _)| p.mseconds()).collect();
    assert_eq!(pts, [0, 1000]);
}
