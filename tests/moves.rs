// SPDX-License-Identifier: Apache-2.0

//! `reachymoveparse ! reachyinterp ! reachyik` without hardware.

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

/// A move from the local HF cache of the emotions library.
fn library_move(name: &str) -> PathBuf {
    let hub = std::env::var("HF_HUB_CACHE")
        .unwrap_or_else(|_| format!("{}/.cache/huggingface/hub", std::env::var("HOME").unwrap()));
    let snapshots = PathBuf::from(hub)
        .join("datasets--pollen-robotics--reachy-mini-emotions-library/snapshots");
    std::fs::read_dir(&snapshots)
        .ok()
        .and_then(|mut d| d.next())
        .map(|e| e.unwrap().path().join(format!("{name}.json")))
        .filter(|p| p.exists())
        .unwrap_or_else(|| {
            panic!(
                "{name}.json not in {snapshots:?}: download pollen-robotics/reachy-mini-emotions-library"
            )
        })
}

/// Pushes a whole move file then EOS through `pipeline`.
fn play(pipeline: &str, json: &[u8]) -> gst_check::Harness {
    init();
    let mut h = gst_check::Harness::new_parse(pipeline);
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
    let json = std::fs::read(library_move("wake-mini-up")).unwrap();
    let times: Vec<f64> = serde_json::from_value(
        serde_json::from_slice::<serde_json::Value>(&json).unwrap()["time"].take(),
    )
    .unwrap();

    let mut h = play("reachymoveparse ! reachyik", &json);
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
    let mut h = play("reachymoveparse ! reachyik", json);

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

    let mut h = play("reachymoveparse ! reachyik", json.as_bytes());
    let pts: Vec<_> = pull_all(&mut h).iter().map(|(p, _)| p.mseconds()).collect();
    assert_eq!(pts, [0, 1000]);
}

#[test]
fn without_automatic_body_yaw_the_body_keeps_its_target() {
    // scripts/ik_ref.py's last case: head yawed 80 deg, 1 cm up, body 0.
    #[rustfmt::skip]
    const FIXED_REF: [f64; 7] = [0.0, 1.4940499092705188, -1.0441728298066801, 1.494040096176947, -1.0441608463697523, 1.4940369738549335, -1.0441657451842832];
    let (c, s) = (80f64.to_radians().cos(), 80f64.to_radians().sin());
    let json = format!(
        r#"{{"time":[0],"set_target_data":[{{"head":[[{c},{},0,0],[{s},{c},0,0],[0,0,1,0.01],[0,0,0,1]],"antennas":[0,0],"body_yaw":0}}]}}"#,
        -s
    );
    let fixed = pull_all(&mut play(
        "reachymoveparse ! reachyik automatic-body-yaw=false",
        json.as_bytes(),
    ));
    for (j, (a, b)) in fixed[0].1.iter().zip(FIXED_REF).enumerate() {
        assert!((a - b).abs() < 1e-9, "joint {j}: {a} vs {b}");
    }
    let automatic = pull_all(&mut play("reachymoveparse ! reachyik", json.as_bytes()));
    // Python: 15 deg, the head can't turn more than 65 deg past the body.
    assert!(
        (automatic[0].1[0] - 15f64.to_radians()).abs() < 1e-3,
        "by default the body turns with the head: {}",
        automatic[0].1[0]
    );
}

/// Python's RecordedMove.evaluate at k / 50 s (scripts/interp_ref.py):
/// head row-major x16, body yaw, antennas.
#[rustfmt::skip]
const WAKE_UP_INTERP_REF: [(usize, [f64; 19]); 6] = [
    (0, [0.8868491909173172, 0.023526192932241376, 0.4614596740945144, -0.021356, -0.015126722742025075, 0.9996458765474536, -0.021893007120076996, 0.002072, -0.4618113195108866, 0.012435423104534112, 0.886891011017603, -0.044224, 0.0, 0.0, 0.0, 1.0, 0.0, -3.049554, 3.049554]),
    (1, [0.8840343221876474, 0.025982145451353533, 0.46669930931165104, -0.02147695238095238, -0.01618837658619629, 0.9995567948363471, -0.024983001420823926, 0.0021681904761904763, -0.46714157774461784, 0.014530726555616167, 0.8840631223662914, -0.044329714285714285, 0.0, 0.0, 0.0, 1.0, 0.0, -3.049554, 3.049554]),
    (7, [0.866163741608283, 0.027693832302430783, 0.4989924091361957, -0.022107793103448275, -0.010275724228593852, 0.9992392673169479, -0.03762042189379657, 0.0026839655172413795, -0.4996546629570444, 0.02745793699996776, 0.8657893967247395, -0.04571806896551724, 0.0, 0.0, 0.0, 1.0, 0.001534, -3.049554, 3.04802]),
    (250, [0.6396287217348811, 0.7685813439647303, 0.012562485469471854, -0.005608808510638295, -0.7673741399847803, 0.6374998260438733, 0.06878154604725027, 0.003930712765957453, 0.04485563079950046, -0.05363477886035895, 0.9975526466719332, -0.010676872340425534, 0.0, 0.0, 0.0, 1.0, -0.7308598723404248, -3.023280170212766, 3.2381031808510636]),
    (500, [0.9731999191291731, 0.1695318293779009, -0.15537334467260616, -0.006543793103448276, -0.20784610980564314, 0.93756840366695, -0.2788646321857032, 5.3137931034483175e-05, 0.09839670749385249, 0.30368478274880595, 0.9476780258511749, -0.00391351724137931, 0.0, 0.0, 0.0, 1.0, -0.03808524137931021, -3.103243, 0.7531845517241419]),
    (782, [0.9891765031996003, 0.09729950642177851, -0.10983010319529837, -0.0027630000000000003, -0.09719847947570733, 0.9952451655656177, 0.006286175775233193, 0.001252, 0.10991952103890444, 0.004457181659399644, 0.9939304967784383, 0.003484333333333333, 0.0, 0.0, 0.0, 1.0, -0.064427, -0.615126, 0.7317089999999999]),
];

#[rustfmt::skip]
const AMAZED_INTERP_REF: [(usize, [f64; 19]); 4] = [
    (0, [0.9993332712011781, 0.024242845037472226, 0.027300138000414503, -0.001578, -0.03042011978232257, 0.9663549673505658, 0.255406917269906, 0.002079, -0.020189833649183964, -0.2560671035907903, 0.9664481409138532, 0.0054, 0.0, 0.0, 0.0, 1.0, 0.0, -0.33181, 0.766165]),
    (3, [0.9991096908868291, 0.021985064531255757, 0.03600670095385374, -0.001804, -0.03109001356007413, 0.9606118023645291, 0.27614919195030213, 0.001651, -0.02851730409520056, -0.277022782629023, 0.9604400768770608, 0.005636, 0.0, 0.0, 0.0, 1.0, 0.0, -0.33181, 0.831348]),
    (100, [0.9996589849683423, -0.019135969834963972, -0.017768748704906787, -0.00487, 0.023589109080865756, 0.9536081146546245, 0.30012516988354015, 0.000673, 0.011201236754652956, -0.30044197164066155, 0.9537343204330219, 0.007244, 0.0, 0.0, 0.0, 1.0, 0.0, -0.33181, 1.588482]),
    (170, [0.9901666737034741, -0.13939198922722693, -0.011825042337084708, -0.001302, 0.13961599231535565, 0.9899852232866801, 0.02089574989848965, 0.001207, 0.00879391703370841, -0.022341240191590003, 0.9997117264541342, 0.002686, 0.0, 0.0, 0.0, 1.0, 0.0, -0.33181, 0.685217]),
];

fn check_interp(name: &str, reference: &[(usize, [f64; 19])]) {
    let json = std::fs::read(library_move(name)).unwrap();
    let times: Vec<f64> = serde_json::from_value(
        serde_json::from_slice::<serde_json::Value>(&json).unwrap()["time"].take(),
    )
    .unwrap();
    let last_ns = ((times[times.len() - 1] - times[0]) * 1e9).round() as u64;

    let mut h = play("reachymoveparse ! reachyinterp rate=50", &json);
    let out = pull_all(&mut h);

    // Every 20 ms grid point before the last frame, then the last frame itself.
    let grid = last_ns.div_ceil(20_000_000) as usize;
    assert_eq!(out.len(), grid + 1, "{name}: output count");
    for (k, (pts, _)) in out[..grid].iter().enumerate() {
        assert_eq!(pts.nseconds(), k as u64 * 20_000_000, "{name}: grid {k}");
    }
    assert_eq!(out[grid].0.nseconds(), last_ns, "{name}: last frame time");
    for (k, expected) in reference {
        for (j, (a, b)) in out[*k].1.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() < 1e-9,
                "{name}: grid {k} value {j}: {a} != {b}"
            );
        }
    }
}

#[test]
fn interp_matches_python_on_irregular_move() {
    check_interp("wake-mini-up", &WAKE_UP_INTERP_REF);
}

#[test]
fn interp_matches_python_on_50hz_move() {
    check_interp("amazed1", &AMAZED_INTERP_REF);
}

/// The committed wake-up move (scripts/gen_wake_up.py) plays end to end:
/// every 20 ms frame reaches IK, nothing is dropped.
#[test]
fn wake_up_fixture_plays_through_ik() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/wake_up.json");
    let json = std::fs::read(path).unwrap();

    let mut h = play("reachymoveparse ! reachyinterp ! reachyik", &json);
    let out = pull_all(&mut h);

    // 99 grid points before the 1.98 s last frame, then the last frame.
    assert_eq!(out.len(), 100);
    for (k, (pts, joints)) in out.iter().enumerate() {
        assert_eq!(pts.mseconds(), k as u64 * 20, "frame {k}");
        assert_eq!(joints.len(), 9);
    }
    // Antennas end on the daemon's INIT_ANTENNAS_JOINT_POSITIONS.
    let last = &out[99].1;
    assert!((last[7] + 0.1745).abs() < 1e-12 && (last[8] - 0.1745).abs() < 1e-12);
}
