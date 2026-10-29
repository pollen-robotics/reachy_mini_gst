// SPDX-License-Identifier: Apache-2.0

//! `reachyfacetrack` against the daemon's head tracking (scripts/facetrack_ref.py):
//! the same scripted faces at 30 fps, delivered 60 ms after capture as on the
//! robot, as yunettensordec's relation meta, and the 50 Hz control ticks
//! released one by one on the harness test clock.

use gst::glib;
use gst_analytics::prelude::*;

const FRAME_NS: u64 = 33_333_333;
const TICK_NS: u64 = 20_000_000;
const LATENCY_NS: u64 = 60_000_000;
const LAST_FRAME: u64 = 140;

/// Python's aim at tick j (j * 20 ms): head row-major x16, body yaw, antennas.
#[rustfmt::skip]
const PYTHON_AIM: [(u64, [f64; 19]); 15] = [
    (1, [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745, 0.1745]),
    (2, [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745, 0.1745]),
    (5, [0.9998224397882451, 0.016705867562676238, -0.008717963343556418, 0.0, -0.01672507522241135, 0.9998578467391729, -0.002134987800762418, 0.0, 0.0086810572331919, 0.0022804173045835314, 0.9999597186598222, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745, 0.1745]),
    (25, [0.9918153179437723, 0.11387613011536835, -0.05774601355974043, 0.0, -0.11474403290289872, 0.993323421170208, -0.011932638764836386, 0.0, 0.056001625023498404, 0.018460984390364428, 0.998259991209738, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745, 0.1745]),
    (49, [0.9641045241749939, 0.23783757217768736, -0.11804980188857435, 0.0, -0.24158465312736355, 0.9702070392510034, -0.01830727618007205, 0.0, 0.1101785906546265, 0.04616914823153378, 0.9928389033035193, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745, 0.1745]),
    (55, [0.9556053246988226, 0.2638224752825831, -0.13121038428047052, 0.0, -0.2684608538052881, 0.9631091976384545, -0.018693405210085653, 0.0, 0.12143818749221208, 0.05308836934756561, 0.9911782844971043, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745, 0.1745]),
    (66, [0.9447624206612396, 0.2908512648121161, -0.15109437535364278, 0.0, -0.2967936189474797, 0.9547741656357531, -0.01788408193365322, 0.0, 0.139059398310123, 0.06174005500275874, 0.9883575513698891, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745, 0.1745]),
    (75, [0.9313819815347091, 0.3148439655807459, -0.18275908133351146, 0.0, -0.32277103296175524, 0.946364664127085, -0.014587075527029448, 0.0, 0.1683640839172074, 0.07257547677431998, 0.9830495081213864, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745, 0.1745]),
    (82, [0.9207483931028174, 0.33206052048392176, -0.2048370262782749, 0.0, -0.3415584367419311, 0.9397860658840133, -0.01183151134291746, 0.0, 0.18857420525879967, 0.08085765953944248, 0.9787245823033239, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745, 0.1745]),
    (88, [0.9252476712202775, 0.3377830603854111, -0.17268280463936939, 0.0, -0.3457605363796688, 0.9381598323201467, -0.017486580668558852, 0.0, 0.15609740031114128, 0.07588631719684351, 0.9848222522254477, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745, 0.1745]),
    (100, [0.9455948207486342, 0.3234456463597204, -0.035119066392788306, 0.0, -0.32467967435455447, 0.9450508150609747, -0.0382369718153449, 0.0, 0.020821720255032445, 0.047559129549748114, 0.9986513831974057, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745, 0.1745]),
    (180, [0.9471733965029924, 0.32052956243641134, -0.01110659989862045, 0.0, -0.32070974740196323, 0.9462674785191014, -0.04151044469130869, 0.0, -0.002795510392457948, 0.042879583736597685, 0.9990763366331032, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745, 0.1745]),
    (186, [0.9471733983138967, 0.32052955825529517, -0.011106566128645723, 0.0, -0.3207097417641729, 0.9462674802311023, -0.04151044922231015, 0.0, -0.002795543607632234, 0.04287957721043662, 0.9990763368202612, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745, 0.1745]),
    (200, [0.9985075907030758, 0.05460562089579571, -0.0009041431985811994, 0.0, -0.05461071126749132, 0.9984819975251846, -0.007167344904194223, 0.0, 0.0005113933883003168, 0.007206024195187128, 0.999973905505589, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745, 0.1745]),
    (235, [0.9999999828871372, 0.00018498639470584542, -2.399833194197459e-06, 0.0, -0.00018498645307510968, 0.9999999825936705, -2.4344838143596095e-05, 0.0, 2.3953296885975325e-06, 2.4345281663613607e-05, 0.9999999997007849, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745, 0.1745]),
];

fn init() {
    use std::sync::Once;
    static INIT: Once = Once::new();

    INIT.call_once(|| {
        gst::init().unwrap();
        gstreachymini::plugin_register_static().expect("reachymini test");
    });
}

/// Releases the next tick and waits until it is done (the task waits on the
/// clock again), then takes what it pushed, if anything.
fn tick(h: &mut gst_check::Harness) -> Option<gst::Buffer> {
    assert!(h.crank_single_clock_wait().is_ok(), "the tick never waited");
    assert!(
        h.wait_for_clock_id_waits(1, 5).is_ok(),
        "the tick never came back"
    );
    h.try_pull()
}

/// Video in on `sink`, targets out of `src`; `pose` left for the test.
fn harness() -> (gst::Element, gst_check::Harness) {
    let e = gst::ElementFactory::make("reachyfacetrack")
        .build()
        .unwrap();
    let h = gst_check::Harness::with_element(&e, Some("sink"), Some("src"));
    (e, h)
}

/// (nose x, nose y, size), as facetrack_ref.py's face().
type ScriptedFace = (i32, i32, i32);

/// facetrack_ref.py's faces_at.
fn faces_at(k: i32) -> Vec<ScriptedFace> {
    match k {
        0..30 => vec![(166 - k / 6, 52, 40)],
        30..36 => vec![],
        36..50 => vec![(158, 50 + (k - 36) / 4, 40), (30, 150, 60)],
        50..53 => vec![(150, 90, 4)],
        _ => vec![],
    }
}

/// A frame with faces in yunettensordec's layout: face boxes CONTAINing
/// 1x1 eye and nose boxes.
fn frame(k: u64, faces: &[ScriptedFace]) -> gst::Buffer {
    let mut buffer = gst::Buffer::from_mut_slice(vec![0u8; 320 * 180]);
    {
        let b = buffer.get_mut().unwrap();
        b.set_pts(gst::ClockTime::from_nseconds(k * FRAME_NS));
        b.set_duration(gst::ClockTime::from_nseconds(FRAME_NS));
        let mut meta = gst_analytics::AnalyticsRelationMeta::add(b);
        let q = glib::Quark::from_str;
        for &(x, y, size) in faces {
            let face = meta
                .add_od_mtd(q("face"), x - size / 2, y - size / 2, size, size + 10, 0.9)
                .unwrap()
                .id();
            for (kind, px, py) in [
                ("right-eye", x - 8, y - 8),
                ("left-eye", x + 8, y - 8),
                ("nose", x, y),
            ] {
                let point = meta.add_od_mtd(q(kind), px, py, 1, 1, 0.9).unwrap().id();
                meta.set_relation(gst_analytics::RelTypes::CONTAIN, face, point)
                    .unwrap();
            }
        }
    }
    buffer
}

/// facetrack_ref.py projects each frame from the commanded aim at capture
/// time; feeding the element's own targets back on its `pose` pad makes its
/// measured history that same commanded one.
#[test]
fn ticks_at_50hz_like_python_head_tracking() {
    init();
    let (e, mut h) = harness();
    let mut poses = gst_check::Harness::with_element(&e, Some("pose"), None);
    poses.set_src_caps_str("application/x-reachy-target");
    // The script's history starts with (0, identity).
    let mut identity = [0.0f64; 19];
    for i in [0, 5, 10, 15] {
        identity[i] = 1.0;
    }
    let mut first = gst::Buffer::from_slice(
        identity
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
    );
    first.get_mut().unwrap().set_pts(gst::ClockTime::ZERO);
    assert_eq!(poses.push(first), Ok(gst::FlowSuccess::Ok));
    h.use_testclock();
    h.set_src_caps_str("video/x-raw,format=GRAY8,width=320,height=180,framerate=30/1");
    h.play();

    let mut out = Vec::new();
    let mut next_frame = 0;
    for j in 1..=235u64 {
        // Every frame delivered by this tick reaches the tracker first.
        while next_frame <= LAST_FRAME && next_frame * FRAME_NS + LATENCY_NS <= j * TICK_NS {
            let faces = faces_at(next_frame as i32);
            assert_eq!(h.push(frame(next_frame, &faces)), Ok(gst::FlowSuccess::Ok));
            next_frame += 1;
        }
        // Nothing before the first face, as Python's aim is None until then;
        // the head (fed back as measured) stays at identity meanwhile.
        let Some(buf) = tick(&mut h) else {
            let mut still = gst::Buffer::from_slice(
                identity
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            );
            still
                .get_mut()
                .unwrap()
                .set_pts(gst::ClockTime::from_nseconds(j * TICK_NS));
            assert_eq!(poses.push(still), Ok(gst::FlowSuccess::Ok));
            out.push(None);
            continue;
        };
        assert_eq!(
            buf.pts(),
            Some(gst::ClockTime::from_nseconds(j * TICK_NS)),
            "tick {j} time"
        );
        assert_eq!(poses.push(buf.copy()), Ok(gst::FlowSuccess::Ok));
        let map = buf.map_readable().unwrap();
        out.push(Some(
            map.as_chunks::<8>()
                .0
                .iter()
                .map(|c| f64::from_le_bytes(*c))
                .collect::<Vec<_>>(),
        ));
    }

    // Ticks 1 and 2 come before the first frame arrives (60 ms late): the
    // script's identity there is the commanded pose, with no aim yet.
    assert!(out[0].is_none() && out[1].is_none(), "aim before any face");
    for (j, expected) in PYTHON_AIM.iter().filter(|(j, _)| *j > 2) {
        let got = out[*j as usize - 1]
            .as_ref()
            .expect("an aim once a face was seen");
        for (i, (a, b)) in got.iter().zip(expected).enumerate() {
            assert!((a - b).abs() < 1e-9, "tick {j} value {i}: {a} != {b}");
        }
    }
}

/// Without a face the tick keeps its pace but pushes nothing: the head
/// stays whoever else's, as in Python before a first target.
#[test]
fn pushes_nothing_before_a_face() {
    init();
    let (_e, mut h) = harness();
    h.use_testclock();
    h.set_src_caps_str("video/x-raw,format=GRAY8,width=320,height=180,framerate=30/1");
    h.play();
    for _ in 1..=10u64 {
        assert!(tick(&mut h).is_none());
    }
}

/// Each frame posts what was seen: Backend.set_tracking_face's FaceTarget.
#[test]
fn posts_the_tracked_face() {
    use gst::prelude::*;
    init();
    let (e, mut h) = harness();
    let bus = gst::Bus::new();
    e.set_bus(Some(&bus));
    h.set_src_caps_str("video/x-raw,format=GRAY8,width=320,height=180,framerate=30/1");
    let faces = || {
        std::iter::from_fn(|| bus.pop_filtered(&[gst::MessageType::Element]))
            .filter_map(|m| m.structure().map(|s| s.to_owned()))
            .filter(|s| s.name() == "reachyfacetrack-face")
            .collect::<Vec<_>>()
    };
    assert_eq!(h.push(frame(3, &[(160, 90, 40)])), Ok(gst::FlowSuccess::Ok));
    let seen = faces();
    assert_eq!(seen.len(), 1);
    let s = &seen[0];
    assert!(s.get::<bool>("detected").unwrap());
    // The nose at the image centre, eyes level.
    assert!(s.get::<f64>("x").unwrap().abs() < 0.01 && s.get::<f64>("y").unwrap().abs() < 0.01);
    assert_eq!(s.get::<f64>("roll").unwrap(), 0.0);
    assert_eq!(
        s.get::<gst::ClockTime>("captured").unwrap(),
        gst::ClockTime::from_nseconds(3 * FRAME_NS)
    );
    // A face too small to acquire: seen as no face, without coordinates.
    let (e2, mut h2) = harness();
    let bus2 = gst::Bus::new();
    e2.set_bus(Some(&bus2));
    h2.set_src_caps_str("video/x-raw,format=GRAY8,width=320,height=180,framerate=30/1");
    assert_eq!(h2.push(frame(0, &[(160, 90, 4)])), Ok(gst::FlowSuccess::Ok));
    let m = bus2.pop_filtered(&[gst::MessageType::Element]).unwrap();
    let s = m.structure().unwrap();
    assert!(!s.get::<bool>("detected").unwrap() && !s.has_field("x"));
}

#[test]
fn calibration_properties() {
    use gst::prelude::*;
    init();
    let e = gst::ElementFactory::make("reachyfacetrack")
        .build()
        .unwrap();
    let doubles = |name: &str| -> Vec<f64> {
        e.property::<gst::Array>(name)
            .iter()
            .map(|v| v.get::<f64>().unwrap())
            .collect()
    };
    assert_eq!(doubles("camera-matrix")[0], 2001.8076426486707);
    assert_eq!(doubles("distortion").len(), 12);
    assert_eq!(e.property::<u32>("calibration-width"), 3840);

    let k = [184.0, 0.0, 160.0, 0.0, 200.0, 90.0, 0.0, 0.0, 1.0];
    e.set_property("camera-matrix", gst::Array::new(k));
    e.set_property("distortion", gst::Array::new([0.1, 0.01, 0.0, 0.0]));
    assert_eq!(doubles("camera-matrix"), k);
    assert_eq!(doubles("distortion"), [0.1, 0.01, 0.0, 0.0]);

    // A K that isn't 3x3 is ignored.
    e.set_property("camera-matrix", gst::Array::new([1.0, 2.0]));
    assert_eq!(doubles("camera-matrix"), k);
}

/// facetrack_ref.py's "still face, measured identity".
#[rustfmt::skip]
const PYTHON_STILL: [f64; 16] = [
    0.9988077210006828, 0.0432390149622896, -0.022661069138789642, 0.0,
    -0.04336799030593135, 0.999045471134026, -0.005231063316085156, 0.0,
    0.022413252469169944, 0.006207591455882359, 0.9997295193811525, 0.0,
    0.0, 0.0, 0.0, 1.0,
];

/// With measured poses on the `pose` pad, faces are projected from them, not
/// from the commanded aim: a head that never moves keeps the same target.
#[test]
fn follows_measured_pose() {
    init();
    let (e, mut h) = harness();
    let mut poses = gst_check::Harness::with_element(&e, Some("pose"), None);
    poses.set_src_caps_str("application/x-reachy-target");
    h.use_testclock();
    h.set_src_caps_str("video/x-raw,format=GRAY8,width=320,height=180,framerate=30/1");
    h.play();

    let mut identity = [0.0f64; 19];
    for i in [0, 5, 10, 15] {
        identity[i] = 1.0;
    }
    let bytes: Vec<u8> = identity.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut last = Vec::new();
    let mut next_frame = 0;
    for j in 1..=150u64 {
        let mut pose = gst::Buffer::from_slice(bytes.clone());
        pose.get_mut()
            .unwrap()
            .set_pts(gst::ClockTime::from_nseconds((j - 1) * TICK_NS));
        assert_eq!(poses.push(pose), Ok(gst::FlowSuccess::Ok));
        while next_frame * FRAME_NS + LATENCY_NS <= j * TICK_NS {
            assert_eq!(
                h.push(frame(next_frame, &[(166, 52, 40)])),
                Ok(gst::FlowSuccess::Ok)
            );
            next_frame += 1;
        }
        let Some(buf) = tick(&mut h) else { continue };
        let map = buf.map_readable().unwrap();
        last = map
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect();
    }
    // 0.85^140 of the way left: the aim sits on the target.
    for (i, (a, b)) in last.iter().zip(PYTHON_STILL).enumerate() {
        assert!((a - b).abs() < 1e-6, "value {i}: {a} != {b}");
    }
}

/// A flush on the video pad starts over: the aim goes, nothing is pushed
/// until the next face.
#[test]
fn a_flush_starts_tracking_over() {
    init();
    let (e, mut h) = harness();
    let mut poses = gst_check::Harness::with_element(&e, Some("pose"), None);
    poses.set_src_caps_str("application/x-reachy-target");
    let mut identity = [0.0f64; 19];
    for i in [0, 5, 10, 15] {
        identity[i] = 1.0;
    }
    let mut pose = gst::Buffer::from_slice(
        identity
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
    );
    pose.get_mut().unwrap().set_pts(gst::ClockTime::ZERO);
    assert_eq!(poses.push(pose), Ok(gst::FlowSuccess::Ok));
    h.use_testclock();
    h.set_src_caps_str("video/x-raw,format=GRAY8,width=320,height=180,framerate=30/1");
    h.play();
    assert_eq!(h.push(frame(0, &[(166, 52, 40)])), Ok(gst::FlowSuccess::Ok));
    assert!(tick(&mut h).is_some(), "a face gives an aim");
    assert!(h.push_event(gst::event::FlushStart::new()));
    assert!(h.push_event(gst::event::FlushStop::new(false)));
    for _ in 0..5 {
        assert!(tick(&mut h).is_none(), "no aim after the flush");
    }
}

/// The measured pose `identity` (the head at rest) at running time `t`.
fn rest_pose(t: u64) -> gst::Buffer {
    let mut identity = [0.0f64; 19];
    for i in [0, 5, 10, 15] {
        identity[i] = 1.0;
    }
    let bytes: Vec<u8> = identity.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut pose = gst::Buffer::from_slice(bytes);
    pose.get_mut()
        .unwrap()
        .set_pts(gst::ClockTime::from_nseconds(t));
    pose
}

/// reachydoasrc's reading at running time `t`: speech from `angle`.
fn speech(angle: f64, t: u64) -> gst::Buffer {
    let bytes: Vec<u8> = [angle, 1.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut b = gst::Buffer::from_slice(bytes);
    b.get_mut()
        .unwrap()
        .set_pts(gst::ClockTime::from_nseconds(t));
    b
}

/// The yaw of a pushed target's head rotation.
fn yaw(buf: &gst::Buffer) -> f64 {
    let map = buf.map_readable().unwrap();
    let v: Vec<f64> = map
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    v[4].atan2(v[0])
}

/// Speech from the left with no face in view turns the head left, level;
/// 2 s after the last sound, it recenters.
#[test]
fn a_sound_leads_where_no_face_is() {
    init();
    let (e, mut h) = harness();
    let mut poses = gst_check::Harness::with_element(&e, Some("pose"), None);
    poses.set_src_caps_str("application/x-reachy-target");
    let mut sound = gst_check::Harness::with_element(&e, Some("sound"), None);
    sound.set_src_caps_str("application/x-reachy-doa");
    h.use_testclock();
    h.set_src_caps_str("video/x-raw,format=GRAY8,width=320,height=180,framerate=30/1");
    h.play();
    let mut last = None;
    for j in 1..=260u64 {
        assert_eq!(
            poses.push(rest_pose((j - 1) * TICK_NS)),
            Ok(gst::FlowSuccess::Ok)
        );
        if (10..=35).contains(&j) {
            // 0.5 s of speech from the head's left (exactly 0 means none).
            assert_eq!(
                sound.push(speech(0.01, (j - 1) * TICK_NS)),
                Ok(gst::FlowSuccess::Ok)
            );
        }
        let pushed = tick(&mut h);
        if j < 30 {
            assert!(
                pushed.is_none(),
                "nothing before 400 ms of speech, tick {j}"
            );
            continue;
        }
        let aim = yaw(&pushed.expect("the sound gives an aim"));
        if j == 100 {
            // 0.85^90 of the way: on the sound, a quarter turn left.
            assert!(
                (aim - (std::f64::consts::FRAC_PI_2 - 0.01)).abs() < 1e-3,
                "{aim}"
            );
        }
        last = Some(aim);
    }
    // Heard last at tick 35 (0.68 s), recentered from 2.68 s on: back at rest.
    assert!(last.unwrap().abs() < 1e-3, "{last:?}");
}

/// A sound while a face is tracked changes nothing: the face keeps the head.
#[test]
fn a_face_wins_over_a_sound() {
    init();
    let (e, mut h) = harness();
    let mut poses = gst_check::Harness::with_element(&e, Some("pose"), None);
    poses.set_src_caps_str("application/x-reachy-target");
    let mut sound = gst_check::Harness::with_element(&e, Some("sound"), None);
    sound.set_src_caps_str("application/x-reachy-doa");
    h.use_testclock();
    h.set_src_caps_str("video/x-raw,format=GRAY8,width=320,height=180,framerate=30/1");
    h.play();
    let mut last = Vec::new();
    let mut next_frame = 0;
    for j in 1..=150u64 {
        assert_eq!(
            poses.push(rest_pose((j - 1) * TICK_NS)),
            Ok(gst::FlowSuccess::Ok)
        );
        while next_frame * FRAME_NS + LATENCY_NS <= j * TICK_NS {
            assert_eq!(
                h.push(frame(next_frame, &[(166, 52, 40)])),
                Ok(gst::FlowSuccess::Ok)
            );
            next_frame += 1;
        }
        if j % 10 == 0 {
            assert_eq!(
                sound.push(speech(0.01, (j - 1) * TICK_NS)),
                Ok(gst::FlowSuccess::Ok)
            );
        }
        let Some(buf) = tick(&mut h) else { continue };
        let map = buf.map_readable().unwrap();
        last = map
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect();
    }
    // As follows_measured_pose, with no sound.
    for (i, (a, b)) in last.iter().zip(PYTHON_STILL).enumerate() {
        assert!((a - b).abs() < 1e-6, "value {i}: {a} != {b}");
    }
}

/// No estimate (exactly 0, as the array reads through silences), lone
/// readings, speech in view and a short burst (a tap) lead nothing.
#[test]
fn stray_readings_lead_nothing() {
    init();
    let (e, mut h) = harness();
    let mut poses = gst_check::Harness::with_element(&e, Some("pose"), None);
    poses.set_src_caps_str("application/x-reachy-target");
    let mut sound = gst_check::Harness::with_element(&e, Some("sound"), None);
    sound.set_src_caps_str("application/x-reachy-doa");
    h.use_testclock();
    h.set_src_caps_str("video/x-raw,format=GRAY8,width=320,height=180,framerate=30/1");
    h.play();
    for j in 1..=60u64 {
        assert_eq!(
            poses.push(rest_pose((j - 1) * TICK_NS)),
            Ok(gst::FlowSuccess::Ok)
        );
        // No estimate, lone readings far apart, and speech in view (the
        // robot hearing its own speaker reads there too).
        let angle = match j {
            20 => 0.6,
            25 => 2.7,
            30..=40 => 1.6,
            // A tap: 80 ms of "speech".
            45..=49 => 0.3,
            _ => 0.0,
        };
        assert_eq!(
            sound.push(speech(angle, (j - 1) * TICK_NS)),
            Ok(gst::FlowSuccess::Ok)
        );
        assert!(tick(&mut h).is_none(), "tick {j} aimed");
    }
}
