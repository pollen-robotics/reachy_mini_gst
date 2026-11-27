// SPDX-License-Identifier: Apache-2.0

//! `reachymix` against the daemon's update_target_head_joints_from_ik
//! (scripts/mix_ref.py), plus the control tick's precedence rules.

use gst::prelude::*;

const TICK_NS: u64 = 20_000_000;

/// Python's composed target: head row-major x16, body yaw.
#[rustfmt::skip]
const PYTHON: [(&str, [f64; 17]); 4] = [
    ("target", [0.9512512425641977, -0.27245290299971897, -0.14453542530153474, 0.005, 0.25488700224417876, 0.9583331066509085, -0.12895841493983443, -0.003, 0.17364817766693033, 0.08583165117743129, 0.9810602621904069, 0.005, 0.0, 0.0, 0.0, 1.0, 0.1]),
    ("blend", [0.9299496839589865, -0.3640319837889624, -0.05171363537070415, 0.003, 0.360456102631864, 0.9303553194912386, -0.06715934462010756, -0.0018, 0.07256020520938923, 0.0438143158457122, 0.9964011854403545, 0.003, 0.0, 0.0, 0.0, 1.0, 0.1]),
    ("blend+offsets", [0.8877396730935898, -0.4564827790144838, -0.059512564042398075, 0.005, 0.4472395471023791, 0.8858561700370762, -0.12343270844837521, -0.0028, 0.10906447782548385, 0.08295974005779337, 0.9905668181431266, 0.006, 0.0, 0.0, 0.0, 1.0, 0.1]),
    ("offsets", [0.9180570938305289, -0.36882228636201553, -0.1454004592500961, 0.007, 0.3392372176222481, 0.9206241422625212, -0.1933114038625573, -0.004, 0.20515672703413568, 0.1281456583973594, 0.9703037707782797, 0.008, 0.0, 0.0, 0.0, 1.0, 0.1]),
];
// mix_ref.py's inputs: TARGET = create_head_pose(0.005, -0.003, 0.005, roll 5, pitch -10, yaw 15 deg),
// AIM = create_head_pose(yaw 30, pitch 5 deg), antennas [0.1, -0.2], body yaw 0.1.
const ANTENNAS: [f64; 2] = [0.1, -0.2];
const OFFSETS: [f64; 6] = [0.002, -0.001, 0.003, 0.05, -0.02, 0.1];

fn init() {
    use std::sync::Once;
    static INIT: Once = Once::new();

    INIT.call_once(|| {
        gst::init().unwrap();
        gstreachymini::plugin_register_static().expect("reachymini test");
    });
}

#[rustfmt::skip]
fn head_pose(x: f64, y: f64, z: f64, roll: f64, pitch: f64, yaw: f64) -> [f64; 16] {
    // Same maths as pose::create_head_pose, kept local so the test doesn't lean on the crate.
    let (sr, cr) = roll.to_radians().sin_cos();
    let (sp, cp) = pitch.to_radians().sin_cos();
    let (sy, cy) = yaw.to_radians().sin_cos();
    // Rz(yaw) Ry(pitch) Rx(roll), row-major.
    [
        cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr, x,
        sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr, y,
        -sp, cp * sr, cp * cr, z,
        0.0, 0.0, 0.0, 1.0,
    ]
}

fn target(head: [f64; 16], body_yaw: f64, antennas: [f64; 2]) -> [f64; 19] {
    let mut t = [0.0; 19];
    t[..16].copy_from_slice(&head);
    t[16] = body_yaw;
    t[17..].copy_from_slice(&antennas);
    t
}

fn bytes(values: &[f64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn values(buf: &gst::Buffer) -> Vec<f64> {
    let map = buf.map_readable().unwrap();
    map.as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect()
}

/// Poses in on `pose`, targets out of `src`; `move` left to the test.
fn harness() -> (gst::Element, gst_check::Harness) {
    init();
    let e = gst::ElementFactory::make("reachymix").build().unwrap();
    let mut h = gst_check::Harness::with_element(&e, Some("pose"), Some("src"));
    h.use_testclock();
    h.set_src_caps_str("application/x-reachy-target");
    h.play();
    (e, h)
}

fn push_pose(h: &mut gst_check::Harness, t: &[f64; 19], pts_ns: u64) {
    let mut buf = gst::Buffer::from_slice(bytes(t));
    buf.get_mut()
        .unwrap()
        .set_pts(gst::ClockTime::from_nseconds(pts_ns));
    assert_eq!(h.push(buf), Ok(gst::FlowSuccess::Ok));
}

/// One tick: crank the clock, pull the target and its time.
fn tick_at(h: &mut gst_check::Harness) -> (Vec<f64>, gst::ClockTime) {
    assert!(h.crank_single_clock_wait().is_ok());
    let buf = h.pull().expect("target");
    (values(&buf), buf.pts().unwrap())
}

fn tick(h: &mut gst_check::Harness) -> Vec<f64> {
    tick_at(h).0
}

/// One tick that must emit nothing. Waits for the ticker to re-arm, so the
/// tick is over before the test changes an input.
fn silent_tick(h: &mut gst_check::Harness, why: &str) {
    assert!(h.crank_single_clock_wait().is_ok());
    assert!(h.wait_for_clock_id_waits(1, 1).is_ok(), "ticker re-armed");
    assert!(h.try_pull().is_none(), "{why}");
}

/// set_target: the three parts are three properties.
fn set_target(e: &gst::Element, t: &[f64; 19]) {
    e.set_property("head", gst::Array::new(t[..16].iter().copied()));
    e.set_property("body-yaw", t[16]);
    e.set_property("antennas", gst::Array::new(t[17..].iter().copied()));
}

fn assert_close(out: &[f64], expected: &[f64], what: &str) {
    for (i, (a, b)) in out.iter().zip(expected).enumerate() {
        assert!((a - b).abs() < 1e-9, "{what} value {i}: {a} != {b}");
    }
}

#[test]
fn composes_like_python() {
    let (e, mut h) = harness();
    let identity = target(head_pose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 0.0, ANTENNAS);
    push_pose(&mut h, &identity, 0);
    let set = target(
        head_pose(0.005, -0.003, 0.005, 5.0, -10.0, 15.0),
        0.1,
        ANTENNAS,
    );
    set_target(&e, &set);
    let aim = head_pose(0.0, 0.0, 0.0, 0.0, 5.0, 30.0);

    let steps: [(&str, &dyn Fn()); 4] = [
        ("target", &|| {}),
        ("blend", &|| {
            e.set_property("tracking-aim", gst::Array::new(aim));
            e.set_property("tracking-weight", 0.4f64);
        }),
        ("blend+offsets", &|| {
            e.set_property("speech-offsets", gst::Array::new(OFFSETS))
        }),
        ("offsets", &|| e.set_property("tracking-weight", 0.0f64)),
    ];
    for (k, ((case, expected), (name, setup))) in PYTHON.iter().zip(steps).enumerate() {
        assert_eq!(*case, name);
        setup();
        let (out, pts) = tick_at(&mut h);
        assert_eq!(out.len(), 19);
        assert_close(&out[..17], expected, case);
        assert_eq!(&out[17..], &ANTENNAS, "{case} antennas pass through");
        let k = k as u64 + 1;
        assert_eq!(
            pts,
            gst::ClockTime::from_nseconds(k * TICK_NS),
            "{case} tick time"
        );
    }
}

/// The `aim` pad is the same input as `tracking-aim`: an aim pushed on it
/// blends as Python's (the "blend" case above).
#[test]
fn aim_pad_blends_like_the_property() {
    let (e, mut h) = harness();
    push_pose(
        &mut h,
        &target(head_pose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 0.0, ANTENNAS),
        0,
    );
    set_target(
        &e,
        &target(
            head_pose(0.005, -0.003, 0.005, 5.0, -10.0, 15.0),
            0.1,
            ANTENNAS,
        ),
    );
    e.set_property("tracking-weight", 0.4f64);

    let aim = gst::Pad::builder(gst::PadDirection::Src).build();
    aim.link(&e.static_pad("aim").unwrap()).unwrap();
    aim.set_active(true).unwrap();
    aim.push_event(gst::event::StreamStart::new("aim"));
    aim.push_event(gst::event::Caps::new(&gst::Caps::new_empty_simple(
        "application/x-reachy-target",
    )));
    aim.push_event(gst::event::Segment::new(&gst::FormattedSegment::<
        gst::ClockTime,
    >::new()));
    let pose = target(head_pose(0.0, 0.0, 0.0, 0.0, 5.0, 30.0), 0.0, [0.0; 2]);
    assert_eq!(
        aim.push(gst::Buffer::from_slice(bytes(&pose))),
        Ok(gst::FlowSuccess::Ok)
    );

    let (case, expected) = &PYTHON[1];
    assert_eq!(*case, "blend");
    assert_close(&tick(&mut h)[..17], expected, case);
}

/// A source linked to a new `offsets_%u` pad, ready to push offsets.
fn sway_pad(e: &gst::Element) -> (gst::Pad, gst::Pad) {
    let sink = e.request_pad_simple("offsets_%u").unwrap();
    let src = gst::Pad::builder(gst::PadDirection::Src).build();
    src.link(&sink).unwrap();
    src.set_active(true).unwrap();
    src.push_event(gst::event::StreamStart::new("sway"));
    src.push_event(gst::event::Caps::new(&gst::Caps::new_empty_simple(
        "application/x-reachy-speech-offsets",
    )));
    src.push_event(gst::event::Segment::new(&gst::FormattedSegment::<
        gst::ClockTime,
    >::new()));
    (src, sink)
}

fn sway(src: &gst::Pad, offsets: [f64; 6]) {
    assert_eq!(
        src.push(gst::Buffer::from_slice(bytes(&offsets))),
        Ok(gst::FlowSuccess::Ok)
    );
}

/// `offsets_%u` pads count while `wobble` is on, summed; a released pad's
/// offsets go with it. Python's "target" (no offsets) and "offsets" cases.
#[test]
fn offsets_pads_sum_while_wobbling() {
    let (e, mut h) = harness();
    push_pose(
        &mut h,
        &target(head_pose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 0.0, ANTENNAS),
        0,
    );
    set_target(
        &e,
        &target(
            head_pose(0.005, -0.003, 0.005, 5.0, -10.0, 15.0),
            0.1,
            ANTENNAS,
        ),
    );
    let (still, with_offsets) = (&PYTHON[0], &PYTHON[3]);
    assert_eq!((still.0, with_offsets.0), ("target", "offsets"));
    let half = OFFSETS.map(|o| o / 2.0);

    let (a, a_sink) = sway_pad(&e);
    sway(&a, OFFSETS);
    assert_close(&tick(&mut h)[..17], &still.1, "wobble off: ignored");
    e.set_property("wobble", true);
    assert_close(&tick(&mut h)[..17], &with_offsets.1, "one pad");

    let (b, b_sink) = sway_pad(&e);
    sway(&a, half);
    sway(&b, half);
    assert_close(&tick(&mut h)[..17], &with_offsets.1, "two pads, summed");

    e.release_request_pad(&b_sink);
    sway(&a, OFFSETS);
    assert_close(&tick(&mut h)[..17], &with_offsets.1, "b released: a alone");
    e.release_request_pad(&a_sink);
    assert_close(&tick(&mut h)[..17], &still.1, "all released");
}

/// Until a target is set the tick emits nothing (the sink keeps its pinned
/// goals). A partial first target merges into the measured pose; `pin`
/// forgets the target, silencing the tick again.
#[test]
fn seeds_from_the_measured_pose() {
    let (e, mut h) = harness();
    silent_tick(&mut h, "no goal before any pose");

    let rest = target(head_pose(0.0, 0.0, -0.01, 0.0, 10.0, 0.0), 0.0, [-3.0, 3.0]);
    push_pose(&mut h, &rest, 0);
    silent_tick(&mut h, "no goal before a target either");

    // A partial first target merges into the measured pose.
    e.set_property("body-yaw", 0.3f64);
    let mut expected = rest;
    expected[16] = 0.3;
    assert_eq!(
        tick(&mut h),
        expected,
        "body-yaw alone merges into the pose"
    );

    let up = target(head_pose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 0.0, ANTENNAS);
    set_target(&e, &up);
    assert_eq!(tick(&mut h), up);

    e.set_property("pin", true);
    silent_tick(&mut h, "pin silences the tick");
}

/// A linked move drives the head and blocks targets until it ends; its last
/// value is then held.
#[test]
fn moves_take_precedence_and_hold() {
    let (e, mut h) = harness();
    let bus = gst::Bus::new();
    e.set_bus(Some(&bus));
    let warnings = || std::iter::from_fn(|| bus.pop_filtered(&[gst::MessageType::Warning])).count();
    let ended = || {
        std::iter::from_fn(|| bus.pop_filtered(&[gst::MessageType::Element]))
            .filter(|m| {
                m.structure()
                    .is_some_and(|s| s.name() == "reachymix-move-ended")
            })
            .count()
    };
    let identity = target(head_pose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 0.0, ANTENNAS);
    push_pose(&mut h, &identity, 0);
    assert!(!e.property::<bool>("move-running"));

    let mut moves = gst_check::Harness::with_element(&e, Some("move"), None);
    moves.set_src_caps_str("application/x-reachy-target");
    assert!(e.property::<bool>("move-running"), "linked = running");

    let step1 = target(head_pose(0.0, 0.0, 0.0, 0.0, 0.0, 5.0), 0.0, ANTENNAS);
    let step2 = target(head_pose(0.0, 0.0, 0.0, 0.0, 0.0, 10.0), 0.0, ANTENNAS);
    assert_eq!(
        moves.push(gst::Buffer::from_slice(bytes(&step1))),
        Ok(gst::FlowSuccess::Ok)
    );
    assert_eq!(tick(&mut h), step1);
    // Read back, the target is the move's (Python's target_head_pose).
    let head: Vec<f64> = e
        .property::<gst::Array>("head")
        .iter()
        .map(|v| v.get().unwrap())
        .collect();
    assert_eq!(head, step1[..16]);

    // The SDK target is dropped while the move runs, with one warning per move.
    let elsewhere = target(head_pose(0.0, 0.0, 0.0, 0.0, 0.0, -20.0), 0.0, ANTENNAS);
    set_target(&e, &elsewhere);
    set_target(&e, &elsewhere);
    assert_eq!(warnings(), 1, "one warning per move, not per target");
    assert_eq!(
        moves.push(gst::Buffer::from_slice(bytes(&step2))),
        Ok(gst::FlowSuccess::Ok)
    );
    assert_eq!(tick(&mut h), step2);

    assert!(moves.push_event(gst::event::Eos::new()));
    assert!(!e.property::<bool>("move-running"), "EOS ends the move");
    assert_eq!(tick(&mut h), step2, "the last move value is held");
    // Removing the ended move posts nothing more: the daemon would take it
    // for the end of the next one.
    moves
        .srcpad()
        .unwrap()
        .unlink(&e.static_pad("move").unwrap())
        .unwrap();
    assert_eq!(ended(), 1, "one move-ended per move");

    // Targets are accepted again.
    set_target(&e, &elsewhere);
    assert_eq!(tick(&mut h), elsewhere);
}
