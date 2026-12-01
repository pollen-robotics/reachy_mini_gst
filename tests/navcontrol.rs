// SPDX-License-Identifier: Apache-2.0

//! navcontrol on a test clock (one tick = 50 ms): nothing before START; the
//! latest command, capped keeping its arc, every tick while running; the
//! stale watchdog halts with one zero command and a message; STOP sends one
//! zero; a finished exploration halts.

use gst::prelude::*;
use gstreachymini::navette::command_to_bytes;
use navette_core::controller::State;
use navette_core::navigator::NavOut;

fn init() {
    use std::sync::Once;
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        gst::init().unwrap();
        gstreachymini::plugin_register_static().expect("reachymini test");
    });
}

fn harness() -> (gst::Element, gst::Bus, gst_check::Harness) {
    init();
    let e = gst::ElementFactory::make("navcontrol").build().unwrap();
    let bus = gst::Bus::new();
    e.set_bus(Some(&bus));
    let mut h = gst_check::Harness::with_element(&e, Some("sink"), Some("src"));
    h.use_testclock();
    h.set_src_caps_str("application/x-navette-command");
    h.play();
    (e, bus, h)
}

fn command(h: &mut gst_check::Harness, v: f64, w: f64, finished: bool, ms: u64) {
    let out = NavOut {
        v,
        w,
        v_req: v,
        w_req: w,
        state: State::Forward,
        finished,
        blind_stop: false,
    };
    let mut buf = gst::Buffer::from_mut_slice(command_to_bytes(&out));
    buf.get_mut()
        .unwrap()
        .set_pts(gst::ClockTime::from_mseconds(ms));
    assert_eq!(h.push(buf), Ok(gst::FlowSuccess::Ok));
}

fn tick(h: &mut gst_check::Harness) -> (f64, f64) {
    assert!(h.crank_single_clock_wait().is_ok());
    let buf = h.pull().expect("a base command");
    let map = buf.map_readable().unwrap();
    let v: Vec<f64> = map
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    (v[0], v[1])
}

/// A tick that sends no command, only a GAP; waits for the ticker to re-arm.
fn silent_tick(h: &mut gst_check::Harness, why: &str) {
    assert!(h.crank_single_clock_wait().is_ok());
    assert!(h.wait_for_clock_id_waits(1, 1).is_ok(), "ticker re-armed");
    assert!(h.try_pull().is_none(), "{why}");
    let gap = std::iter::from_fn(|| h.try_pull_event()).any(|e| e.type_() == gst::EventType::Gap);
    assert!(gap, "{why}: a GAP for the tick");
}

fn halt_reason(bus: &gst::Bus) -> Option<String> {
    std::iter::from_fn(|| bus.pop_filtered(&[gst::MessageType::Element])).find_map(|m| {
        let s = m.structure()?;
        (s.name() == "navcontrol-halt").then(|| s.get::<String>("reason").unwrap())
    })
}

#[test]
fn start_drive_stale_halt() {
    let (e, bus, mut h) = harness();
    command(&mut h, 0.3, 0.4, false, 0);
    silent_tick(&mut h, "nothing before START");

    e.set_property("running", true);
    // 0.3 m/s, 0.4 rad/s capped to 0.15 m/s keeping the arc: 0.2 rad/s.
    let (v, w) = tick(&mut h);
    assert!(
        (v - 0.15).abs() < 1e-12 && (w - 0.2).abs() < 1e-12,
        "{v} {w}"
    );
    // Fresh commands keep it driving.
    command(&mut h, 0.1, 0.0, false, 150);
    assert_eq!(tick(&mut h), (0.1, 0.0));
    // None after the one at 150 ms: the first tick more than 0.9 s later
    // (1.10 s; this loop starts at 200 ms) halts.
    let mut n = 0;
    let last = loop {
        let cmd = tick(&mut h);
        n += 1;
        if cmd == (0.0, 0.0) {
            break n;
        }
        assert_eq!(cmd, (0.1, 0.0));
    };
    assert_eq!(
        last, 19,
        "halted at the first tick over 0.9 s after the command"
    );
    assert!(!e.property::<bool>("running"), "the halt stops the run");
    assert_eq!(
        halt_reason(&bus).as_deref(),
        Some("no navigator output for 0.9 s")
    );
    silent_tick(&mut h, "nothing after the halt");
}

#[test]
fn stop_sends_one_zero_and_finished_halts() {
    let (e, bus, mut h) = harness();
    e.set_property("running", true);
    command(&mut h, 0.1, 0.0, false, 0);
    assert_eq!(tick(&mut h), (0.1, 0.0));
    e.set_property("running", false);
    assert_eq!(tick(&mut h), (0.0, 0.0), "STOP: one zero");
    silent_tick(&mut h, "then nothing");

    e.set_property("running", true);
    command(&mut h, 0.0, 0.0, true, 150);
    assert_eq!(tick(&mut h), (0.0, 0.0), "finished: halt");
    assert_eq!(halt_reason(&bus).as_deref(), Some("exploration finished"));
    silent_tick(&mut h, "nothing after the halt");
}

/// The commands ending while driving: one zero, then the stream ends.
#[test]
fn eos_stops_then_ends() {
    let (e, _, mut h) = harness();
    e.set_property("running", true);
    command(&mut h, 0.1, 0.0, false, 0);
    assert_eq!(tick(&mut h), (0.1, 0.0));
    assert!(h.push_event(gst::event::Eos::new()));
    assert_eq!(tick(&mut h), (0.0, 0.0), "a last zero");
    assert!(h.crank_single_clock_wait().is_ok());
    let eos = std::iter::from_fn(|| h.pull_event().ok()).any(|e| e.type_() == gst::EventType::Eos);
    assert!(eos, "then EOS");
}

/// Never STARTed, navcontrol sends no command: its GAPs still let a sink
/// preroll, so the pipeline reaches PLAYING. Without them the sink waited
/// for a buffer and held every other branch (robot test, 2026-12-01).
#[test]
fn a_silent_navcontrol_lets_its_sink_preroll() {
    init();
    let pipeline = gst::parse::launch(
        "appsrc is-live=true format=time caps=application/x-navette-command ! navcontrol ! fakesink",
    )
    .unwrap();
    pipeline.set_state(gst::State::Playing).unwrap();
    let (result, current, _) = pipeline.state(gst::ClockTime::from_seconds(5));
    pipeline.set_state(gst::State::Null).unwrap();
    assert_eq!(
        (result, current),
        (Ok(gst::StateChangeSuccess::Success), gst::State::Playing)
    );
}
