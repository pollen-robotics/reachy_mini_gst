// SPDX-License-Identifier: Apache-2.0

//! The motor pipeline on the mock bus (src/mockbus.rs): the sink's goals are the
//! IK of the mixer's target, the sink's mode drives torque, the source
//! reports faulty motors and a dead bus.

use std::time::{Duration, Instant};

use gst::prelude::*;
use gstreachymini::mockbus::{
    self, Bus, GOAL_PWM, HARDWARE_ERROR_STATUS, IDS, PRESENT_INPUT_VOLTAGE, TORQUE_ENABLE,
};

fn init() {
    use std::sync::Once;
    static INIT: Once = Once::new();

    INIT.call_once(|| {
        gst::init().unwrap();
        gstreachymini::plugin_register_static().expect("reachymini test");
    });
}

/// A pipeline that goes to NULL when dropped, so a failed assertion doesn't
/// tear down playing elements.
struct Running(gst::Pipeline);

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.0.set_state(gst::State::Null);
    }
}

impl std::ops::Deref for Running {
    type Target = gst::Pipeline;
    fn deref(&self) -> &gst::Pipeline {
        &self.0
    }
}

/// The full control core: positions ! fk ! mix.pose, mix ! ik ! motors.
fn motor_pipeline(port: &str) -> Running {
    Running(
        gst::parse::launch(&format!(
            "reachyminisrc name=positions serial-port={port} ! reachyfk ! mix.pose \
             reachymix name=mix ! reachyik ! reachyminisink name=motors serial-port={port} sync=false"
        ))
        .unwrap()
        .downcast::<gst::Pipeline>()
        .unwrap(),
    )
}

fn message_text(m: &gst::Message) -> String {
    match m.view() {
        gst::MessageView::Warning(w) => format!("{} {:?}", w.error(), w.debug()),
        gst::MessageView::Error(e) => format!("{} {:?}", e.error(), e.debug()),
        _ => String::new(),
    }
}

/// Waits for a bus message matching `pred`, or fails after `timeout`.
fn wait_for(
    pipeline: &gst::Pipeline,
    timeout: Duration,
    mut pred: impl FnMut(&gst::Message) -> bool,
) -> gst::Message {
    let bus = pipeline.bus().unwrap();
    let deadline = Instant::now() + timeout;
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        assert!(!left.is_zero(), "no matching message within {timeout:?}");
        let Some(msg) = bus.timed_pop(gst::ClockTime::from_nseconds(left.as_nanos() as u64)) else {
            continue;
        };
        if matches!(msg.view(), gst::MessageView::Error(_)) && !pred(&msg) {
            panic!("pipeline error: {}", message_text(&msg));
        }
        if pred(&msg) {
            return msg;
        }
    }
}

/// The mock processes the bus after the sink's write returns: poll.
fn eventually(what: &str, mut cond: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(2);
    while !cond() {
        assert!(
            Instant::now() < deadline,
            "{what} did not happen within 2 s"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// A motor's torque register. Never assert while holding the mock's lock: a
/// panic would poison it and kill the mock.
fn torque(bus: &Bus, id: u8) -> u8 {
    bus.motors.lock().unwrap().reg_u8(id, TORQUE_ENABLE)
}

fn fk(joints: &[f64; 9]) -> [f64; 16] {
    let mut h = gst_check::Harness::new("reachyfk");
    h.set_src_caps_str("application/x-reachy-joints");
    let bytes: Vec<u8> = joints.iter().flat_map(|v| v.to_le_bytes()).collect();
    h.push(gst::Buffer::from_slice(bytes)).unwrap();
    let buf = h.pull().unwrap();
    let map = buf.map_readable().unwrap();
    let values: Vec<f64> = map
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    values[..16].try_into().unwrap()
}

#[test]
fn elements_on_one_port_share_the_bus() {
    init();
    let bus = Bus::start();
    let port = &bus.port;
    let pipeline = gst::parse::launch(&format!(
        "reachyminisrc serial-port={port} ! fakesink reachyminisrc serial-port={port} ! fakesink"
    ))
    .unwrap();
    assert!(pipeline.set_state(gst::State::Paused).is_ok());
    assert!(pipeline.context("reachy-mini.motor-bus").is_some());

    // Live, with at least one read of latency, no maximum.
    let mut q = gst::query::Latency::new();
    let src = pipeline
        .downcast_ref::<gst::Bin>()
        .unwrap()
        .by_name("reachyminisrc0")
        .unwrap();
    assert!(src.static_pad("src").unwrap().query(&mut q));
    assert_eq!(
        q.result(),
        (true, gst::ClockTime::from_mseconds(2), gst::ClockTime::NONE)
    );

    // Control: another pipeline can't open the port the first one holds.
    let other =
        gst::parse::launch(&format!("reachyminisrc serial-port={port} ! fakesink")).unwrap();
    assert!(other.set_state(gst::State::Paused).is_err());

    other.set_state(gst::State::Null).unwrap();
    pipeline.set_state(gst::State::Null).unwrap();
}

/// Torque on pins the goals to the present pose and nothing moves until a
/// target is set; a head target then moves the goals to its IK, which FK
/// brings back to the target.
#[test]
fn goals_follow_the_target() {
    init();
    let bus = Bus::start();
    let pipeline = motor_pipeline(&bus.port);
    let mix = pipeline.by_name("mix").unwrap();
    pipeline.set_state(gst::State::Playing).unwrap();

    for id in IDS {
        eventually("torque on", || torque(&bus, id) == 1);
    }
    std::thread::sleep(Duration::from_millis(200));
    let goals = bus.motors.lock().unwrap().goals();
    for (g, s) in goals.iter().zip(mockbus::SLEEP_JOINTS) {
        // Goals are quantized to the motors' 2 pi / 4096 steps.
        assert!(
            (g - s).abs() < 5e-3,
            "goals pinned to the present pose: {goals:?}"
        );
    }

    // Stand up: the identity head pose.
    let mut identity = [0.0f64; 16];
    for i in [0, 5, 10, 15] {
        identity[i] = 1.0;
    }
    mix.set_property("head", gst::Array::new(identity));
    mix.set_property("antennas", gst::Array::new([-0.1745f64, 0.1745]));
    std::thread::sleep(Duration::from_millis(300));
    let goals = bus.motors.lock().unwrap().goals();
    let pose = fk(&goals);
    for (i, (a, b)) in pose.iter().zip(identity).enumerate() {
        assert!(
            (a - b).abs() < 5e-3,
            "FK(goals) value {i}: {a} != {b}, goals {goals:?}"
        );
    }
    assert!((goals[7] + 0.1745).abs() < 5e-3 && (goals[8] - 0.1745).abs() < 5e-3);
}

/// mode=disabled cuts torque and stops the goals; set-torque-ids acts on one
/// motor; mode=enabled pins and re-torques.
#[test]
fn mode_drives_torque() {
    init();
    let bus = Bus::start();
    let pipeline = motor_pipeline(&bus.port);
    let motors = pipeline.by_name("motors").unwrap();
    pipeline.set_state(gst::State::Playing).unwrap();
    let answer = |name: &'static str| {
        move |m: &gst::Message| {
            matches!(m.view(), gst::MessageView::Element(e)
                if e.structure().is_some_and(|s| s.name() == name))
        }
    };
    let mode_msg = answer("reachyminisink-mode");
    for id in IDS {
        eventually("torque on", || torque(&bus, id) == 1);
    }

    motors.set_property_from_str("mode", "disabled");
    let msg = wait_for(&pipeline, Duration::from_secs(2), mode_msg);
    let s = msg.structure().unwrap();
    assert_eq!(s.value("mode").unwrap().serialize().unwrap(), "disabled");
    assert!(s.get::<bool>("ok").unwrap());
    assert_eq!(
        motors.property_value("mode").serialize().unwrap(),
        "disabled"
    );
    for id in IDS {
        eventually("torque off", || torque(&bus, id) == 0);
    }
    // No goal writes while disabled: sync writes stop arriving.
    bus.motors.lock().unwrap().seen.clear();
    std::thread::sleep(Duration::from_millis(200));
    assert!(
        !bus.motors.lock().unwrap().seen.contains(&0x83),
        "goals written while disabled"
    );

    motors.emit_by_name::<()>(
        "set-torque-ids",
        &[&vec!["right_antenna".to_string()], &true],
    );
    let msg = wait_for(
        &pipeline,
        Duration::from_secs(2),
        answer("reachyminisink-torque"),
    );
    assert!(msg.structure().unwrap().get::<bool>("ok").unwrap());
    eventually("right antenna torque on", || torque(&bus, 17) == 1);
    assert_eq!(torque(&bus, 18), 0);

    motors.set_property_from_str("mode", "enabled");
    wait_for(&pipeline, Duration::from_secs(2), mode_msg);
    for id in IDS {
        eventually("torque back on", || torque(&bus, id) == 1);
    }
}

/// On a 7.6 V supply every motor's Goal PWM caps it at 6 V (699/885) before
/// it moves; a servo that reboots (Goal PWM back to 100 %) is capped again.
#[test]
fn motor_voltage_is_capped() {
    init();
    let bus = Bus::start();
    let pwm = |id| bus.motors.lock().unwrap().reg_u16(id, GOAL_PWM);
    for id in IDS {
        bus.motors
            .lock()
            .unwrap()
            .set_reg_u16(id, PRESENT_INPUT_VOLTAGE, 76);
    }
    let pipeline = motor_pipeline(&bus.port);
    pipeline.set_state(gst::State::Playing).unwrap();
    for id in IDS {
        eventually("voltage capped", || pwm(id) == 699);
    }

    bus.motors.lock().unwrap().set_reg_u16(12, GOAL_PWM, 885);
    eventually("rebooted servo capped again", || pwm(12) == 699);
}

/// A motor flagging an overload gets a warning naming it; a dead bus is an
/// error after a second.
#[test]
fn reports_faulty_motors_and_a_dead_bus() {
    init();
    let bus = Bus::start();
    let pipeline = motor_pipeline(&bus.port);
    pipeline.set_state(gst::State::Playing).unwrap();

    bus.motors
        .lock()
        .unwrap()
        .set_reg_u8(12, HARDWARE_ERROR_STATUS, 1 << 5);
    let msg = wait_for(&pipeline, Duration::from_secs(3), |m| {
        matches!(m.view(), gst::MessageView::Warning(_)) && message_text(m).contains("stewart_2")
    });
    let text = message_text(&msg);
    assert!(text.contains("Overload Error"), "{text}");

    bus.motors.lock().unwrap().silent = true;
    let started = Instant::now();
    let msg = wait_for(&pipeline, Duration::from_secs(5), |m| {
        matches!(m.view(), gst::MessageView::Error(_))
    });
    let text = message_text(&msg);
    assert!(text.contains("No response"), "{text}");
    assert!(
        started.elapsed() >= Duration::from_millis(900),
        "died too early"
    );
}
