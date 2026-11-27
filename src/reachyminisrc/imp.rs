// SPDX-License-Identifier: Apache-2.0

//! Reads the motors' present positions at a fixed rate, on the pipeline clock.
//!
//! Live source: each buffer is stamped with the running time of its read
//! (the middle of the bus transaction), and leaves once the read is over:
//! that delay is the latency it reports, at least READ_LATENCY, raised (with
//! a LATENCY message) if a read ever takes longer.
//!
//! RobotBackend's housekeeping rides along: a second without a successful
//! read is a fatal error, a `reachyminisrc-stats` message every second
//! carries the loop stats, and the hardware error register of one motor is
//! read every fifth tick (bits 0/2/4/5, the input voltage one dropped when
//! the voltage is fine), posting a warning per faulty motor. The 6 V cap
//! (Goal PWM, set when the bus opens) is written again every second: a servo
//! that reboots is back at full voltage. Shares the serial connection with a
//! reachyminisink on the same port through the pipeline's context; alone, it
//! opens the port itself and only reads, torque is left as it is.

use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

use gst::glib;
use gst::prelude::*;
use gst::subclass::prelude::*;
use gst_base::prelude::*;
use gst_base::subclass::base_src::CreateSuccess;
use gst_base::subclass::prelude::*;

use reachy_mini_motor_controller::ReachyMiniMotorController as Controller;

use crate::motorbus::{self, Bus, MotorBus};
use crate::{JOINTS_CAPS, to_bytes};

static CAT: LazyLock<gst::DebugCategory> = LazyLock::new(|| {
    gst::DebugCategory::new(
        "reachyminisrc",
        gst::DebugColorFlags::empty(),
        Some("Reachy Mini motor positions"),
    )
});

const DEFAULT_RATE: u32 = 50;
// From a buffer's PTS to its push: half a sync read of the 9 motors, about
// 1 ms on the robot; 2 ms is an upper bound.
const READ_LATENCY: gst::ClockTime = gst::ClockTime::from_mseconds(2);
// RobotBackend: more than a second without a read is fatal; stats every second.
const DEAD_TIMEOUT: Duration = Duration::from_secs(1);
const STATS_PERIOD: Duration = Duration::from_secs(1);
const CAP_PERIOD: Duration = Duration::from_secs(1);
// One motor's error register per this many ticks: all nine in about a second.
const HW_CHECK_EVERY: u64 = 5;
const HW_ERROR_STATUS: u8 = 70;
const PRESENT_INPUT_VOLTAGE: u8 = 144;
const MAX_VOLTAGE: f64 = 7.8;

/// XL330 hardware error status bits RobotBackend.read_hardware_errors decodes.
fn decode_hardware_error(byte: u8) -> Vec<&'static str> {
    [
        (0, "Input Voltage Error"),
        (2, "Overheating Error"),
        (4, "Electrical Shock Error"),
        (5, "Overload Error"),
    ]
    .into_iter()
    .filter(|(bit, _)| byte & (1 << bit) != 0)
    .map(|(_, name)| name)
    .collect()
}

/// read_hardware_errors for one motor: its errors, minus a voltage error
/// when the voltage is in fact fine.
fn hardware_errors(
    c: &mut Controller,
    id: u8,
) -> Result<Vec<&'static str>, Box<dyn std::error::Error>> {
    let byte = *c
        .read_raw_bytes(id, HW_ERROR_STATUS, 1)?
        .first()
        .ok_or("short read")?;
    let mut errors = decode_hardware_error(byte);
    if errors.contains(&"Input Voltage Error") {
        let v = c.read_raw_bytes(id, PRESENT_INPUT_VOLTAGE, 2)?;
        let raw = i16::from_le_bytes(
            v.get(..2)
                .and_then(|b| b.try_into().ok())
                .ok_or("short read")?,
        );
        if f64::from(raw) / 10.0 <= MAX_VOLTAGE {
            errors.retain(|e| *e != "Input Voltage Error");
        }
    }
    Ok(errors)
}

#[derive(Debug, Clone)]
struct Settings {
    serial_port: Option<String>,
    rate: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            serial_port: None,
            rate: DEFAULT_RATE,
        }
    }
}

struct State {
    bus: Arc<Bus>,
    period: gst::ClockTime,
    next: u64,
    last_ok: Instant,
    /// Read times since the last stats message, and errors counted meanwhile.
    reads: Vec<Instant>,
    nb_error: u32,
    stats_at: Instant,
    /// (name, id) of every motor, and which one the next check reads.
    motors: Vec<(String, u8)>,
    hw_next: usize,
    capped_at: Instant,
}

#[derive(Default)]
struct ClockWait {
    clock_id: Option<gst::SingleShotClockId>,
    flushing: bool,
}

#[derive(Default)]
pub struct Src {
    settings: Mutex<Settings>,
    state: Mutex<Option<State>>,
    /// The bus from the pipeline's context, shared with reachyminisink.
    bus: Mutex<Option<MotorBus>>,
    clock_wait: Mutex<ClockWait>,
    /// Longest PTS-to-push delay seen beyond READ_LATENCY, 0 if none.
    latency: Mutex<gst::ClockTime>,
}

impl Src {
    fn latency(&self) -> gst::ClockTime {
        (*self.latency.lock().unwrap()).max(READ_LATENCY)
    }
}

impl Src {
    /// Waits until `at` (running time); Err(Flushing) if unlocked meanwhile.
    fn wait_until(&self, at: gst::ClockTime) -> Result<(), gst::FlowError> {
        let obj = self.obj();
        let (Some(clock), Some(base_time)) = (obj.clock(), obj.base_time()) else {
            return Err(gst::FlowError::Flushing);
        };
        let id = clock.new_single_shot_id(base_time + at);
        {
            let mut wait = self.clock_wait.lock().unwrap();
            if wait.flushing {
                return Err(gst::FlowError::Flushing);
            }
            wait.clock_id = Some(id.clone());
        }
        let (result, _jitter) = id.wait();
        self.clock_wait.lock().unwrap().clock_id = None;
        match result {
            Err(gst::ClockError::Unscheduled) => Err(gst::FlowError::Flushing),
            _ => Ok(()),
        }
    }

    fn running_time(&self) -> Option<gst::ClockTime> {
        let obj = self.obj();
        Some(obj.clock()?.time().saturating_sub(obj.base_time()?))
    }

    /// Every HW_CHECK_EVERY ticks, the next motor's hardware errors, if any.
    fn hardware_check(&self, c: &mut Controller) -> Option<(String, Vec<&'static str>)> {
        let (name, id) = {
            let mut state = self.state.lock().unwrap();
            let state = state.as_mut()?;
            if state.next % HW_CHECK_EVERY != 0 || state.motors.is_empty() {
                return None;
            }
            let motor = state.motors[state.hw_next % state.motors.len()].clone();
            state.hw_next += 1;
            motor
        };
        let result = hardware_errors(c, id);
        gst::log!(CAT, imp = self, "Hardware check of {}: {:?}", name, result);
        result.ok().filter(|e| !e.is_empty()).map(|e| (name, e))
    }

    /// Every CAP_PERIOD, the 6 V cap again (control_loop's voltage_cap_interval).
    fn recap(&self, c: &mut Controller) {
        {
            let mut state = self.state.lock().unwrap();
            let Some(state) = state.as_mut() else { return };
            if state.capped_at.elapsed() < CAP_PERIOD {
                return;
            }
            state.capped_at = Instant::now();
        }
        if let Err(e) = c.cap_motor_voltage() {
            gst::warning!(CAT, imp = self, "Failed to cap the motor voltage: {}", e);
        }
    }

    /// RobotBackend's control_loop_stats, as a reachyminisrc-stats message.
    fn post_stats(&self, state: &mut State) {
        let dt: Vec<f64> = state
            .reads
            .windows(2)
            .map(|w| (w[1] - w[0]).as_secs_f64())
            .collect();
        if dt.len() > 1 {
            let mean_frequency = dt.iter().map(|d| 1.0 / d).sum::<f64>() / dt.len() as f64;
            let max_interval = dt.iter().cloned().fold(0.0, f64::max);
            let s = gst::Structure::builder("reachyminisrc-stats")
                .field("mean-frequency", mean_frequency)
                .field("max-interval", max_interval)
                .field("nb-error", state.nb_error)
                .build();
            let _ = self
                .obj()
                .post_message(gst::message::Element::builder(s).src(&*self.obj()).build());
        }
        state.reads.clear();
        state.nb_error = 0;
        state.stats_at = Instant::now();
    }
}

#[glib::object_subclass]
impl ObjectSubclass for Src {
    const NAME: &'static str = "GstReachyMiniSrc";
    type Type = super::Src;
    type ParentType = gst_base::PushSrc;
}

impl ObjectImpl for Src {
    fn properties() -> &'static [glib::ParamSpec] {
        static PROPERTIES: LazyLock<Vec<glib::ParamSpec>> = LazyLock::new(|| {
            vec![
                glib::ParamSpecString::builder("serial-port")
                    .nick("Serial port")
                    .blurb("Motor bus serial device, shared with a reachyminisink on the same port")
                    .mutable_ready()
                    .build(),
                glib::ParamSpecUInt::builder("rate")
                    .nick("Rate")
                    .blurb("Position reads per second")
                    .minimum(1)
                    .maximum(200)
                    .default_value(DEFAULT_RATE)
                    .mutable_ready()
                    .build(),
            ]
        });

        PROPERTIES.as_ref()
    }

    fn set_property(&self, _id: usize, value: &glib::Value, pspec: &glib::ParamSpec) {
        let mut settings = self.settings.lock().unwrap();
        match pspec.name() {
            "serial-port" => settings.serial_port = value.get().expect("type checked upstream"),
            "rate" => settings.rate = value.get().expect("type checked upstream"),
            _ => unimplemented!(),
        }
    }

    fn property(&self, _id: usize, pspec: &glib::ParamSpec) -> glib::Value {
        let settings = self.settings.lock().unwrap();
        match pspec.name() {
            "serial-port" => settings.serial_port.to_value(),
            "rate" => settings.rate.to_value(),
            _ => unimplemented!(),
        }
    }

    fn constructed(&self) {
        self.parent_constructed();
        let obj = self.obj();
        obj.set_live(true);
        obj.set_format(gst::Format::Time);
    }
}

impl GstObjectImpl for Src {}

impl ElementImpl for Src {
    fn metadata() -> Option<&'static gst::subclass::ElementMetadata> {
        static ELEMENT_METADATA: LazyLock<gst::subclass::ElementMetadata> = LazyLock::new(|| {
            gst::subclass::ElementMetadata::new(
                "Reachy Mini motor positions",
                "Source/Robotics",
                "Reads the present joint positions of Reachy Mini's motors",
                "Pollen Robotics",
            )
        });

        Some(&*ELEMENT_METADATA)
    }

    fn pad_templates() -> &'static [gst::PadTemplate] {
        static PAD_TEMPLATES: LazyLock<Vec<gst::PadTemplate>> = LazyLock::new(|| {
            let caps = gst::Caps::new_empty_simple(JOINTS_CAPS);
            vec![
                gst::PadTemplate::new(
                    "src",
                    gst::PadDirection::Src,
                    gst::PadPresence::Always,
                    &caps,
                )
                .unwrap(),
            ]
        });

        PAD_TEMPLATES.as_ref()
    }

    fn set_context(&self, context: &gst::Context) {
        if let Some(bus) = motorbus::from_context(context) {
            *self.bus.lock().unwrap() = Some(bus);
        }
        self.parent_set_context(context)
    }
}

impl BaseSrcImpl for Src {
    fn start(&self) -> Result<(), gst::ErrorMessage> {
        let settings = self.settings.lock().unwrap().clone();
        let port = settings.serial_port.ok_or_else(|| {
            gst::error_msg!(gst::ResourceError::Settings, ["serial-port is not set"])
        })?;
        let bus = motorbus::acquire(self.obj().upcast_ref(), &self.bus, &port)?;
        let mut motors: Vec<(String, u8)> = bus
            .controller
            .lock()
            .unwrap()
            .get_motor_name_id()
            .into_iter()
            .collect();
        motors.sort_by_key(|(_, id)| *id);
        let now = Instant::now();
        *self.state.lock().unwrap() = Some(State {
            bus,
            period: gst::ClockTime::SECOND / u64::from(settings.rate),
            next: 0,
            last_ok: now,
            reads: Vec::new(),
            nb_error: 0,
            stats_at: now,
            motors,
            hw_next: 0,
            capped_at: now,
        });
        *self.latency.lock().unwrap() = gst::ClockTime::ZERO;
        gst::info!(CAT, imp = self, "Started at {} Hz", settings.rate);
        Ok(())
    }

    fn stop(&self) -> Result<(), gst::ErrorMessage> {
        *self.state.lock().unwrap() = None;
        gst::info!(CAT, imp = self, "Stopped");
        Ok(())
    }

    fn query(&self, query: &mut gst::QueryRef) -> bool {
        match query.view_mut() {
            // Buffers wait for nothing once read: no maximum.
            gst::QueryViewMut::Latency(q) => {
                q.set(true, self.latency(), gst::ClockTime::NONE);
                true
            }
            _ => BaseSrcImplExt::parent_query(self, query),
        }
    }

    fn unlock(&self) -> Result<(), gst::ErrorMessage> {
        let mut wait = self.clock_wait.lock().unwrap();
        wait.flushing = true;
        if let Some(id) = wait.clock_id.take() {
            id.unschedule();
        }
        Ok(())
    }

    fn unlock_stop(&self) -> Result<(), gst::ErrorMessage> {
        self.clock_wait.lock().unwrap().flushing = false;
        Ok(())
    }
}

impl PushSrcImpl for Src {
    fn create(
        &self,
        _buffer: Option<&mut gst::BufferRef>,
    ) -> Result<CreateSuccess, gst::FlowError> {
        loop {
            let (bus, period, at) = {
                let state = self.state.lock().unwrap();
                let state = state.as_ref().ok_or(gst::FlowError::Flushing)?;
                (state.bus.clone(), state.period, state.period * state.next)
            };
            self.wait_until(at)?;

            // Timed inside the lock: waiting for the sink's write is not reading.
            let (before, read, after, hw_check) = {
                let mut controller = bus.controller.lock().unwrap();
                let before = self.running_time();
                let read = controller.read_all_positions();
                let after = self.running_time().ok_or(gst::FlowError::Flushing)?;
                // One motor's error register, while the bus is ours.
                let hw_check = self.hardware_check(&mut controller);
                self.recap(&mut controller);
                (before, read, after, hw_check)
            };
            if let Some((name, errors)) = hw_check {
                gst::element_imp_warning!(
                    self,
                    gst::ResourceError::Read,
                    ["Motor '{}' hardware errors: {:?}", name, errors]
                );
            }

            // Like the daemon's loop, a late read is not replayed: resume from now.
            let positions = {
                let mut state = self.state.lock().unwrap();
                let state = state.as_mut().ok_or(gst::FlowError::Flushing)?;
                state.next = state.next.max(after.nseconds() / period.nseconds()) + 1;
                match read {
                    Ok(positions) => {
                        let now = Instant::now();
                        state.last_ok = now;
                        state.reads.push(now);
                        if now - state.stats_at >= STATS_PERIOD {
                            self.post_stats(state);
                        }
                        positions
                    }
                    Err(err) if state.last_ok.elapsed() < DEAD_TIMEOUT => {
                        state.nb_error += 1;
                        gst::warning!(CAT, imp = self, "Position read failed: {}", err);
                        continue;
                    }
                    Err(err) => {
                        gst::element_imp_error!(
                            self,
                            gst::ResourceError::Read,
                            [
                                "No response from the robot's motors for the last second: {}",
                                err
                            ]
                        );
                        return Err(gst::FlowError::Error);
                    }
                }
            };
            let pts = before.map_or(after, |b| b + (after - b) / 2);
            if after - pts > self.latency() {
                *self.latency.lock().unwrap() = after - pts;
                gst::info!(
                    CAT,
                    imp = self,
                    "Read took longer, latency now {}",
                    after - pts
                );
                let _ = self
                    .obj()
                    .post_message(gst::message::Latency::builder().src(&*self.obj()).build());
            }

            let mut buffer = gst::Buffer::from_mut_slice(to_bytes(&positions));
            let buffer_ref = buffer.get_mut().unwrap();
            buffer_ref.set_pts(pts);
            buffer_ref.set_duration(period);
            gst::trace!(CAT, imp = self, "Positions at {}: {:?}", pts, positions);
            return Ok(CreateSuccess::NewBuffer(buffer));
        }
    }
}
