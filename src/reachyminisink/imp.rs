// SPDX-License-Identifier: Apache-2.0

//! Writes joint goals to the motors, synced on the pipeline clock.
//!
//! Start: pin goals to the present positions, then torque on (no snap).
//! Stop: lower each motor's output cap (Goal PWM) from what it needs to hold
//! the head down to zero, torque off, restore the caps, so the head lowers
//! steadily instead of dropping.

use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

use gst::glib;
use gst::prelude::*;
use gst::subclass::prelude::*;
use gst_base::subclass::prelude::*;
use reachy_mini_motor_controller::ReachyMiniMotorController as Controller;

use crate::motorbus::{self, Bus, MotorBus};
use crate::{JOINTS_CAPS, JOINTS_LEN, from_bytes};

static CAT: LazyLock<gst::DebugCategory> = LazyLock::new(|| {
    gst::DebugCategory::new(
        "reachyminisink",
        gst::DebugColorFlags::empty(),
        Some("Reachy Mini motor sink"),
    )
});

// XL330 control table. Goal PWM is in the RAM area, writable with torque on,
// and caps the output voltage in position control too.
const GOAL_PWM: u8 = 100;
const PRESENT_PWM: u8 = 124;
const RELEASE_RATE_HZ: f64 = 50.0;
const DEFAULT_RELEASE_MS: u32 = 5000;

type Error = Box<dyn std::error::Error>;

fn read_u16(c: &mut Controller, id: u8, addr: u8) -> Result<u16, Error> {
    let bytes = c.read_raw_bytes(id, addr, 2)?;
    let bytes: [u8; 2] = bytes
        .get(..2)
        .and_then(|s| s.try_into().ok())
        .ok_or("short register read")?;
    Ok(u16::from_le_bytes(bytes))
}

fn max_travel_deg(from: &[f64; 9], to: &[f64; 9]) -> f64 {
    from.iter()
        .zip(to)
        .map(|(a, b)| (a - b).abs().to_degrees())
        .fold(0.0, f64::max)
}

struct Settings {
    serial_port: Option<String>,
    release_ms: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            serial_port: None,
            release_ms: DEFAULT_RELEASE_MS,
        }
    }
}

#[derive(Default)]
enum State {
    #[default]
    Stopped,
    Started {
        bus: Arc<Bus>,
    },
}

#[derive(Default)]
pub struct Sink {
    settings: Mutex<Settings>,
    state: Mutex<State>,
    /// The bus from the pipeline's context, shared with reachyminisrc.
    bus: Mutex<Option<MotorBus>>,
}

impl Sink {
    /// Softens the motors until the head rests, then cuts torque.
    ///
    /// A P-gain ramp can't do this: the head sags as 1/P and P is a small
    /// integer near the end, so it drops in steps. Capping the output instead
    /// (885 levels) lets gravity win gradually, and the capped motor's
    /// back-EMF brakes the descent. Each cap starts at the PWM the motor uses
    /// to hold the head now, so the head moves from the first step.
    fn release(&self, c: &mut Controller, duration: Duration) -> Result<(), Error> {
        // (id, Goal PWM to restore, holding PWM to start the ramp from)
        let mut caps = Vec::new();
        for id in c.get_motor_name_id().into_values() {
            let goal = read_u16(c, id, GOAL_PWM)?;
            let holding = (read_u16(c, id, PRESENT_PWM)? as i16).unsigned_abs();
            caps.push((id, goal, holding.min(goal)));
        }
        caps.sort();
        gst::debug!(
            CAT,
            imp = self,
            "Release caps (id, goal PWM, holding PWM) {:?}",
            caps
        );

        let start = c.read_all_positions()?;
        let (mut at_90, mut last) = (start, start);
        let steps = (duration.as_secs_f64() * RELEASE_RATE_HZ).ceil().max(1.0) as u32;
        let t0 = Instant::now();
        for k in 1..=steps {
            let x = f64::from(k) / f64::from(steps);
            for &(id, _, holding) in &caps {
                let cap = (f64::from(holding) * (1.0 - x)).round() as u16;
                c.write_raw_bytes(id, GOAL_PWM, &cap.to_le_bytes())?;
            }
            // Positions are for the log only: a missed read must not stop the release.
            if let Ok(p) = c.read_all_positions() {
                last = p;
                gst::debug!(
                    CAT,
                    imp = self,
                    "Release t={:.3} s cap x{:.2} joints {:?}",
                    t0.elapsed().as_secs_f64(),
                    1.0 - x,
                    p
                );
            }
            if k * 10 <= steps * 9 {
                at_90 = last;
            }
            // Deadline-based so bus time doesn't stretch the ramp.
            if let Some(wait) = (t0 + duration * k / steps).checked_duration_since(Instant::now()) {
                std::thread::sleep(wait);
            }
        }
        c.disable_torque()?;
        for &(id, goal, _) in &caps {
            c.write_raw_bytes(id, GOAL_PWM, &goal.to_le_bytes())?;
        }
        // A steady release moves about a tenth of the way in its last tenth.
        gst::info!(
            CAT,
            imp = self,
            "Released: max joint travel {:.1} deg, {:.1} deg of it in the last 10%",
            max_travel_deg(&start, &last),
            max_travel_deg(&at_90, &last)
        );
        Ok(())
    }
}

#[glib::object_subclass]
impl ObjectSubclass for Sink {
    const NAME: &'static str = "GstReachyMiniSink";
    type Type = super::Sink;
    type ParentType = gst_base::BaseSink;
}

impl ObjectImpl for Sink {
    fn properties() -> &'static [glib::ParamSpec] {
        static PROPERTIES: LazyLock<Vec<glib::ParamSpec>> = LazyLock::new(|| {
            vec![
                glib::ParamSpecString::builder("serial-port")
                    .nick("Serial port")
                    .blurb("Motor bus serial device")
                    .mutable_ready()
                    .build(),
                glib::ParamSpecUInt::builder("release-duration")
                    .nick("Release duration")
                    .blurb("Soft torque release on stop, in ms. 0 keeps torque on.")
                    .default_value(DEFAULT_RELEASE_MS)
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
            "release-duration" => settings.release_ms = value.get().expect("type checked upstream"),
            _ => unimplemented!(),
        }
    }

    fn property(&self, _id: usize, pspec: &glib::ParamSpec) -> glib::Value {
        let settings = self.settings.lock().unwrap();
        match pspec.name() {
            "serial-port" => settings.serial_port.to_value(),
            "release-duration" => settings.release_ms.to_value(),
            _ => unimplemented!(),
        }
    }
}

impl GstObjectImpl for Sink {}

impl ElementImpl for Sink {
    fn metadata() -> Option<&'static gst::subclass::ElementMetadata> {
        static ELEMENT_METADATA: LazyLock<gst::subclass::ElementMetadata> = LazyLock::new(|| {
            gst::subclass::ElementMetadata::new(
                "Reachy Mini motor sink",
                "Sink/Robotics",
                "Writes joint goals to Reachy Mini's motors at their timestamps",
                "Pollen Robotics",
            )
        });

        Some(&*ELEMENT_METADATA)
    }

    fn pad_templates() -> &'static [gst::PadTemplate] {
        static PAD_TEMPLATES: LazyLock<Vec<gst::PadTemplate>> = LazyLock::new(|| {
            let caps = gst::Caps::new_empty_simple(JOINTS_CAPS);
            let sink_pad_template = gst::PadTemplate::new(
                "sink",
                gst::PadDirection::Sink,
                gst::PadPresence::Always,
                &caps,
            )
            .unwrap();

            vec![sink_pad_template]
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

impl BaseSinkImpl for Sink {
    fn start(&self) -> Result<(), gst::ErrorMessage> {
        let mut state = self.state.lock().unwrap();
        if let State::Started { .. } = *state {
            unreachable!("reachyminisink already started");
        }

        let port = self.settings.lock().unwrap().serial_port.clone();
        let port = port.ok_or_else(|| {
            gst::error_msg!(gst::ResourceError::Settings, ["serial-port is not set"])
        })?;
        let failed = |what: &str, err: Error| {
            gst::error_msg!(
                gst::ResourceError::OpenReadWrite,
                ["{} on {}: {}", what, port, err]
            )
        };

        let bus = motorbus::acquire(self.obj().upcast_ref(), &self.bus, &port)?;
        let mut controller = bus.controller.lock().unwrap();
        // Same order as the daemon's enable_motors: no snap on torque on.
        let present = controller
            .read_all_positions()
            .map_err(|e| failed("Can't read positions", e))?;
        controller
            .set_all_goal_positions(present)
            .map_err(|e| failed("Can't write goals", e))?;
        controller
            .enable_torque()
            .map_err(|e| failed("Can't enable torque", e))?;

        drop(controller);
        *state = State::Started { bus };
        gst::info!(CAT, imp = self, "Started, torque on at {:?}", present);

        Ok(())
    }

    fn stop(&self) -> Result<(), gst::ErrorMessage> {
        let mut state = self.state.lock().unwrap();
        let State::Started { bus } = std::mem::take(&mut *state) else {
            return Err(gst::error_msg!(
                gst::ResourceError::Settings,
                ["reachyminisink not started"]
            ));
        };

        let release_ms = self.settings.lock().unwrap().release_ms;
        if release_ms > 0 {
            gst::info!(CAT, imp = self, "Releasing torque over {} ms", release_ms);
            // Holds the bus throughout: positions stop being read meanwhile.
            let mut controller = bus.controller.lock().unwrap();
            if let Err(err) =
                self.release(&mut controller, Duration::from_millis(release_ms.into()))
            {
                gst::warning!(CAT, imp = self, "Soft release failed: {}", err);
            }
        }
        gst::info!(CAT, imp = self, "Stopped");

        Ok(())
    }

    fn render(&self, buffer: &gst::Buffer) -> Result<gst::FlowSuccess, gst::FlowError> {
        let state = self.state.lock().unwrap();
        let State::Started { bus } = &*state else {
            gst::element_imp_error!(self, gst::CoreError::Negotiation, ["Not started yet"]);
            return Err(gst::FlowError::Error);
        };

        let map = buffer.map_readable().map_err(|_| {
            gst::element_imp_error!(self, gst::CoreError::Failed, ["Failed to map buffer"]);
            gst::FlowError::Error
        })?;
        let goals: [f64; JOINTS_LEN] = from_bytes(&map).try_into().map_err(|v: Vec<f64>| {
            gst::element_imp_error!(
                self,
                gst::StreamError::Format,
                [
                    "Joints buffer holds {} values, expected {}",
                    v.len(),
                    JOINTS_LEN
                ]
            );
            gst::FlowError::Error
        })?;

        gst::trace!(CAT, imp = self, "Writing goals {:?}", goals);
        let result = bus.controller.lock().unwrap().set_all_goal_positions(goals);
        result.map_err(|err| {
            gst::element_imp_error!(
                self,
                gst::ResourceError::Write,
                ["Motor write failed: {}", err]
            );
            gst::FlowError::Error
        })?;

        Ok(gst::FlowSuccess::Ok)
    }
}
