// SPDX-License-Identifier: Apache-2.0

//! Writes joint goals to the motors, synced on the pipeline clock.
//!
//! Start: pin goals to the present positions, then torque on (no snap).
//! Stop: ramp the position P gains to zero, torque off, restore the gains,
//! so the head sinks instead of dropping.

use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use gst::glib;
use gst::prelude::*;
use gst::subclass::prelude::*;
use gst_base::subclass::prelude::*;
use reachy_mini_motor_controller::ReachyMiniMotorController as Controller;

use crate::{JOINTS_CAPS, JOINTS_LEN, from_bytes};

static CAT: LazyLock<gst::DebugCategory> = LazyLock::new(|| {
    gst::DebugCategory::new(
        "reachyminisink",
        gst::DebugColorFlags::empty(),
        Some("Reachy Mini motor sink"),
    )
});

// XL330 control table, RAM area: writable with torque on.
const POSITION_P_GAIN: u8 = 84;
const RELEASE_RATE_HZ: f64 = 50.0;
const DEFAULT_RELEASE_MS: u32 = 2000;

type Error = Box<dyn std::error::Error>;

fn release(c: &mut Controller, duration: Duration) -> Result<(), Error> {
    let mut gains = Vec::new();
    for id in c.get_motor_name_id().into_values() {
        let bytes = c.read_raw_bytes(id, POSITION_P_GAIN, 2)?;
        let bytes: [u8; 2] = bytes
            .get(..2)
            .and_then(|s| s.try_into().ok())
            .ok_or("short P gain read")?;
        gains.push((id, u16::from_le_bytes(bytes)));
    }
    let steps = (duration.as_secs_f64() * RELEASE_RATE_HZ).ceil().max(1.0) as u32;
    let t0 = Instant::now();
    for k in 1..=steps {
        let scale = 1.0 - f64::from(k) / f64::from(steps);
        for &(id, gain) in &gains {
            let g = (f64::from(gain) * scale).round() as u16;
            c.write_raw_bytes(id, POSITION_P_GAIN, &g.to_le_bytes())?;
        }
        // Deadline-based so bus time doesn't stretch the ramp.
        if let Some(wait) = (t0 + duration * k / steps).checked_duration_since(Instant::now()) {
            std::thread::sleep(wait);
        }
    }
    c.disable_torque()?;
    for &(id, gain) in &gains {
        c.write_raw_bytes(id, POSITION_P_GAIN, &gain.to_le_bytes())?;
    }
    Ok(())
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
        controller: Controller,
    },
}

#[derive(Default)]
pub struct Sink {
    settings: Mutex<Settings>,
    state: Mutex<State>,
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

        let mut controller = Controller::new(&port).map_err(|e| failed("Can't open", e))?;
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

        *state = State::Started { controller };
        gst::info!(CAT, imp = self, "Started, torque on at {:?}", present);

        Ok(())
    }

    fn stop(&self) -> Result<(), gst::ErrorMessage> {
        let mut state = self.state.lock().unwrap();
        let State::Started { mut controller } = std::mem::take(&mut *state) else {
            return Err(gst::error_msg!(
                gst::ResourceError::Settings,
                ["reachyminisink not started"]
            ));
        };

        let release_ms = self.settings.lock().unwrap().release_ms;
        if release_ms > 0 {
            gst::info!(CAT, imp = self, "Releasing torque over {} ms", release_ms);
            if let Err(err) = release(&mut controller, Duration::from_millis(release_ms.into())) {
                gst::warning!(CAT, imp = self, "Soft release failed: {}", err);
            }
        }
        gst::info!(CAT, imp = self, "Stopped");

        Ok(())
    }

    fn render(&self, buffer: &gst::Buffer) -> Result<gst::FlowSuccess, gst::FlowError> {
        let mut state = self.state.lock().unwrap();
        let State::Started { controller } = &mut *state else {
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
        controller.set_all_goal_positions(goals).map_err(|err| {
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
