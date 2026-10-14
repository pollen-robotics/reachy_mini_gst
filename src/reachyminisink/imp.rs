// SPDX-License-Identifier: Apache-2.0

//! Writes joint goals to the motors, synced on the pipeline clock.
//!
//! `mode` is the daemon's motor control mode: `enabled` pins the goals to the
//! present positions and turns torque on (RobotBackend.enable_motors, so the
//! head doesn't snap), `disabled` turns torque off and stops writing goals.
//! Mode changes and per-motor torque changes (`set-torque-ids`) are queued by
//! the setter and applied in `render()`, so all bus IO stays on the sink's
//! thread; each one is reported with a `reachyminisink-mode` message.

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

// RobotBackend: more than a second without a successful bus access is fatal.
const DEAD_TIMEOUT: Duration = Duration::from_secs(1);

type Error = Box<dyn std::error::Error>;

/// io.protocol.MotorControlMode, minus gravity compensation (Placo only).
#[derive(Debug, Eq, PartialEq, Hash, Clone, Copy, glib::Enum)]
#[repr(u32)]
#[enum_type(name = "GstReachyMotorMode")]
pub enum Mode {
    #[enum_value(name = "Torque on, goals written", nick = "enabled")]
    Enabled,
    #[enum_value(name = "Torque off, goals ignored", nick = "disabled")]
    Disabled,
}

impl Mode {
    fn nick(self) -> &'static str {
        match self {
            Mode::Enabled => "enabled",
            Mode::Disabled => "disabled",
        }
    }
}

struct Settings {
    serial_port: Option<String>,
    /// Mode asked for; applied in render().
    mode: Mode,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            serial_port: None,
            mode: Mode::Enabled,
        }
    }
}

/// Bus operations queued for the streaming thread.
enum Op {
    Mode(Mode),
    Torque { names: Vec<String>, on: bool },
}

#[derive(Default)]
enum State {
    #[default]
    Stopped,
    Started {
        bus: Arc<Bus>,
        /// Mode in effect on the motors.
        applied: Mode,
        pending: Vec<Op>,
        last_ok: Instant,
    },
}

#[derive(Default)]
pub struct Sink {
    settings: Mutex<Settings>,
    state: Mutex<State>,
    /// The bus from the pipeline's context, shared with reachyminisrc.
    bus: Mutex<Option<MotorBus>>,
}

/// enable_motors: goals := present positions, then torque on.
fn enable(c: &mut Controller) -> Result<(), Error> {
    let present = c.read_all_positions()?;
    c.set_all_goal_positions(present)?;
    c.enable_torque()
}

impl Sink {
    fn queue(&self, op: Op) {
        if let State::Started { pending, .. } = &mut *self.state.lock().unwrap() {
            pending.push(op);
        }
    }

    fn report(&self, what: &str, result: &Result<(), Error>) {
        let mut s = gst::Structure::builder("reachyminisink-mode")
            .field("mode", what)
            .field("ok", result.is_ok());
        if let Err(e) = result {
            gst::warning!(CAT, imp = self, "{} failed: {}", what, e);
            s = s.field("error", e.to_string());
        } else {
            gst::info!(CAT, imp = self, "Motors: {}", what);
        }
        let _ = self.obj().post_message(
            gst::message::Element::builder(s.build())
                .src(&*self.obj())
                .build(),
        );
    }

    /// Runs one queued op on the bus; Ok(mode) is the mode now in effect.
    fn apply(&self, c: &mut Controller, op: Op, applied: Mode) -> Mode {
        match op {
            Op::Mode(mode) => {
                let result = match mode {
                    Mode::Enabled => enable(c),
                    Mode::Disabled => c.disable_torque(),
                };
                let ok = result.is_ok();
                self.report(mode.nick(), &result);
                if ok { mode } else { applied }
            }
            Op::Torque { names, on } => {
                let ids_by_name = c.get_motor_name_id();
                let result = names
                    .iter()
                    .map(|n| {
                        ids_by_name
                            .get(n)
                            .copied()
                            .ok_or_else(|| format!("unknown motor {n}").into())
                    })
                    .collect::<Result<Vec<u8>, Error>>()
                    .and_then(|ids| {
                        if on {
                            c.enable_torque_on_ids(&ids)
                        } else {
                            c.disable_torque_on_ids(&ids)
                        }
                    });
                self.report(
                    &format!(
                        "torque {} on {}",
                        if on { "on" } else { "off" },
                        names.join(",")
                    ),
                    &result,
                );
                applied
            }
        }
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
                glib::ParamSpecEnum::builder_with_default("mode", Mode::Enabled)
                    .nick("Motor control mode")
                    .blurb("enabled: goals pinned to the present pose, torque on; disabled: torque off, goals ignored. Applied on the next buffer, reported by a reachyminisink-mode message")
                    .mutable_playing()
                    .build(),
            ]
        });

        PROPERTIES.as_ref()
    }

    fn signals() -> &'static [glib::subclass::Signal] {
        static SIGNALS: LazyLock<Vec<glib::subclass::Signal>> = LazyLock::new(|| {
            vec![
                // set_torque with motor names (body_rotation, stewart_1..6, right_antenna, left_antenna).
                glib::subclass::Signal::builder("set-torque-ids")
                    .param_types([Vec::<String>::static_type(), bool::static_type()])
                    .action()
                    .class_handler(|args| {
                        let sink = args[0].get::<super::Sink>().unwrap();
                        let names = args[1].get::<Vec<String>>().unwrap();
                        let on = args[2].get::<bool>().unwrap();
                        sink.imp().queue(Op::Torque { names, on });
                        None
                    })
                    .build(),
            ]
        });
        SIGNALS.as_ref()
    }

    fn set_property(&self, _id: usize, value: &glib::Value, pspec: &glib::ParamSpec) {
        let mut settings = self.settings.lock().unwrap();
        match pspec.name() {
            "serial-port" => settings.serial_port = value.get().expect("type checked upstream"),
            "mode" => {
                let mode = value.get().expect("type checked upstream");
                settings.mode = mode;
                drop(settings);
                self.queue(Op::Mode(mode));
            }
            _ => unimplemented!(),
        }
    }

    fn property(&self, _id: usize, pspec: &glib::ParamSpec) -> glib::Value {
        match pspec.name() {
            "serial-port" => self.settings.lock().unwrap().serial_port.to_value(),
            // The mode in effect, not the one asked for.
            "mode" => match &*self.state.lock().unwrap() {
                State::Started { applied, .. } => applied.to_value(),
                State::Stopped => self.settings.lock().unwrap().mode.to_value(),
            },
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

        let (port, mode) = {
            let s = self.settings.lock().unwrap();
            (s.serial_port.clone(), s.mode)
        };
        let port = port.ok_or_else(|| {
            gst::error_msg!(gst::ResourceError::Settings, ["serial-port is not set"])
        })?;
        let bus = motorbus::acquire(self.obj().upcast_ref(), &self.bus, &port)?;
        // The initial mode is applied right away, as the daemon's startup does.
        let result = {
            let mut c = bus.controller.lock().unwrap();
            match mode {
                Mode::Enabled => enable(&mut c),
                Mode::Disabled => Ok(()),
            }
        };
        result.map_err(|e| {
            gst::error_msg!(
                gst::ResourceError::OpenReadWrite,
                ["Can't enable the motors on {}: {}", port, e]
            )
        })?;
        *state = State::Started {
            bus,
            applied: mode,
            pending: Vec::new(),
            last_ok: Instant::now(),
        };
        gst::info!(CAT, imp = self, "Started, motors {}", mode.nick());
        Ok(())
    }

    fn stop(&self) -> Result<(), gst::ErrorMessage> {
        // Torque is left as it is: lowering the head is the application's
        // job (goto_sleep). A mode set after the last buffer (torque off once
        // a move ended) still applies here.
        if let State::Started {
            bus,
            pending,
            applied,
            ..
        } = &mut *self.state.lock().unwrap()
        {
            let mut c = bus.controller.lock().unwrap();
            for op in pending.drain(..) {
                *applied = self.apply(&mut c, op, *applied);
            }
        }
        *self.state.lock().unwrap() = State::Stopped;
        gst::info!(CAT, imp = self, "Stopped");
        Ok(())
    }

    fn render(&self, buffer: &gst::Buffer) -> Result<gst::FlowSuccess, gst::FlowError> {
        let mut state = self.state.lock().unwrap();
        let State::Started {
            bus,
            applied,
            pending,
            last_ok,
        } = &mut *state
        else {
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

        let mut c = bus.controller.lock().unwrap();
        for op in pending.drain(..) {
            *applied = self.apply(&mut c, op, *applied);
        }
        if *applied == Mode::Disabled {
            // RobotBackend._update writes nothing with torque off.
            return Ok(gst::FlowSuccess::Ok);
        }
        gst::trace!(CAT, imp = self, "Writing goals {:?}", goals);
        match c.set_all_goal_positions(goals) {
            Ok(()) => *last_ok = Instant::now(),
            Err(err) if last_ok.elapsed() < DEAD_TIMEOUT => {
                gst::warning!(CAT, imp = self, "Motor write failed: {}", err);
            }
            Err(err) => {
                gst::element_imp_error!(
                    self,
                    gst::ResourceError::Write,
                    [
                        "No response from the robot's motors for the last second: {}",
                        err
                    ]
                );
                return Err(gst::FlowError::Error);
            }
        }
        Ok(gst::FlowSuccess::Ok)
    }
}
