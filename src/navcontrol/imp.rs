// SPDX-License-Identifier: Apache-2.0

//! Navette's controller (runtime/controller.py) at the base's rate: the
//! navigator's latest command in, one NAVETTE_BASE_CAPS (v, w) out every
//! tick (20 Hz, the pipeline clock) while `running`.
//!
//! `running` is START / STOP: nothing goes out before START. While running,
//! each tick sends the latest command, capped to v-max / w-max keeping its
//! arc (cap_speed), zeros until the first one. The watchdog halts (running
//! back to false, one zero command, a `navcontrol-halt` element message with
//! the reason) when the latest command is older than `stale` (or none came
//! for `stale` after START), or when exploration finished. STOP also sends
//! one zero command.
//!
//! The navigator's `running` and `stale` mirror these: whoever STARTs and
//! STOPs sets both elements, and clears the navigator's on a halt (`running`
//! notifies).
//!
//! Shortcut: the base's own state (STARTING, FAULT) and the status page's
//! dead-man are not watched yet: they come with a base element and the
//! daemon's API.

use std::sync::{LazyLock, Mutex};

use gst::glib;
use gst::prelude::*;
use gst::subclass::prelude::*;
use navette_core::navigator::NavOut;

use crate::navette::{cap_speed, command_from_bytes};
use crate::ticker::{self, Tick, Ticker};
use crate::{NAVETTE_BASE_CAPS, NAVETTE_COMMAND_CAPS};

static CAT: LazyLock<gst::DebugCategory> = LazyLock::new(|| {
    gst::DebugCategory::new(
        "navcontrol",
        gst::DebugColorFlags::empty(),
        Some("Navette controller: START/STOP, watchdog, base commands"),
    )
});

/// The base's command rate (controller.cmd_hz): its dead-man is 0.5 s.
const TICK: gst::ClockTime = gst::ClockTime::from_mseconds(50);

/// robots/reachy_poussah.toml: controller.v_max, w_max, perception.stale_s.
const V_MAX: f64 = 0.15;
const W_MAX: f64 = 0.5;
const STALE: f64 = 0.9;

#[derive(Clone, Copy)]
struct Settings {
    v_max: f64,
    w_max: f64,
    stale: f64,
}

#[derive(Default)]
struct State {
    running: bool,
    /// The latest command and its time (s, running time).
    latest: Option<(NavOut, f64)>,
    /// When the current run started (s): the stale reference before the first command.
    started: Option<f64>,
    /// A zero command is owed (STOP, halt).
    send_zero: bool,
    /// The commands ended (EOS): a last zero if it was driving, then EOS.
    eos: bool,
}

pub struct NavControl {
    sinkpad: gst::Pad,
    srcpad: gst::Pad,
    settings: Mutex<Settings>,
    state: Mutex<State>,
    ticker: Ticker,
}

impl NavControl {
    fn sink_chain(&self, buffer: gst::Buffer) -> Result<gst::FlowSuccess, gst::FlowError> {
        let map = buffer.map_readable().map_err(|_| gst::FlowError::Error)?;
        let Some(out) = command_from_bytes(&map) else {
            gst::element_imp_error!(
                self,
                gst::StreamError::Format,
                ["Not a Navette command: {} bytes", map.len()]
            );
            return Err(gst::FlowError::Error);
        };
        let Some(pts) = buffer.pts() else {
            // No capture time: its age can't be watched, so it can't drive.
            gst::warning!(CAT, imp = self, "Command without a timestamp, dropped");
            return Ok(gst::FlowSuccess::Ok);
        };
        self.state.lock().unwrap().latest = Some((out, secs(pts)));
        Ok(gst::FlowSuccess::Ok)
    }

    fn set_running(&self, running: bool) {
        let mut state = self.state.lock().unwrap();
        if running && !state.running {
            state.started = None; // set at the next tick, on the pipeline clock
        }
        if !running && state.running {
            state.send_zero = true;
        }
        state.running = running;
        gst::info!(
            CAT,
            imp = self,
            "{}",
            if running { "START" } else { "STOP" }
        );
    }

    /// One tick at `now`: what goes to the base.
    fn tick_at(&self, now: gst::ClockTime) -> Tick {
        let settings = *self.settings.lock().unwrap();
        let now = secs(now);
        let mut state = self.state.lock().unwrap();
        if state.eos {
            let owed = std::mem::take(&mut state.running) | std::mem::take(&mut state.send_zero);
            return if owed {
                Tick::Push(vec![0.0, 0.0])
            } else {
                Tick::Eos
            };
        }
        if !state.running {
            return if std::mem::take(&mut state.send_zero) {
                Tick::Push(vec![0.0, 0.0])
            } else {
                // Silent before START, but sinks downstream may preroll.
                Tick::Gap
            };
        }
        let started = *state.started.get_or_insert(now);
        // Navette's: the latest command's age, even one from before START (a
        // stale one halts at once), else the run's.
        let age = now - state.latest.map_or(started, |(_, t)| t);
        let halt = match state.latest {
            _ if age > settings.stale => {
                Some(format!("no navigator output for {} s", settings.stale))
            }
            Some((out, _)) if out.finished => Some("exploration finished".to_string()),
            _ => None,
        };
        if let Some(reason) = halt {
            state.running = false;
            drop(state);
            gst::warning!(CAT, imp = self, "Halt: {reason}");
            let obj = self.obj();
            let s = gst::Structure::builder("navcontrol-halt")
                .field("reason", &reason)
                .build();
            let _ = obj.post_message(gst::message::Element::builder(s).src(&*obj).build());
            obj.notify("running");
            return Tick::Push(vec![0.0, 0.0]);
        }
        let (v, w) = state.latest.map_or((0.0, 0.0), |(out, _)| {
            cap_speed(out.v, out.w, settings.v_max, settings.w_max)
        });
        Tick::Push(vec![v, w])
    }

    fn tick(&self) {
        self.ticker
            .run(self.obj().upcast_ref(), &self.srcpad, |now| {
                self.tick_at(now)
            });
    }
}

fn secs(t: gst::ClockTime) -> f64 {
    t.nseconds() as f64 * 1e-9
}

#[glib::object_subclass]
impl ObjectSubclass for NavControl {
    const NAME: &'static str = "GstNavControl";
    type Type = super::NavControl;
    type ParentType = gst::Element;

    fn with_class(klass: &Self::Class) -> Self {
        let sinkpad = gst::Pad::builder_from_template(&klass.pad_template("sink").unwrap())
            .chain_function(|_, parent, buffer| {
                NavControl::catch_panic_pad_function(
                    parent,
                    || Err(gst::FlowError::Error),
                    |c| c.sink_chain(buffer),
                )
            })
            // The src stream is the ticker's own: only EOS crosses, at the next tick.
            .event_function(|_, parent, event| {
                NavControl::catch_panic_pad_function(
                    parent,
                    || false,
                    |c| {
                        if let gst::EventView::Eos(_) = event.view() {
                            c.state.lock().unwrap().eos = true;
                        }
                        true
                    },
                )
            })
            .build();
        let srcpad = gst::Pad::builder_from_template(&klass.pad_template("src").unwrap())
            .activatemode_function(|pad, parent, mode, active| {
                NavControl::catch_panic_pad_function(
                    parent,
                    || Err(gst::loggable_error!(CAT, "Panic activating src pad")),
                    |c| {
                        let imp = c.ref_counted();
                        c.ticker.activate(pad, mode, active, move || imp.tick())
                    },
                )
            })
            .query_function(|pad, parent, query| {
                NavControl::catch_panic_pad_function(
                    parent,
                    || false,
                    |c| ticker::query(pad, c.obj().upcast_ref(), query),
                )
            })
            .build();
        Self {
            sinkpad,
            srcpad,
            settings: Mutex::new(Settings {
                v_max: V_MAX,
                w_max: W_MAX,
                stale: STALE,
            }),
            state: Mutex::default(),
            ticker: Ticker::with_caps(TICK, NAVETTE_BASE_CAPS),
        }
    }
}

impl ObjectImpl for NavControl {
    fn properties() -> &'static [glib::ParamSpec] {
        static PROPERTIES: LazyLock<Vec<glib::ParamSpec>> = LazyLock::new(|| {
            let double = |name: &str, blurb: &str, default: f64| {
                glib::ParamSpecDouble::builder(name)
                    .blurb(blurb)
                    .minimum(0.0)
                    .default_value(default)
                    .mutable_playing()
                    .build()
            };
            vec![
                glib::ParamSpecBoolean::builder("running")
                    .blurb("START (true) / STOP (false); the watchdog sets it back to false when it halts")
                    .default_value(false)
                    .mutable_playing()
                    .explicit_notify()
                    .build(),
                double("v-max", "Speed cap sent to the base (m/s), the arc kept", V_MAX),
                double("w-max", "Yaw rate cap sent to the base (rad/s), the arc kept", W_MAX),
                double(
                    "stale",
                    "Halt when the latest command's frame is older than this (s); the navigator's stale must equal it",
                    STALE,
                ),
            ]
        });
        PROPERTIES.as_ref()
    }

    fn set_property(&self, _id: usize, value: &glib::Value, pspec: &glib::ParamSpec) {
        let v = || value.get::<f64>().expect("type checked upstream");
        match pspec.name() {
            "running" => self.set_running(value.get().expect("type checked upstream")),
            "v-max" => self.settings.lock().unwrap().v_max = v(),
            "w-max" => self.settings.lock().unwrap().w_max = v(),
            "stale" => self.settings.lock().unwrap().stale = v(),
            _ => unimplemented!(),
        }
    }

    fn property(&self, _id: usize, pspec: &glib::ParamSpec) -> glib::Value {
        let s = *self.settings.lock().unwrap();
        match pspec.name() {
            "running" => self.state.lock().unwrap().running.to_value(),
            "v-max" => s.v_max.to_value(),
            "w-max" => s.w_max.to_value(),
            "stale" => s.stale.to_value(),
            _ => unimplemented!(),
        }
    }

    fn constructed(&self) {
        self.parent_constructed();
        let obj = self.obj();
        obj.add_pad(&self.sinkpad).unwrap();
        obj.add_pad(&self.srcpad).unwrap();
    }
}

impl GstObjectImpl for NavControl {}

impl ElementImpl for NavControl {
    fn metadata() -> Option<&'static gst::subclass::ElementMetadata> {
        static META: LazyLock<gst::subclass::ElementMetadata> = LazyLock::new(|| {
            gst::subclass::ElementMetadata::new(
                "Navette controller",
                "Filter/Robotics",
                "START/STOP, stale-perception watchdog and speed cap; base commands at 20 Hz",
                "Pollen Robotics",
            )
        });
        Some(&*META)
    }

    fn pad_templates() -> &'static [gst::PadTemplate] {
        static TEMPLATES: LazyLock<Vec<gst::PadTemplate>> = LazyLock::new(|| {
            let template = |name: &str, dir, caps: &str| {
                gst::PadTemplate::new(
                    name,
                    dir,
                    gst::PadPresence::Always,
                    &gst::Caps::new_empty_simple(caps),
                )
                .unwrap()
            };
            vec![
                template("sink", gst::PadDirection::Sink, NAVETTE_COMMAND_CAPS),
                template("src", gst::PadDirection::Src, NAVETTE_BASE_CAPS),
            ]
        });
        TEMPLATES.as_ref()
    }

    fn change_state(
        &self,
        transition: gst::StateChange,
    ) -> Result<gst::StateChangeSuccess, gst::StateChangeError> {
        match transition {
            // A new run starts stopped: nothing drives before START.
            gst::StateChange::ReadyToPaused => *self.state.lock().unwrap() = State::default(),
            // Don't leave the task blocked on a tick that PAUSED will never reach.
            gst::StateChange::PlayingToPaused => self.ticker.unschedule(false),
            _ => (),
        }
        let success = self.parent_change_state(transition)?;
        Ok(ticker::no_preroll(transition, success))
    }
}
