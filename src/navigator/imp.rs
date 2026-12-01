// SPDX-License-Identifier: Apache-2.0

//! One Navette navigation step per scan: navette-core's `Navigator::step`
//! (occupancy grid, behaviour, collision monitor, resume gate), which owns
//! the map, so it is one element. Scans in on `scan` (navscan), the base's
//! odometry on `odometry` (a base source; unlinked: the robot doesn't move),
//! one NAVETTE_COMMAND_CAPS buffer out per scan, stamped like it.
//!
//! The command is what navigation allows, not what the base gets: navcontrol
//! downstream adds START/STOP, the stale-perception watchdog and the speed
//! cap at the base's own rate.
//!
//! `running` mirrors navcontrol's (whoever STARTs and STOPs sets both, and
//! clears it on navcontrol's halt): as Navette's runtime, each START starts
//! a fresh navigator (map, behaviour), and the behaviour's v_prev, the speed
//! sent last step, is 0 while not running. While running it is this
//! element's last v, before navcontrol's cap (the exploration compares it to
//! a 0.05 m/s "moving" threshold, under the cap).
//!
//! `stale` must be navcontrol's: the collision monitor plans stops for
//! perception that old, plus `base-lag` (Navette's latency).
//!
//! Shortcut: the latest odometry is used for each scan, not one interpolated
//! at the scan's capture time (Navette's runtime does the same: one odometry
//! sample per step).

use std::sync::{LazyLock, Mutex};

use gst::glib;
use gst::prelude::*;
use gst::subclass::prelude::*;
use navette_core::collision_monitor::SafetyParams;
use navette_core::navigator::{Behaviour as CoreBehaviour, NavigatorParams};

use super::Behaviour;
use crate::navette::{Odometry, command_to_bytes, scan_from_bytes};
use crate::{NAVETTE_COMMAND_CAPS, NAVETTE_ODOMETRY_CAPS, NAVETTE_SCAN_CAPS};

static CAT: LazyLock<gst::DebugCategory> = LazyLock::new(|| {
    gst::DebugCategory::new(
        "navigator",
        gst::DebugColorFlags::empty(),
        Some("Navette navigation step"),
    )
});

/// The Reachy Mini on the Poussah base (Navette's robots/reachy_poussah.toml):
/// its footprint and stopping model; the latency comes from `stale` and
/// `base-lag` (Settings::safety).
fn robot_safety() -> SafetyParams {
    SafetyParams {
        radius: 0.13,
        margin: 0.05,
        v_max: 0.4,
        decel: 0.64,
        unseen_m: 0.35,
        ..SafetyParams::default()
    }
}

/// perception.stale_s (navcontrol's `stale`) and safety.base_lag_s.
const STALE: f64 = 0.9;
const BASE_LAG: f64 = 0.63;

#[derive(Clone)]
struct Settings {
    behaviour: Behaviour,
    forward_v: f64,
    safety: SafetyParams,
    stale: f64,
    base_lag: f64,
}

impl Settings {
    /// Navette's config.safety_params: the planned latency is the oldest
    /// perception the watchdog lets drive plus the base's lag.
    fn safety(&self) -> SafetyParams {
        SafetyParams {
            latency: self.stale + self.base_lag,
            ..self.safety
        }
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            behaviour: Behaviour::default(),
            forward_v: NavigatorParams::default().forward_v,
            safety: robot_safety(),
            stale: STALE,
            base_lag: BASE_LAG,
        }
    }
}

#[derive(Default)]
struct State {
    /// START (navcontrol's `running`): a fresh navigator at each START.
    running: bool,
    navigator: Option<navette_core::navigator::Navigator>,
    /// The odometry pad is linked: the pose moves with the robot.
    odometry: bool,
    last_odometry: Odometry,
    /// The last step's time (s) and command speed (the behaviour's v_prev).
    last_t: Option<f64>,
    v_prev: f64,
    /// Teleop requests set before the first step (no navigator yet).
    pending_request: Option<(f64, f64, f64)>,
}

pub struct Navigator {
    scanpad: gst::Pad,
    odompad: gst::Pad,
    srcpad: gst::Pad,
    settings: Mutex<Settings>,
    state: Mutex<State>,
}

impl Navigator {
    fn params(&self, odometry: bool) -> NavigatorParams {
        let s = self.settings.lock().unwrap();
        NavigatorParams {
            safety: s.safety(),
            behaviour: match s.behaviour {
                Behaviour::Explore => CoreBehaviour::Explore,
                Behaviour::Forward => CoreBehaviour::Forward,
                Behaviour::Teleop => CoreBehaviour::Teleop,
            },
            odometry,
            forward_v: s.forward_v,
            ..NavigatorParams::default()
        }
    }

    /// The pipeline's running time (s), the scans' clock.
    fn now(&self) -> f64 {
        self.obj()
            .current_running_time()
            .map_or(0.0, |t| t.nseconds() as f64 * 1e-9)
    }

    fn scan_chain(&self, buffer: gst::Buffer) -> Result<gst::FlowSuccess, gst::FlowError> {
        let map = buffer.map_readable().map_err(|_| gst::FlowError::Error)?;
        let Some((camera_height, scan)) = scan_from_bytes(&map) else {
            gst::element_imp_error!(
                self,
                gst::StreamError::Format,
                ["Not a Navette scan: {} bytes", map.len()]
            );
            return Err(gst::FlowError::Error);
        };
        let t = buffer
            .pts()
            .map_or_else(|| self.now(), |p| p.nseconds() as f64 * 1e-9);

        let mut state = self.state.lock().unwrap();
        if state.navigator.is_none() {
            let navigator = navette_core::navigator::Navigator::new(self.params(state.odometry))
                .map_err(|e| {
                    gst::element_imp_error!(self, gst::LibraryError::Settings, ["{}", e.0]);
                    gst::FlowError::Error
                })?;
            state.navigator = Some(navigator);
            if let Some((v, w, t_set)) = state.pending_request.take() {
                state.navigator.as_mut().unwrap().set_request(v, w, t_set);
            }
        }
        // The first step has no predecessor: a frame period at Navette's ~7.5 Hz.
        let dt = state.last_t.map_or(1.0 / 7.5, |last| (t - last).max(0.0));
        let odo = state.last_odometry;
        // Nothing is sent while not running (Navette's ctrl.sent).
        let v_prev = if state.running { state.v_prev } else { 0.0 };
        let out = state.navigator.as_mut().unwrap().step(
            t,
            dt,
            odo.pose,
            &scan,
            camera_height,
            odo.a,
            odo.v,
            odo.w,
            v_prev,
        );
        state.last_t = Some(t);
        state.v_prev = out.v;
        drop(state);
        drop(map);
        gst::log!(CAT, imp = self, "Step at {t:.3} s: {out:?}");

        let mut command = gst::Buffer::from_mut_slice(command_to_bytes(&out));
        {
            let c = command.get_mut().unwrap();
            c.set_pts(buffer.pts());
            c.set_duration(buffer.duration());
        }
        self.srcpad.push(command)
    }

    fn odometry_chain(&self, buffer: gst::Buffer) -> Result<gst::FlowSuccess, gst::FlowError> {
        let map = buffer.map_readable().map_err(|_| gst::FlowError::Error)?;
        let Some(odometry) = Odometry::from_bytes(&map) else {
            gst::element_imp_error!(
                self,
                gst::StreamError::Format,
                ["Not odometry: {} bytes", map.len()]
            );
            return Err(gst::FlowError::Error);
        };
        self.state.lock().unwrap().last_odometry = odometry;
        Ok(gst::FlowSuccess::Ok)
    }

    fn scan_event(&self, pad: &gst::Pad, event: gst::Event) -> bool {
        match event.view() {
            gst::EventView::Caps(_) => {
                self.srcpad
                    .push_event(gst::event::Caps::new(&gst::Caps::new_empty_simple(
                        NAVETTE_COMMAND_CAPS,
                    )))
            }
            _ => gst::Pad::event_default(pad, Some(&*self.obj()), event),
        }
    }

    /// Taken and dropped: the scans drive the output, and the odometry's EOS
    /// ends nothing downstream.
    fn odometry_event(&self, _event: gst::Event) -> bool {
        true
    }

    /// START: a fresh navigator from the next scan, with the settings and the
    /// odometry of then. STOP: v_prev 0.
    fn set_running(&self, running: bool) {
        let mut state = self.state.lock().unwrap();
        if running && !state.running {
            state.navigator = None;
            state.last_t = None;
        }
        state.v_prev = 0.0;
        state.running = running;
    }

    /// Teleop: the operator's request, through the collision monitor at the next steps.
    fn set_request(&self, v: f64, w: f64) {
        let t = self.now();
        let mut state = self.state.lock().unwrap();
        match state.navigator.as_mut() {
            Some(navigator) => navigator.set_request(v, w, t),
            None => state.pending_request = Some((v, w, t)),
        }
    }
}

#[glib::object_subclass]
impl ObjectSubclass for Navigator {
    const NAME: &'static str = "GstNavigator";
    type Type = super::Navigator;
    type ParentType = gst::Element;

    fn with_class(klass: &Self::Class) -> Self {
        let scanpad = gst::Pad::builder_from_template(&klass.pad_template("scan").unwrap())
            .chain_function(|_, parent, buffer| {
                Navigator::catch_panic_pad_function(
                    parent,
                    || Err(gst::FlowError::Error),
                    |n| n.scan_chain(buffer),
                )
            })
            .event_function(|pad, parent, event| {
                Navigator::catch_panic_pad_function(parent, || false, |n| n.scan_event(pad, event))
            })
            .build();
        let odompad = gst::Pad::builder_from_template(&klass.pad_template("odometry").unwrap())
            .chain_function(|_, parent, buffer| {
                Navigator::catch_panic_pad_function(
                    parent,
                    || Err(gst::FlowError::Error),
                    |n| n.odometry_chain(buffer),
                )
            })
            .event_function(|_, parent, event| {
                Navigator::catch_panic_pad_function(parent, || false, |n| n.odometry_event(event))
            })
            .link_function(|_, parent, _| {
                Navigator::catch_panic_pad_function(
                    parent,
                    || Err(gst::PadLinkError::Refused),
                    |n| {
                        n.state.lock().unwrap().odometry = true;
                        Ok(gst::PadLinkSuccess)
                    },
                )
            })
            .build();
        let srcpad = gst::Pad::builder_from_template(&klass.pad_template("src").unwrap()).build();
        Self {
            scanpad,
            odompad,
            srcpad,
            settings: Mutex::default(),
            state: Mutex::default(),
        }
    }
}

impl ObjectImpl for Navigator {
    fn properties() -> &'static [glib::ParamSpec] {
        static PROPERTIES: LazyLock<Vec<glib::ParamSpec>> = LazyLock::new(|| {
            let s = robot_safety();
            let double = |name: &str, blurb: &str, default: f64| {
                glib::ParamSpecDouble::builder(name)
                    .blurb(blurb)
                    .minimum(0.0)
                    .default_value(default)
                    .mutable_ready()
                    .build()
            };
            vec![
                glib::ParamSpecEnum::builder_with_default("behaviour", Behaviour::default())
                    .blurb("What asks for motion")
                    .mutable_ready()
                    .build(),
                double(
                    "forward-v",
                    "The forward behaviour's request (m/s)",
                    NavigatorParams::default().forward_v,
                ),
                double("radius", "Robot footprint radius (m)", s.radius),
                double("margin", "Extra clearance (m)", s.margin),
                double(
                    "v-max",
                    "Highest forward speed the collision monitor allows (m/s)",
                    s.v_max,
                ),
                double("decel", "Braking deceleration (m/s^2)", s.decel),
                double(
                    "stale",
                    "Oldest perception allowed to drive (s): navcontrol's stale, which this must equal",
                    STALE,
                ),
                double(
                    "base-lag",
                    "The base's lag (s); with stale, the collision monitor's planned latency",
                    BASE_LAG,
                ),
                double(
                    "unseen",
                    "Boundary put in the sectors the camera does not see (m)",
                    s.unseen_m,
                ),
                glib::ParamSpecBoolean::builder("running")
                    .blurb("START / STOP, as navcontrol's (also false on its halt): each START starts a fresh navigator; v_prev is 0 while false")
                    .default_value(false)
                    .mutable_playing()
                    .build(),
            ]
        });
        PROPERTIES.as_ref()
    }

    fn signals() -> &'static [glib::subclass::Signal] {
        static SIGNALS: LazyLock<Vec<glib::subclass::Signal>> = LazyLock::new(|| {
            vec![
                glib::subclass::Signal::builder("set-request")
                    .param_types([f64::static_type(), f64::static_type()])
                    .action()
                    .class_handler(|args| {
                        let n = args[0].get::<super::Navigator>().unwrap();
                        n.imp()
                            .set_request(args[1].get().unwrap(), args[2].get().unwrap());
                        None
                    })
                    .build(),
                glib::subclass::Signal::builder("reset")
                    .action()
                    .class_handler(|args| {
                        let n = args[0].get::<super::Navigator>().unwrap();
                        if let Some(navigator) = n.imp().state.lock().unwrap().navigator.as_mut() {
                            navigator.reset();
                        }
                        None
                    })
                    .build(),
            ]
        });
        SIGNALS.as_ref()
    }

    fn set_property(&self, _id: usize, value: &glib::Value, pspec: &glib::ParamSpec) {
        // State only, without the settings lock: scan_chain takes settings
        // while holding state.
        if pspec.name() == "running" {
            return self.set_running(value.get().expect("type checked upstream"));
        }
        let mut s = self.settings.lock().unwrap();
        let v = || value.get::<f64>().expect("type checked upstream");
        match pspec.name() {
            "behaviour" => s.behaviour = value.get().expect("type checked upstream"),
            "forward-v" => s.forward_v = v(),
            "radius" => s.safety.radius = v(),
            "margin" => s.safety.margin = v(),
            "v-max" => s.safety.v_max = v(),
            "decel" => s.safety.decel = v(),
            "stale" => s.stale = v(),
            "base-lag" => s.base_lag = v(),
            "unseen" => s.safety.unseen_m = v(),
            _ => unimplemented!(),
        }
    }

    fn property(&self, _id: usize, pspec: &glib::ParamSpec) -> glib::Value {
        if pspec.name() == "running" {
            return self.state.lock().unwrap().running.to_value();
        }
        let s = self.settings.lock().unwrap();
        match pspec.name() {
            "behaviour" => s.behaviour.to_value(),
            "forward-v" => s.forward_v.to_value(),
            "radius" => s.safety.radius.to_value(),
            "margin" => s.safety.margin.to_value(),
            "v-max" => s.safety.v_max.to_value(),
            "decel" => s.safety.decel.to_value(),
            "stale" => s.stale.to_value(),
            "base-lag" => s.base_lag.to_value(),
            "unseen" => s.safety.unseen_m.to_value(),
            _ => unimplemented!(),
        }
    }

    fn constructed(&self) {
        self.parent_constructed();
        let obj = self.obj();
        obj.add_pad(&self.scanpad).unwrap();
        obj.add_pad(&self.odompad).unwrap();
        obj.add_pad(&self.srcpad).unwrap();
    }
}

impl GstObjectImpl for Navigator {}

impl ElementImpl for Navigator {
    fn metadata() -> Option<&'static gst::subclass::ElementMetadata> {
        static META: LazyLock<gst::subclass::ElementMetadata> = LazyLock::new(|| {
            gst::subclass::ElementMetadata::new(
                "Navette navigator",
                "Filter/Robotics",
                "One navigation step per scan: map, behaviour, collision monitor (Navette's Navigator)",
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
                template("scan", gst::PadDirection::Sink, NAVETTE_SCAN_CAPS),
                template("odometry", gst::PadDirection::Sink, NAVETTE_ODOMETRY_CAPS),
                template("src", gst::PadDirection::Src, NAVETTE_COMMAND_CAPS),
            ]
        });
        TEMPLATES.as_ref()
    }

    fn change_state(
        &self,
        transition: gst::StateChange,
    ) -> Result<gst::StateChangeSuccess, gst::StateChangeError> {
        if transition == gst::StateChange::ReadyToPaused {
            // A new run: a fresh map, built at the first scan with the settings of then.
            let odometry = self.state.lock().unwrap().odometry;
            *self.state.lock().unwrap() = State {
                odometry,
                ..State::default()
            };
        }
        self.parent_change_state(transition)
    }
}
