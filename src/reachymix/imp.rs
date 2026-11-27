// SPDX-License-Identifier: Apache-2.0

//! The daemon's control tick: one head target out every 20 ms, from whoever
//! is driving the head.
//!
//! Port of `Backend._update` and `update_target_head_joints_from_ik`
//! (daemon/backend/abstract.py). The inputs are the daemon's, with its
//! precedence:
//!
//! - `head`, `body-yaw`, `antennas`: the SDK's set_target, properties, latest
//!   value wins, ignored while a move runs;
//! - `move` pad: a goto or a recorded move, a timed stream already paced
//!   upstream; linked and not at EOS means "a move is running", and its last
//!   value becomes the held target when it ends;
//! - `aim` pad or `tracking-aim` (same input, latest wins) + `tracking-weight`:
//!   the face tracker's aim, blended into the head pose by weight; the pad
//!   takes reachyfacetrack's targets from another pipeline (intersrc);
//! - `speech-offsets` (set_speech_offsets) plus, while `wobble` is on, the
//!   latest offsets of each `offsets_%u` request pad (a wobbler per sound or
//!   client, from other pipelines): summed, composed on top; a released pad
//!   takes its offsets with it;
//! - `pose` pad: the measured pose, the base a partial first target (body
//!   yaw alone, say) merges into.
//!
//! Nothing is emitted while there is no target: with torque just on, the
//! goals the sink pinned to the present joints stay as they are (IK of the
//! measured pose would move the head a little). `pin` forgets the target for
//! that reason, as enable_motors pins the targets in joint space.

use std::sync::{LazyLock, Mutex};

use gst::glib;
use gst::prelude::*;
use gst::subclass::prelude::*;

use crate::pose::{
    IDENTITY, Pose, compose, compose_world_offset, from_euler_xyz, linear_pose_interpolation,
};
use crate::ticker::{self, Tick, Ticker};
use crate::{SPEECH_OFFSETS_CAPS, SPEECH_OFFSETS_LEN, TARGET_CAPS, TARGET_LEN, from_bytes};

static CAT: LazyLock<gst::DebugCategory> = LazyLock::new(|| {
    gst::DebugCategory::new(
        "reachymix",
        gst::DebugColorFlags::empty(),
        Some("Reachy Mini target mixer"),
    )
});

// RobotBackend.control_loop_frequency.
const TICK: gst::ClockTime = gst::ClockTime::from_mseconds(20);

type Target = [f64; TARGET_LEN];

/// What drives the head, latest values. Written from pads and property
/// setters, read by the tick.
#[derive(Default)]
struct Inputs {
    /// Measured pose from the `pose` pad.
    pose: Option<Target>,
    /// The held target: the SDK's, or the last value of the last move.
    target: Option<Target>,
    /// The running move's latest value.
    move_latest: Option<Target>,
    /// The move pad reached EOS: the move is over even if still linked.
    move_eos: bool,
    /// The running move already warned about ignored targets.
    warned: bool,
    aim: Option<Pose>,
    weight: f64,
    offsets: [f64; 6],
    /// The request pads' offsets count (set_wobbling).
    wobble: bool,
    /// Each `offsets_%u` pad's latest offsets, by pad name.
    sways: Vec<(String, [f64; SPEECH_OFFSETS_LEN])>,
    /// The next request pad's number.
    next_sway: u32,
}

impl Inputs {
    /// Python's `_active_move_depth > 0`: a move source is linked and hasn't
    /// ended.
    fn move_running(&self, movepad: &gst::Pad) -> bool {
        movepad.is_linked() && !self.move_eos
    }

    /// The target before tracking and offsets: the running move's, else the
    /// held one (Python's target_head_pose, target_body_yaw, ...).
    fn base(&self, movepad: &gst::Pad) -> Option<Target> {
        if self.move_running(movepad) {
            self.move_latest.or(self.target)
        } else {
            self.target
        }
    }

    /// The pose handed to IK this tick, or None while there is no target.
    fn compose_target(&self, movepad: &gst::Pad) -> Option<Target> {
        let base = self.base(movepad)?;
        let mut head: Pose = base[..16].try_into().unwrap();
        // update_target_head_joints_from_ik: blend the tracking aim by weight,
        // then compose the speech offsets in world frame, then IK.
        if let Some(aim) = &self.aim
            && self.weight > 0.0
        {
            let weight = self.weight.clamp(0.0, 1.0);
            head = linear_pose_interpolation(&head, aim, weight, false)?;
        }
        let mut offsets = self.offsets;
        if self.wobble {
            for (_, sway) in &self.sways {
                offsets.iter_mut().zip(sway).for_each(|(o, s)| *o += s);
            }
        }
        if offsets.iter().any(|o| *o != 0.0) {
            let [x, y, z, roll, pitch, yaw] = offsets;
            let offset = compose(&from_euler_xyz(roll, pitch, yaw), [x, y, z]);
            head = compose_world_offset(&head, &offset);
        }
        let mut out = base;
        out[..16].copy_from_slice(&head);
        Some(out)
    }
}

pub struct Mix {
    posepad: gst::Pad,
    aimpad: gst::Pad,
    movepad: gst::Pad,
    srcpad: gst::Pad,
    inputs: Mutex<Inputs>,
    ticker: Ticker,
}

fn parse_target(buffer: &gst::Buffer, what: &str) -> Result<Target, gst::FlowError> {
    let map = buffer.map_readable().map_err(|_| gst::FlowError::Error)?;
    from_bytes(&map).try_into().map_err(|v: Vec<f64>| {
        gst::warning!(
            CAT,
            "{} buffer holds {} values, expected {}",
            what,
            v.len(),
            TARGET_LEN
        );
        gst::FlowError::Error
    })
}

impl Mix {
    fn pose_chain(&self, buffer: gst::Buffer) -> Result<gst::FlowSuccess, gst::FlowError> {
        let pose = parse_target(&buffer, "Pose")?;
        self.inputs.lock().unwrap().pose = Some(pose);
        Ok(gst::FlowSuccess::Ok)
    }

    fn aim_chain(&self, buffer: gst::Buffer) -> Result<gst::FlowSuccess, gst::FlowError> {
        let aim = parse_target(&buffer, "Aim")?;
        self.inputs.lock().unwrap().aim = Some(aim[..16].try_into().unwrap());
        Ok(gst::FlowSuccess::Ok)
    }

    fn sway_chain(
        &self,
        pad: &gst::Pad,
        buffer: gst::Buffer,
    ) -> Result<gst::FlowSuccess, gst::FlowError> {
        let map = buffer.map_readable().map_err(|_| gst::FlowError::Error)?;
        let sway: [f64; SPEECH_OFFSETS_LEN] =
            from_bytes(&map).try_into().map_err(|v: Vec<f64>| {
                gst::warning!(CAT, obj = pad, "Offsets buffer holds {} values", v.len());
                gst::FlowError::Error
            })?;
        let name = pad.name();
        let mut inputs = self.inputs.lock().unwrap();
        match inputs.sways.iter_mut().find(|(n, _)| *n == name) {
            Some((_, latest)) => *latest = sway,
            None => inputs.sways.push((name.to_string(), sway)),
        }
        Ok(gst::FlowSuccess::Ok)
    }

    fn move_chain(&self, buffer: gst::Buffer) -> Result<gst::FlowSuccess, gst::FlowError> {
        let target = parse_target(&buffer, "Move")?;
        let mut inputs = self.inputs.lock().unwrap();
        inputs.move_latest = Some(target);
        inputs.move_eos = false;
        Ok(gst::FlowSuccess::Ok)
    }

    /// The move is over: hold where it left the head, tell the application,
    /// once per move (unlinking a move that reached EOS ends nothing).
    fn end_move(&self, reason: &str) {
        let mut inputs = self.inputs.lock().unwrap();
        if inputs.move_eos {
            return;
        }
        if let Some(last) = inputs.move_latest.take() {
            inputs.target = Some(last);
        }
        inputs.move_eos = true;
        drop(inputs);
        gst::debug!(CAT, imp = self, "Move ended ({})", reason);
        let s = gst::Structure::builder("reachymix-move-ended")
            .field("reason", reason)
            .build();
        let _ = self
            .obj()
            .post_message(gst::message::Element::builder(s).src(&*self.obj()).build());
    }

    /// Both sink pads end their streams here: nothing goes downstream.
    fn sink_event(&self, pad: &gst::Pad, event: gst::Event) -> bool {
        gst::log!(CAT, obj = pad, "Handling event {:?}", event);
        if matches!(event.view(), gst::EventView::Eos(_)) && pad == &self.movepad {
            self.end_move("eos");
        }
        true
    }

    fn move_linked(&self) {
        let mut inputs = self.inputs.lock().unwrap();
        inputs.move_eos = false;
        inputs.move_latest = None;
        inputs.warned = false;
        gst::debug!(CAT, imp = self, "Move started");
    }

    fn tick(&self) {
        self.ticker.run(self.obj().upcast_ref(), &self.srcpad, |_| {
            match self.inputs.lock().unwrap().compose_target(&self.movepad) {
                Some(target) => Tick::Push(target.to_vec()),
                // Nothing drives the head: the sink keeps its goals.
                None => Tick::Skip,
            }
        });
    }
}

fn doubles(value: &glib::Value) -> Vec<f64> {
    let array: gst::Array = value.get().expect("type checked upstream");
    array.iter().filter_map(|v| v.get::<f64>().ok()).collect()
}

fn array(values: &[f64]) -> glib::Value {
    gst::Array::new(values.iter().copied()).to_value()
}

#[glib::object_subclass]
impl ObjectSubclass for Mix {
    const NAME: &'static str = "GstReachyMix";
    type Type = super::Mix;
    type ParentType = gst::Element;

    fn with_class(klass: &Self::Class) -> Self {
        let sink_pad = |name: &str,
                        chain: fn(
            &Mix,
            gst::Buffer,
        ) -> Result<gst::FlowSuccess, gst::FlowError>| {
            let templ = klass.pad_template(name).unwrap();
            gst::Pad::builder_from_template(&templ)
                .chain_function(move |_pad, parent, buffer| {
                    Mix::catch_panic_pad_function(
                        parent,
                        || Err(gst::FlowError::Error),
                        |m| chain(m, buffer),
                    )
                })
                .event_function(|pad, parent, event| {
                    Mix::catch_panic_pad_function(parent, || false, |m| m.sink_event(pad, event))
                })
        };
        let posepad = sink_pad("pose", Mix::pose_chain).build();
        let aimpad = sink_pad("aim", Mix::aim_chain).build();
        let movepad = sink_pad("move", Mix::move_chain)
            .link_function(|_pad, parent, _peer| {
                Mix::catch_panic_pad_function(
                    parent,
                    || Err(gst::PadLinkError::Refused),
                    |m| {
                        m.move_linked();
                        Ok(gst::PadLinkSuccess)
                    },
                )
            })
            .unlink_function(|_pad, parent| {
                Mix::catch_panic_pad_function(parent, || (), |m| m.end_move("unlinked"))
            })
            .build();

        let templ = klass.pad_template("src").unwrap();
        let srcpad = gst::Pad::builder_from_template(&templ)
            .activatemode_function(|pad, parent, mode, active| {
                Mix::catch_panic_pad_function(
                    parent,
                    || Err(gst::loggable_error!(CAT, "Panic activating src pad")),
                    |m| {
                        let imp = m.ref_counted();
                        m.ticker.activate(pad, mode, active, move || imp.tick())
                    },
                )
            })
            .query_function(|pad, parent, query| {
                Mix::catch_panic_pad_function(
                    parent,
                    || false,
                    |m| ticker::query(pad, m.obj().upcast_ref(), query),
                )
            })
            .build();

        Self {
            posepad,
            aimpad,
            movepad,
            srcpad,
            inputs: Mutex::default(),
            ticker: Ticker::new(TICK),
        }
    }
}

impl ObjectImpl for Mix {
    fn properties() -> &'static [glib::ParamSpec] {
        static PROPERTIES: LazyLock<Vec<glib::ParamSpec>> = LazyLock::new(|| {
            let doubles = |name: &str, blurb: &str| {
                gst::ParamSpecArray::builder(name)
                    .blurb(blurb)
                    .element_spec(&glib::ParamSpecDouble::builder("value").build())
                    .build()
            };
            vec![
                doubles(
                    "head",
                    "The SDK's target head pose, 4x4 row-major (16 values). Ignored while a move runs. Read: the move's current one then, empty before any target",
                ),
                glib::ParamSpecDouble::builder("body-yaw")
                    .blurb("The SDK's target body yaw in rad. Ignored while a move runs. Read: the move's current one then")
                    .build(),
                doubles(
                    "antennas",
                    "The SDK's target antennas <right, left> in rad. Ignored while a move runs. Read: the move's current ones then",
                ),
                glib::ParamSpecBoolean::builder("pin")
                    .blurb("Write true when torque comes on: forgets the target, so the goals the sink pinned to the present joints hold until a new one")
                    .flags(glib::ParamFlags::WRITABLE)
                    .build(),
                doubles(
                    "tracking-aim",
                    "The face tracker's aim as a target (head used); empty: no aim",
                ),
                glib::ParamSpecDouble::builder("tracking-weight")
                    .blurb("Blend weight of the tracking aim into the head pose")
                    .minimum(0.0)
                    .maximum(1.0)
                    .build(),
                doubles(
                    "speech-offsets",
                    "Head wobbler offsets <x, y, z (m), roll, pitch, yaw (rad)> composed in world frame",
                ),
                glib::ParamSpecBoolean::builder("wobble")
                    .blurb("Add the offsets_%u pads' offsets (set_wobbling)")
                    .default_value(false)
                    .mutable_playing()
                    .build(),
                glib::ParamSpecBoolean::builder("move-running")
                    .blurb("A move source is linked and has not ended")
                    .flags(glib::ParamFlags::READABLE)
                    .build(),
            ]
        });

        PROPERTIES.as_ref()
    }

    fn set_property(&self, _id: usize, value: &glib::Value, pspec: &glib::ParamSpec) {
        let mut inputs = self.inputs.lock().unwrap();
        match pspec.name() {
            "head" | "body-yaw" | "antennas" => {
                if inputs.move_running(&self.movepad) {
                    gst::debug!(
                        CAT,
                        imp = self,
                        "{} ignored: a move is running",
                        pspec.name()
                    );
                    // Once per move: a 50 Hz set_target stream would flood the bus.
                    if !std::mem::replace(&mut inputs.warned, true) {
                        drop(inputs);
                        gst::element_imp_warning!(
                            self,
                            gst::CoreError::Failed,
                            ("Targets ignored while a move runs")
                        );
                    }
                    return;
                }
                // set_target: each part updates on its own, the rest is kept.
                let mut target = inputs.target.or(inputs.pose).unwrap_or_else(|| {
                    let mut t = [0.0; TARGET_LEN];
                    t[..16].copy_from_slice(&IDENTITY);
                    t
                });
                match pspec.name() {
                    "head" => match doubles(value).try_into() {
                        Ok::<[f64; 16], _>(h) => target[..16].copy_from_slice(&h),
                        Err(v) => {
                            gst::warning!(
                                CAT,
                                imp = self,
                                "head needs 16 values, got {}: ignored",
                                v.len()
                            );
                            return;
                        }
                    },
                    "body-yaw" => target[16] = value.get().expect("type checked upstream"),
                    _ => match doubles(value).try_into() {
                        Ok::<[f64; 2], _>(a) => target[17..].copy_from_slice(&a),
                        Err(v) => {
                            gst::warning!(
                                CAT,
                                imp = self,
                                "antennas needs 2 values, got {}: ignored",
                                v.len()
                            );
                            return;
                        }
                    },
                }
                inputs.target = Some(target);
            }
            "pin" => {
                if value.get::<bool>().unwrap_or(false) {
                    inputs.target = None;
                }
            }
            "tracking-aim" => {
                let values = doubles(value);
                inputs.aim = match values.len() {
                    0 => None,
                    TARGET_LEN | 16 => Some(values[..16].try_into().unwrap()),
                    n => {
                        gst::warning!(
                            CAT,
                            imp = self,
                            "tracking-aim needs 16 or 19 values, got {}: ignored",
                            n
                        );
                        return;
                    }
                };
            }
            "tracking-weight" => inputs.weight = value.get().expect("type checked upstream"),
            "wobble" => inputs.wobble = value.get().expect("type checked upstream"),
            "speech-offsets" => match doubles(value).try_into() {
                Ok(o) => inputs.offsets = o,
                Err(v) => gst::warning!(
                    CAT,
                    imp = self,
                    "speech-offsets needs 6 values, got {}: ignored",
                    v.len()
                ),
            },
            _ => unimplemented!(),
        }
    }

    fn property(&self, _id: usize, pspec: &glib::ParamSpec) -> glib::Value {
        let inputs = self.inputs.lock().unwrap();
        let base = inputs.base(&self.movepad);
        match pspec.name() {
            "head" => array(base.as_ref().map_or(&[][..], |t| &t[..16])),
            "body-yaw" => base.map_or(0.0, |t| t[16]).to_value(),
            "antennas" => array(base.as_ref().map_or(&[][..], |t| &t[17..])),
            "tracking-aim" => array(inputs.aim.as_ref().map_or(&[][..], |a| &a[..])),
            "tracking-weight" => inputs.weight.to_value(),
            "speech-offsets" => array(&inputs.offsets),
            "wobble" => inputs.wobble.to_value(),
            "move-running" => inputs.move_running(&self.movepad).to_value(),
            _ => unimplemented!(),
        }
    }

    fn constructed(&self) {
        self.parent_constructed();
        let obj = self.obj();
        obj.add_pad(&self.posepad).unwrap();
        obj.add_pad(&self.aimpad).unwrap();
        obj.add_pad(&self.movepad).unwrap();
        obj.add_pad(&self.srcpad).unwrap();
    }
}

impl GstObjectImpl for Mix {}

impl ElementImpl for Mix {
    fn metadata() -> Option<&'static gst::subclass::ElementMetadata> {
        static ELEMENT_METADATA: LazyLock<gst::subclass::ElementMetadata> = LazyLock::new(|| {
            gst::subclass::ElementMetadata::new(
                "Reachy Mini target mixer",
                "Filter/Robotics",
                "Combines the SDK target, moves, the tracking aim and speech offsets into one 50 Hz head target",
                "Pollen Robotics",
            )
        });

        Some(&*ELEMENT_METADATA)
    }

    fn pad_templates() -> &'static [gst::PadTemplate] {
        static PAD_TEMPLATES: LazyLock<Vec<gst::PadTemplate>> = LazyLock::new(|| {
            let caps = gst::Caps::new_empty_simple(TARGET_CAPS);
            let pad = |name: &str, dir: gst::PadDirection| {
                gst::PadTemplate::new(name, dir, gst::PadPresence::Always, &caps).unwrap()
            };
            vec![
                pad("src", gst::PadDirection::Src),
                pad("pose", gst::PadDirection::Sink),
                pad("aim", gst::PadDirection::Sink),
                pad("move", gst::PadDirection::Sink),
                gst::PadTemplate::new(
                    "offsets_%u",
                    gst::PadDirection::Sink,
                    gst::PadPresence::Request,
                    &gst::Caps::new_empty_simple(SPEECH_OFFSETS_CAPS),
                )
                .unwrap(),
            ]
        });

        PAD_TEMPLATES.as_ref()
    }

    fn request_new_pad(
        &self,
        templ: &gst::PadTemplate,
        _name: Option<&str>,
        _caps: Option<&gst::Caps>,
    ) -> Option<gst::Pad> {
        let name = {
            let mut inputs = self.inputs.lock().unwrap();
            inputs.next_sway += 1;
            format!("offsets_{}", inputs.next_sway)
        };
        let pad = gst::Pad::builder_from_template(templ)
            .name(name.as_str())
            .chain_function(|pad, parent, buffer| {
                Mix::catch_panic_pad_function(
                    parent,
                    || Err(gst::FlowError::Error),
                    |m| m.sway_chain(pad, buffer),
                )
            })
            .event_function(|pad, parent, event| {
                Mix::catch_panic_pad_function(parent, || false, |m| m.sink_event(pad, event))
            })
            .build();
        pad.set_active(true).ok()?;
        self.obj().add_pad(&pad).ok()?;
        Some(pad)
    }

    fn release_pad(&self, pad: &gst::Pad) {
        let name = pad.name();
        self.inputs
            .lock()
            .unwrap()
            .sways
            .retain(|(n, _)| *n != name);
        let _ = pad.set_active(false);
        let _ = self.obj().remove_pad(pad);
    }

    fn change_state(
        &self,
        transition: gst::StateChange,
    ) -> Result<gst::StateChangeSuccess, gst::StateChangeError> {
        gst::trace!(CAT, imp = self, "Changing state {:?}", transition);
        match transition {
            gst::StateChange::ReadyToPaused => {
                let mut inputs = self.inputs.lock().unwrap();
                inputs.pose = None;
                inputs.move_latest = None;
                inputs.move_eos = false;
            }
            // Don't leave the task blocked on a tick that PAUSED will never reach.
            gst::StateChange::PlayingToPaused => self.ticker.unschedule(false),
            _ => (),
        }
        let success = self.parent_change_state(transition)?;
        Ok(ticker::no_preroll(transition, success))
    }
}
