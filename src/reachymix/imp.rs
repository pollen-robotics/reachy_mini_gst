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
//! - `tracking-aim` + `tracking-weight`: the face tracker's aim, blended into
//!   the head pose by weight;
//! - `speech-offsets`: the wobbler's 6-DOF offset, composed on top;
//! - `pose` pad: the measured pose, the base a partial first target (body yaw
//!   alone, say) merges into, and what `pin` sets the target to (enable_motors
//!   pins the goals to the present pose before torque on).
//!
//! Nothing is emitted until something set a target: with torque just on, the
//! goals the sink pinned stay as they are (IK of the measured pose would
//! move the head a little).
//!
//! A task on the pipeline clock ticks at `rate`, like reachyfacetrack; the
//! output never waits on an input.

use std::sync::{LazyLock, Mutex};

use gst::glib;
use gst::prelude::*;
use gst::subclass::prelude::*;

use crate::pose::{
    IDENTITY, Pose, compose, compose_world_offset, from_euler_xyz, linear_pose_interpolation,
};
use crate::{TARGET_CAPS, TARGET_LEN, from_bytes, to_bytes};

static CAT: LazyLock<gst::DebugCategory> = LazyLock::new(|| {
    gst::DebugCategory::new(
        "reachymix",
        gst::DebugColorFlags::empty(),
        Some("Reachy Mini target mixer"),
    )
});

const DEFAULT_RATE: u32 = 50;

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
    aim: Option<Pose>,
    weight: f64,
    offsets: [f64; 6],
    rate: u32,
}

impl Inputs {
    /// Python's `_active_move_depth > 0`: a move source is linked and hasn't
    /// ended.
    fn move_running(&self, movepad: &gst::Pad) -> bool {
        movepad.is_linked() && !self.move_eos
    }

    /// The pose handed to IK this tick, or None until a target was set.
    fn compose_target(&self, movepad: &gst::Pad) -> Option<Target> {
        let base = if self.move_running(movepad) {
            self.move_latest.or(self.target)
        } else {
            self.target
        }?;
        let mut head: Pose = base[..16].try_into().unwrap();
        // update_target_head_joints_from_ik: blend the tracking aim by weight,
        // then compose the speech offsets in world frame, then IK.
        if let Some(aim) = &self.aim
            && self.weight > 0.0
        {
            let weight = self.weight.clamp(0.0, 1.0);
            head = linear_pose_interpolation(&head, aim, weight, false)?;
        }
        if self.offsets.iter().any(|o| *o != 0.0) {
            let [x, y, z, roll, pitch, yaw] = self.offsets;
            let offset = compose(&from_euler_xyz(roll, pitch, yaw), [x, y, z]);
            head = compose_world_offset(&head, &offset);
        }
        let mut out = base;
        out[..16].copy_from_slice(&head);
        Some(out)
    }
}

/// The tick task's own state.
struct Control {
    next_tick: u64,
    started: bool,
    clock_id: Option<gst::SingleShotClockId>,
    flushing: bool,
}

impl Default for Control {
    fn default() -> Self {
        Self {
            next_tick: 1,
            started: false,
            clock_id: None,
            flushing: false,
        }
    }
}

pub struct Mix {
    posepad: gst::Pad,
    movepad: gst::Pad,
    srcpad: gst::Pad,
    inputs: Mutex<Inputs>,
    control: Mutex<Control>,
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
    fn tick_period(&self) -> gst::ClockTime {
        gst::ClockTime::SECOND / u64::from(self.inputs.lock().unwrap().rate.max(1))
    }

    fn pose_chain(&self, buffer: gst::Buffer) -> Result<gst::FlowSuccess, gst::FlowError> {
        let pose = parse_target(&buffer, "Pose")?;
        self.inputs.lock().unwrap().pose = Some(pose);
        Ok(gst::FlowSuccess::Ok)
    }

    fn move_chain(&self, buffer: gst::Buffer) -> Result<gst::FlowSuccess, gst::FlowError> {
        let target = parse_target(&buffer, "Move")?;
        let mut inputs = self.inputs.lock().unwrap();
        inputs.move_latest = Some(target);
        inputs.move_eos = false;
        Ok(gst::FlowSuccess::Ok)
    }

    /// The move is over: hold where it left the head, tell the application.
    fn end_move(&self, reason: &str) {
        let mut inputs = self.inputs.lock().unwrap();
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
        use gst::EventView;

        gst::log!(CAT, obj = pad, "Handling event {:?}", event);
        match event.view() {
            EventView::Eos(_) if pad == &self.movepad => self.end_move("eos"),
            EventView::FlushStop(_) if pad == &self.movepad => {
                self.inputs.lock().unwrap().move_latest = None
            }
            _ => (),
        }
        true
    }

    fn move_linked(&self) {
        let mut inputs = self.inputs.lock().unwrap();
        inputs.move_eos = false;
        inputs.move_latest = None;
        gst::debug!(CAT, imp = self, "Move started");
    }

    /// The control tick, on the src pad's task.
    fn tick(&self) {
        let obj = self.obj();
        let (Some(clock), Some(base_time), gst::State::Playing) =
            (obj.clock(), obj.base_time(), obj.current_state())
        else {
            // Ticks only run on the pipeline clock, in PLAYING.
            std::thread::sleep(std::time::Duration::from_millis(5));
            return;
        };

        let mut control = self.control.lock().unwrap();
        if control.flushing {
            drop(control);
            let _ = self.srcpad.pause_task();
            return;
        }
        if !control.started {
            control.started = true;
            drop(control);
            // create_stream_id wants at most one sink pad: name the stream ourselves.
            let stream_id = format!("{}/targets", obj.path_string());
            self.srcpad
                .push_event(gst::event::StreamStart::new(&stream_id));
            self.srcpad
                .push_event(gst::event::Caps::new(&gst::Caps::new_empty_simple(
                    TARGET_CAPS,
                )));
            let segment = gst::FormattedSegment::<gst::ClockTime>::new();
            self.srcpad.push_event(gst::event::Segment::new(&segment));
            control = self.control.lock().unwrap();
        }
        let period = self.tick_period();
        let now = period * control.next_tick;
        let id = clock.new_single_shot_id(base_time + now);
        control.clock_id = Some(id.clone());
        drop(control);

        let (wait, _jitter) = id.wait();
        let mut control = self.control.lock().unwrap();
        control.clock_id = None;
        if wait == Err(gst::ClockError::Unscheduled) || control.flushing {
            return;
        }
        // Like the daemon's loop, a late tick is not replayed: resume from now.
        let late_by = clock.time().saturating_sub(base_time).saturating_sub(now);
        control.next_tick += 1 + late_by.nseconds() / period.nseconds();
        drop(control);

        let target = self.inputs.lock().unwrap().compose_target(&self.movepad);
        let Some(target) = target else {
            // Nothing drives the head yet: the sink keeps its pinned goals.
            return;
        };
        let mut buffer = gst::Buffer::from_mut_slice(to_bytes(&target));
        let b = buffer.get_mut().unwrap();
        b.set_pts(now);
        b.set_duration(period);
        if let Err(err) = self.srcpad.push(buffer) {
            gst::debug!(CAT, imp = self, "Pausing after {:?}", err);
            let _ = self.srcpad.pause_task();
        }
    }

    fn src_activatemode(
        &self,
        pad: &gst::Pad,
        mode: gst::PadMode,
        active: bool,
    ) -> Result<(), gst::LoggableError> {
        if mode != gst::PadMode::Push {
            return Err(gst::loggable_error!(CAT, "Push mode only"));
        }
        if active {
            *self.control.lock().unwrap() = Control::default();
            let imp = self.ref_counted();
            pad.start_task(move || imp.tick())
                .map_err(|_| gst::loggable_error!(CAT, "Failed to start the tick task"))
        } else {
            self.unschedule(true);
            pad.stop_task()
                .map_err(|_| gst::loggable_error!(CAT, "Failed to stop the tick task"))
        }
    }

    fn unschedule(&self, flushing: bool) {
        let mut control = self.control.lock().unwrap();
        control.flushing |= flushing;
        if let Some(id) = control.clock_id.take() {
            id.unschedule();
        }
    }

    fn src_query(&self, pad: &gst::Pad, query: &mut gst::QueryRef) -> bool {
        match query.view_mut() {
            // A live control stream: each target leaves at its own time.
            gst::QueryViewMut::Latency(q) => {
                q.set(true, gst::ClockTime::ZERO, gst::ClockTime::NONE);
                true
            }
            _ => gst::Pad::query_default(pad, Some(&*self.obj()), query),
        }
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
                    |m| m.src_activatemode(pad, mode, active),
                )
            })
            .query_function(|pad, parent, query| {
                Mix::catch_panic_pad_function(parent, || false, |m| m.src_query(pad, query))
            })
            .build();

        Self {
            posepad,
            movepad,
            srcpad,
            inputs: Mutex::new(Inputs {
                rate: DEFAULT_RATE,
                ..Inputs::default()
            }),
            control: Mutex::default(),
        }
    }
}

impl ObjectImpl for Mix {
    fn properties() -> &'static [glib::ParamSpec] {
        static PROPERTIES: LazyLock<Vec<glib::ParamSpec>> = LazyLock::new(|| {
            let doubles = |name: &str, blurb: &str, flags: glib::ParamFlags| {
                gst::ParamSpecArray::builder(name)
                    .blurb(blurb)
                    .element_spec(&glib::ParamSpecDouble::builder("value").build())
                    .flags(flags)
                    .build()
            };
            let rw = glib::ParamFlags::READWRITE;
            vec![
                doubles(
                    "head",
                    "The SDK's target head pose, 4x4 row-major (16 values). Ignored while a move runs",
                    rw,
                ),
                glib::ParamSpecDouble::builder("body-yaw")
                    .blurb("The SDK's target body yaw in rad. Ignored while a move runs")
                    .build(),
                doubles(
                    "antennas",
                    "The SDK's target antennas <right, left> in rad. Ignored while a move runs",
                    rw,
                ),
                glib::ParamSpecBoolean::builder("pin")
                    .blurb("Write true to set the target to the measured pose (before torque on)")
                    .flags(glib::ParamFlags::WRITABLE)
                    .build(),
                doubles(
                    "tracking-aim",
                    "The face tracker's aim as a target (head used); empty: no aim",
                    rw,
                ),
                glib::ParamSpecDouble::builder("tracking-weight")
                    .blurb("Blend weight of the tracking aim into the head pose")
                    .minimum(0.0)
                    .maximum(1.0)
                    .build(),
                doubles(
                    "speech-offsets",
                    "Head wobbler offsets <x, y, z (m), roll, pitch, yaw (rad)> composed in world frame",
                    rw,
                ),
                glib::ParamSpecUInt::builder("rate")
                    .blurb("Ticks per second")
                    .minimum(1)
                    .maximum(1000)
                    .default_value(DEFAULT_RATE)
                    .mutable_ready()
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
                    inputs.target = inputs.pose;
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
            "speech-offsets" => match doubles(value).try_into() {
                Ok(o) => inputs.offsets = o,
                Err(v) => gst::warning!(
                    CAT,
                    imp = self,
                    "speech-offsets needs 6 values, got {}: ignored",
                    v.len()
                ),
            },
            "rate" => inputs.rate = value.get().expect("type checked upstream"),
            _ => unimplemented!(),
        }
    }

    fn property(&self, _id: usize, pspec: &glib::ParamSpec) -> glib::Value {
        let inputs = self.inputs.lock().unwrap();
        match pspec.name() {
            "head" => array(inputs.target.as_ref().map_or(&[][..], |t| &t[..16])),
            "body-yaw" => inputs.target.map_or(0.0, |t| t[16]).to_value(),
            "antennas" => array(inputs.target.as_ref().map_or(&[][..], |t| &t[17..])),
            "tracking-aim" => array(inputs.aim.as_ref().map_or(&[][..], |a| &a[..])),
            "tracking-weight" => inputs.weight.to_value(),
            "speech-offsets" => array(&inputs.offsets),
            "rate" => inputs.rate.to_value(),
            "move-running" => inputs.move_running(&self.movepad).to_value(),
            _ => unimplemented!(),
        }
    }

    fn constructed(&self) {
        self.parent_constructed();
        let obj = self.obj();
        obj.add_pad(&self.posepad).unwrap();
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
                pad("move", gst::PadDirection::Sink),
            ]
        });

        PAD_TEMPLATES.as_ref()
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
            gst::StateChange::PlayingToPaused => self.unschedule(false),
            _ => (),
        }
        let success = self.parent_change_state(transition)?;
        // Targets only flow in PLAYING, like a live source: no preroll.
        Ok(match transition {
            gst::StateChange::ReadyToPaused | gst::StateChange::PlayingToPaused => {
                gst::StateChangeSuccess::NoPreroll
            }
            _ => success,
        })
    }
}
