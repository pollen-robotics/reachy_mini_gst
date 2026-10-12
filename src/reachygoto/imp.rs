// SPDX-License-Identifier: Apache-2.0

//! A goto trajectory as timestamped targets, like the daemon's `goto_target`.
//!
//! Port of `motion/goto.py` GotoMove: at each grid time the head follows
//! `linear_pose_interpolation(start, target, time_trajectory(t / duration),
//! yaw_as_scalar=True)`, antennas and body yaw move linearly along the same
//! curve. Ends with one buffer exactly on the target.
//!
//! The defaults are the first step of the daemon's `wake_up`: from the sleep
//! pose to the init pose, min-jerk, duration from the pose distance.

use std::sync::{LazyLock, Mutex};

use gst::glib;
use gst::prelude::*;
use gst::subclass::prelude::*;
use gst_base::prelude::*;
use gst_base::subclass::base_src::CreateSuccess;
use gst_base::subclass::prelude::*;

use crate::pose::{
    Interpolation, Pose, create_head_pose, linear_pose_interpolation, magic_distance,
};
use crate::{TARGET_CAPS, TARGET_LEN, to_bytes};

static CAT: LazyLock<gst::DebugCategory> = LazyLock::new(|| {
    gst::DebugCategory::new(
        "reachygoto",
        gst::DebugColorFlags::empty(),
        Some("Reachy Mini goto"),
    )
});

// The daemon's Backend constants.
#[rustfmt::skip]
const SLEEP_HEAD_POSE: Pose = [
    0.911, 0.004, 0.413, -0.021,
    -0.004, 1.0, -0.001, 0.001,
    -0.413, -0.001, 0.911, -0.044,
    0.0, 0.0, 0.0, 1.0,
];
const SLEEP_ANTENNAS: [f64; 2] = [-3.05, 3.05];
const INIT_ANTENNAS: [f64; 2] = [-0.1745, 0.1745];
// wake_up's lift lasts 20 ms per magic-mm of pose distance.
const SECONDS_PER_MAGIC_MM: f64 = 20.0 / 1000.0;
const DEFAULT_RATE: u32 = 50;

type Target = [f64; TARGET_LEN];

/// A pose property: 6 values (x, y, z in m; roll, pitch, yaw in degrees) or
/// a 4x4 row-major matrix.
fn parse_pose(values: &[f64]) -> Option<Pose> {
    match *values {
        [x, y, z, roll, pitch, yaw] => Some(create_head_pose(x, y, z, roll, pitch, yaw)),
        _ => values.try_into().ok(),
    }
}

#[derive(Clone)]
struct Settings {
    start_head: Vec<f64>,
    head: Vec<f64>,
    start_antennas: Vec<f64>,
    antennas: Vec<f64>,
    start_body_yaw: f64,
    body_yaw: f64,
    duration: f64,
    method: Interpolation,
    rate: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            start_head: SLEEP_HEAD_POSE.to_vec(),
            head: vec![0.0; 6],
            start_antennas: SLEEP_ANTENNAS.to_vec(),
            antennas: INIT_ANTENNAS.to_vec(),
            start_body_yaw: 0.0,
            body_yaw: 0.0,
            duration: 0.0,
            method: Interpolation::MinJerk,
            rate: DEFAULT_RATE,
        }
    }
}

struct Plan {
    start: Target,
    target: Target,
    duration: gst::ClockTime,
    method: Interpolation,
    rate: u64,
}

impl Plan {
    fn new(s: &Settings) -> Result<Self, String> {
        let pose = |name: &str, v: &[f64]| {
            parse_pose(v).ok_or_else(|| format!("{name} needs 6 or 16 values, got {}", v.len()))
        };
        let pair = |name: &str, v: &[f64]| -> Result<[f64; 2], String> {
            v.try_into()
                .map_err(|_| format!("{name} needs 2 values, got {}", v.len()))
        };
        let target_of = |head: Pose, body_yaw: f64, antennas: [f64; 2]| {
            let mut t = [0.0; TARGET_LEN];
            t[..16].copy_from_slice(&head);
            t[16] = body_yaw;
            t[17..].copy_from_slice(&antennas);
            t
        };
        let start = target_of(
            pose("start-head", &s.start_head)?,
            s.start_body_yaw,
            pair("start-antennas", &s.start_antennas)?,
        );
        let target = target_of(
            pose("head", &s.head)?,
            s.body_yaw,
            pair("antennas", &s.antennas)?,
        );
        let seconds = if s.duration > 0.0 {
            s.duration
        } else {
            magic_distance(&start[..16], &target[..16]) * SECONDS_PER_MAGIC_MM
        };
        Ok(Self {
            start,
            target,
            duration: gst::ClockTime::from_nseconds((seconds * 1e9).round() as u64),
            method: s.method,
            rate: u64::from(s.rate),
        })
    }

    /// GotoMove.evaluate at a fraction of the duration.
    fn evaluate(&self, fraction: f64) -> Option<Target> {
        let it = self.method.time_trajectory(fraction);
        let head = linear_pose_interpolation(&self.start[..16], &self.target[..16], it, true)?;
        let mut out = [0.0; TARGET_LEN];
        out[..16].copy_from_slice(&head);
        let pairs = self.start.iter().zip(&self.target);
        for (o, (s, t)) in out.iter_mut().zip(pairs).skip(16) {
            *o = s + (t - s) * it;
        }
        Some(out)
    }
}

#[derive(Default)]
struct State {
    plan: Option<Plan>,
    next: u64,
    done: bool,
}

#[derive(Default)]
pub struct Goto {
    settings: Mutex<Settings>,
    state: Mutex<State>,
}

#[glib::object_subclass]
impl ObjectSubclass for Goto {
    const NAME: &'static str = "GstReachyGoto";
    type Type = super::Goto;
    type ParentType = gst_base::PushSrc;
}

fn doubles(value: &glib::Value) -> Vec<f64> {
    let array: gst::Array = value.get().expect("type checked upstream");
    array.iter().filter_map(|v| v.get::<f64>().ok()).collect()
}

fn array(values: &[f64]) -> glib::Value {
    gst::Array::new(values.iter().copied()).to_value()
}

impl ObjectImpl for Goto {
    fn properties() -> &'static [glib::ParamSpec] {
        static PROPERTIES: LazyLock<Vec<glib::ParamSpec>> = LazyLock::new(|| {
            let doubles = |name: &str, blurb: &str| {
                gst::ParamSpecArray::builder(name)
                    .blurb(blurb)
                    .element_spec(&glib::ParamSpecDouble::builder("value").build())
                    .mutable_ready()
                    .build()
            };
            vec![
                doubles(
                    "start-head",
                    "Start head pose: <x, y, z (m), roll, pitch, yaw (deg)> or 16 values (4x4 row-major). Default: the sleep pose",
                ),
                doubles(
                    "head",
                    "Target head pose, same format. Default: the init pose",
                ),
                doubles("start-antennas", "Start antennas <right, left> in rad"),
                doubles("antennas", "Target antennas <right, left> in rad"),
                glib::ParamSpecDouble::builder("start-body-yaw")
                    .blurb("Start body yaw in rad")
                    .mutable_ready()
                    .build(),
                glib::ParamSpecDouble::builder("body-yaw")
                    .blurb("Target body yaw in rad")
                    .mutable_ready()
                    .build(),
                glib::ParamSpecDouble::builder("duration")
                    .blurb("Duration in s. 0: 20 ms per magic-mm of pose distance, as wake_up")
                    .minimum(0.0)
                    .mutable_ready()
                    .build(),
                glib::ParamSpecEnum::builder_with_default("method", Interpolation::MinJerk)
                    .blurb("Interpolation curve")
                    .mutable_ready()
                    .build(),
                glib::ParamSpecUInt::builder("rate")
                    .blurb("Output rate in Hz")
                    .minimum(1)
                    .maximum(1000)
                    .default_value(DEFAULT_RATE)
                    .mutable_ready()
                    .build(),
            ]
        });

        PROPERTIES.as_ref()
    }

    fn set_property(&self, _id: usize, value: &glib::Value, pspec: &glib::ParamSpec) {
        let mut s = self.settings.lock().unwrap();
        match pspec.name() {
            "start-head" => s.start_head = doubles(value),
            "head" => s.head = doubles(value),
            "start-antennas" => s.start_antennas = doubles(value),
            "antennas" => s.antennas = doubles(value),
            "start-body-yaw" => s.start_body_yaw = value.get().expect("type checked upstream"),
            "body-yaw" => s.body_yaw = value.get().expect("type checked upstream"),
            "duration" => s.duration = value.get().expect("type checked upstream"),
            "method" => s.method = value.get().expect("type checked upstream"),
            "rate" => s.rate = value.get().expect("type checked upstream"),
            _ => unimplemented!(),
        }
    }

    fn property(&self, _id: usize, pspec: &glib::ParamSpec) -> glib::Value {
        let s = self.settings.lock().unwrap();
        match pspec.name() {
            "start-head" => array(&s.start_head),
            "head" => array(&s.head),
            "start-antennas" => array(&s.start_antennas),
            "antennas" => array(&s.antennas),
            "start-body-yaw" => s.start_body_yaw.to_value(),
            "body-yaw" => s.body_yaw.to_value(),
            "duration" => s.duration.to_value(),
            "method" => s.method.to_value(),
            "rate" => s.rate.to_value(),
            _ => unimplemented!(),
        }
    }

    fn constructed(&self) {
        self.parent_constructed();
        self.obj().set_format(gst::Format::Time);
    }
}

impl GstObjectImpl for Goto {}

impl ElementImpl for Goto {
    fn metadata() -> Option<&'static gst::subclass::ElementMetadata> {
        static ELEMENT_METADATA: LazyLock<gst::subclass::ElementMetadata> = LazyLock::new(|| {
            gst::subclass::ElementMetadata::new(
                "Reachy Mini goto",
                "Source/Robotics",
                "Generates a goto trajectory of head and antenna targets, like the daemon's goto_target",
                "Pollen Robotics",
            )
        });

        Some(&*ELEMENT_METADATA)
    }

    fn pad_templates() -> &'static [gst::PadTemplate] {
        static PAD_TEMPLATES: LazyLock<Vec<gst::PadTemplate>> = LazyLock::new(|| {
            let caps = gst::Caps::new_empty_simple(TARGET_CAPS);
            let src_pad_template = gst::PadTemplate::new(
                "src",
                gst::PadDirection::Src,
                gst::PadPresence::Always,
                &caps,
            )
            .unwrap();

            vec![src_pad_template]
        });

        PAD_TEMPLATES.as_ref()
    }
}

impl BaseSrcImpl for Goto {
    fn start(&self) -> Result<(), gst::ErrorMessage> {
        let settings = self.settings.lock().unwrap().clone();
        let plan = Plan::new(&settings)
            .map_err(|err| gst::error_msg!(gst::ResourceError::Settings, ["{}", err]))?;
        gst::info!(CAT, imp = self, "Started, duration {}", plan.duration);
        *self.state.lock().unwrap() = State {
            plan: Some(plan),
            ..State::default()
        };
        Ok(())
    }

    fn stop(&self) -> Result<(), gst::ErrorMessage> {
        *self.state.lock().unwrap() = State::default();
        gst::info!(CAT, imp = self, "Stopped");
        Ok(())
    }
}

impl PushSrcImpl for Goto {
    fn create(
        &self,
        _buffer: Option<&mut gst::BufferRef>,
    ) -> Result<CreateSuccess, gst::FlowError> {
        let mut state = self.state.lock().unwrap();
        if state.done {
            gst::debug!(CAT, imp = self, "Goto done");
            return Err(gst::FlowError::Eos);
        }
        let k = state.next;
        let plan = state.plan.as_ref().ok_or(gst::FlowError::Flushing)?;
        let period = gst::ClockTime::from_nseconds(1_000_000_000 / plan.rate);
        let t = gst::ClockTime::from_nseconds(k * 1_000_000_000 / plan.rate);

        // Grid points before the end, then one buffer exactly on the target.
        let (pts, fraction, last) = if t < plan.duration {
            (
                t,
                t.nseconds() as f64 / plan.duration.nseconds() as f64,
                false,
            )
        } else {
            (plan.duration, 1.0, true)
        };
        let target = plan.evaluate(fraction).ok_or_else(|| {
            gst::element_imp_error!(
                self,
                gst::StreamError::Format,
                ["Head pose is not a rotation (determinant <= 0)"]
            );
            gst::FlowError::Error
        })?;
        state.next += 1;
        state.done = last;
        drop(state);

        let mut buffer = gst::Buffer::from_mut_slice(to_bytes(&target));
        let buffer_ref = buffer.get_mut().unwrap();
        buffer_ref.set_pts(pts);
        buffer_ref.set_duration(period);
        gst::trace!(CAT, imp = self, "Target at {}: {:?}", pts, target);

        Ok(CreateSuccess::NewBuffer(buffer))
    }
}
