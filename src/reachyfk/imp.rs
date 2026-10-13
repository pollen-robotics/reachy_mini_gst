// SPDX-License-Identifier: Apache-2.0

//! Motor joints in, head pose out: the daemon's measured head pose.
//!
//! Mirrors `AnalyticalKinematics.fk` as the robot backend runs it: Newton
//! iterations warm-started from the previous pose (from the sleep pose at
//! first, with 20 iterations like `RobotBackend.run`, then 3 per buffer),
//! and a nudged retry when the head comes out upside down.

use std::sync::{LazyLock, Mutex};

use gst::glib;
use gst::subclass::prelude::*;
use gst_base::subclass::prelude::*;
use nalgebra::Matrix4;
use reachy_mini_rust_kinematics::Kinematics;

use crate::kinematics::load;
use crate::pose::{IDENTITY, Pose, as_euler_xyz, from_matrix, rotation};
use crate::{JOINTS_CAPS, JOINTS_LEN, TARGET_CAPS, TARGET_LEN, from_bytes, to_bytes};

static CAT: LazyLock<gst::DebugCategory> = LazyLock::new(|| {
    gst::DebugCategory::new(
        "reachyfk",
        gst::DebugColorFlags::empty(),
        Some("Reachy Mini forward kinematics"),
    )
});

// analytical_kinematics.SLEEP_HEAD_POSE, FK's initial guess.
#[rustfmt::skip]
const SLEEP_HEAD_POSE: Pose = [
    0.911, 0.004, 0.413, -0.021,
    -0.004, 1.0, -0.001, 0.001,
    -0.413, -0.001, 0.911, -0.044,
    0.0, 0.0, 0.0, 1.0,
];
const FIRST_ITERATIONS: usize = 20;
const ITERATIONS: usize = 3;
// Python retries forever; a bound turns a stuck solve into a dropped buffer.
const MAX_RETRIES: usize = 10;

struct State {
    kin: Kinematics,
    first: bool,
}

pub struct Fk {
    state: Mutex<State>,
    head_z_offset: f64,
}

impl Fk {
    fn reset(&self, state: &mut State, guess: &Pose) {
        let mut t = Matrix4::from_row_slice(guess);
        t[(2, 3)] += self.head_z_offset;
        state.kin.reset_forward_kinematics(t);
    }

    /// AnalyticalKinematics.fk; None if the head never comes out upright.
    fn solve(&self, state: &mut State, joints: &[f64]) -> Option<Pose> {
        let iterations = if state.first {
            FIRST_ITERATIONS
        } else {
            ITERATIONS
        };
        state.first = false;
        let mut body_yaw = joints[0];
        let mut stewart = joints[1..7].to_vec();
        for _ in 0..MAX_RETRIES {
            let mut t = Matrix4::identity();
            for _ in 0..iterations {
                t = state
                    .kin
                    .forward_kinematics(stewart.clone(), Some(body_yaw));
            }
            let mut pose: Pose = [0.0; 16];
            for (i, v) in pose.iter_mut().enumerate() {
                *v = t[(i / 4, i % 4)];
            }
            let upright = from_matrix(rotation(&pose))
                .map(|r| as_euler_xyz(&r))
                .is_some_and(|[roll, pitch, _]| {
                    roll.abs().to_degrees() <= 90.0 && pitch.abs().to_degrees() <= 90.0
                });
            if upright {
                pose[11] -= self.head_z_offset;
                return Some(pose);
            }
            gst::warning!(CAT, imp = self, "Head is not upright, recomputing FK");
            body_yaw += 0.001;
            stewart.iter_mut().for_each(|j| *j += 0.001);
            self.reset(state, &IDENTITY);
        }
        None
    }
}

#[glib::object_subclass]
impl ObjectSubclass for Fk {
    const NAME: &'static str = "GstReachyFk";
    type Type = super::Fk;
    type ParentType = gst_base::BaseTransform;

    fn new() -> Self {
        let (kin, head_z_offset) = load();
        let fk = Self {
            state: Mutex::new(State { kin, first: true }),
            head_z_offset,
        };
        fk.reset(&mut fk.state.lock().unwrap(), &SLEEP_HEAD_POSE);
        fk
    }
}

impl ObjectImpl for Fk {}

impl GstObjectImpl for Fk {}

impl ElementImpl for Fk {
    fn metadata() -> Option<&'static gst::subclass::ElementMetadata> {
        static ELEMENT_METADATA: LazyLock<gst::subclass::ElementMetadata> = LazyLock::new(|| {
            gst::subclass::ElementMetadata::new(
                "Reachy Mini forward kinematics",
                "Filter/Converter/Robotics",
                "Converts motor joint positions into head pose, body yaw and antennas",
                "Pollen Robotics",
            )
        });

        Some(&*ELEMENT_METADATA)
    }

    fn pad_templates() -> &'static [gst::PadTemplate] {
        static PAD_TEMPLATES: LazyLock<Vec<gst::PadTemplate>> = LazyLock::new(|| {
            let src = gst::Caps::new_empty_simple(TARGET_CAPS);
            let sink = gst::Caps::new_empty_simple(JOINTS_CAPS);
            vec![
                gst::PadTemplate::new(
                    "src",
                    gst::PadDirection::Src,
                    gst::PadPresence::Always,
                    &src,
                )
                .unwrap(),
                gst::PadTemplate::new(
                    "sink",
                    gst::PadDirection::Sink,
                    gst::PadPresence::Always,
                    &sink,
                )
                .unwrap(),
            ]
        });

        PAD_TEMPLATES.as_ref()
    }
}

impl BaseTransformImpl for Fk {
    const MODE: gst_base::subclass::BaseTransformMode =
        gst_base::subclass::BaseTransformMode::NeverInPlace;
    const PASSTHROUGH_ON_SAME_CAPS: bool = false;
    const TRANSFORM_IP_ON_PASSTHROUGH: bool = false;

    fn transform_caps(
        &self,
        direction: gst::PadDirection,
        _caps: &gst::Caps,
        filter: Option<&gst::Caps>,
    ) -> Option<gst::Caps> {
        let other_caps = gst::Caps::new_empty_simple(match direction {
            gst::PadDirection::Sink => TARGET_CAPS,
            _ => JOINTS_CAPS,
        });
        Some(match filter {
            Some(filter) => filter.intersect_with_mode(&other_caps, gst::CapsIntersectMode::First),
            None => other_caps,
        })
    }

    // Fixed-size records: BaseTransform sizes output buffers from these.
    fn unit_size(&self, caps: &gst::Caps) -> Option<usize> {
        let s = caps.structure(0)?;
        let len = if s.has_name(TARGET_CAPS) {
            TARGET_LEN
        } else {
            JOINTS_LEN
        };
        Some(len * size_of::<f64>())
    }

    fn transform(
        &self,
        inbuf: &gst::Buffer,
        outbuf: &mut gst::BufferRef,
    ) -> Result<gst::FlowSuccess, gst::FlowError> {
        let inmap = inbuf.map_readable().map_err(|_| {
            gst::element_imp_error!(self, gst::CoreError::Failed, ["Failed to map input buffer"]);
            gst::FlowError::Error
        })?;
        let joints = from_bytes(&inmap);
        if joints.len() != JOINTS_LEN {
            gst::element_imp_error!(
                self,
                gst::StreamError::Format,
                [
                    "Joints buffer holds {} values, expected {}",
                    joints.len(),
                    JOINTS_LEN
                ]
            );
            return Err(gst::FlowError::Error);
        }

        let Some(pose) = self.solve(&mut self.state.lock().unwrap(), &joints) else {
            gst::warning!(
                CAT,
                imp = self,
                "No upright head pose, dropping {:?}",
                inbuf
            );
            return Ok(gst_base::BASE_TRANSFORM_FLOW_DROPPED);
        };
        let mut target = [0.0; TARGET_LEN];
        target[..16].copy_from_slice(&pose);
        target[16] = joints[0];
        target[17..].copy_from_slice(&joints[7..]);

        let mut outmap = outbuf.map_writable().map_err(|_| {
            gst::element_imp_error!(
                self,
                gst::CoreError::Failed,
                ["Failed to map output buffer"]
            );
            gst::FlowError::Error
        })?;
        outmap.copy_from_slice(&to_bytes(&target));
        Ok(gst::FlowSuccess::Ok)
    }
}
