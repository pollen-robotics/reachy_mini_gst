// SPDX-License-Identifier: Apache-2.0

//! Head/antenna targets in, motor joint goals out.
//!
//! Mirrors the daemon's `AnalyticalKinematics.ik`: with automatic body yaw
//! (the default) the body turns to keep the head within reach; without it
//! (set_automatic_body_yaw false) the body stays at the target's yaw.

use std::sync::{LazyLock, Mutex};

use gst::glib;
use gst::prelude::*;
use gst::subclass::prelude::*;
use gst_base::subclass::prelude::*;
use nalgebra::Matrix4;
use reachy_mini_rust_kinematics::Kinematics;

use crate::kinematics::load;
use crate::{JOINTS_CAPS, JOINTS_LEN, TARGET_CAPS, TARGET_LEN, from_bytes, to_bytes};

static CAT: LazyLock<gst::DebugCategory> = LazyLock::new(|| {
    gst::DebugCategory::new(
        "reachyik",
        gst::DebugColorFlags::empty(),
        Some("Reachy Mini inverse kinematics"),
    )
});

// Same values as the daemon's AnalyticalKinematics.ik.
const MAX_RELATIVE_YAW_DEG: f64 = 65.0;
const MAX_BODY_YAW_DEG: f64 = 160.0;

/// None when the pose is out of reach (IK yields NaN).
fn solve(
    kin: &mut Kinematics,
    head_z_offset: f64,
    automatic_body_yaw: bool,
    target: &[f64],
) -> Option<[f64; JOINTS_LEN]> {
    let mut pose = Matrix4::from_row_slice(&target[..16]);
    pose[(2, 3)] += head_z_offset;
    let joints = if automatic_body_yaw {
        kin.inverse_kinematics_safe(
            pose,
            Some(target[16]),
            Some(MAX_RELATIVE_YAW_DEG.to_radians()),
            Some(MAX_BODY_YAW_DEG.to_radians()),
        )
    } else {
        let mut joints = vec![target[16]];
        joints.extend(kin.inverse_kinematics(pose, Some(target[16])));
        joints
    };
    if joints.iter().any(|j| j.is_nan()) {
        return None;
    }
    let mut out = [0.0; JOINTS_LEN];
    out[..7].copy_from_slice(&joints);
    out[7..].copy_from_slice(&target[17..]);
    Some(out)
}

pub struct Ik {
    kin: Mutex<Kinematics>,
    head_z_offset: f64,
    automatic_body_yaw: Mutex<bool>,
}

#[glib::object_subclass]
impl ObjectSubclass for Ik {
    const NAME: &'static str = "GstReachyIk";
    type Type = super::Ik;
    type ParentType = gst_base::BaseTransform;

    fn new() -> Self {
        let (kin, head_z_offset) = load();
        Self {
            kin: Mutex::new(kin),
            head_z_offset,
            automatic_body_yaw: Mutex::new(true),
        }
    }
}

impl ObjectImpl for Ik {
    fn properties() -> &'static [glib::ParamSpec] {
        static PROPERTIES: LazyLock<Vec<glib::ParamSpec>> = LazyLock::new(|| {
            vec![
                glib::ParamSpecBoolean::builder("automatic-body-yaw")
                    .nick("Automatic body yaw")
                    .blurb("Turn the body to keep the head within reach, else keep the target's body yaw")
                    .default_value(true)
                    .mutable_playing()
                    .build(),
            ]
        });
        PROPERTIES.as_ref()
    }

    fn set_property(&self, _id: usize, value: &glib::Value, pspec: &glib::ParamSpec) {
        match pspec.name() {
            "automatic-body-yaw" => {
                *self.automatic_body_yaw.lock().unwrap() =
                    value.get().expect("type checked upstream")
            }
            _ => unimplemented!(),
        }
    }

    fn property(&self, _id: usize, pspec: &glib::ParamSpec) -> glib::Value {
        match pspec.name() {
            "automatic-body-yaw" => self.automatic_body_yaw.lock().unwrap().to_value(),
            _ => unimplemented!(),
        }
    }
}

impl GstObjectImpl for Ik {}

impl ElementImpl for Ik {
    fn metadata() -> Option<&'static gst::subclass::ElementMetadata> {
        static ELEMENT_METADATA: LazyLock<gst::subclass::ElementMetadata> = LazyLock::new(|| {
            gst::subclass::ElementMetadata::new(
                "Reachy Mini inverse kinematics",
                "Filter/Converter/Robotics",
                "Converts head pose, body yaw and antenna targets into motor goals",
                "Pollen Robotics",
            )
        });

        Some(&*ELEMENT_METADATA)
    }

    fn pad_templates() -> &'static [gst::PadTemplate] {
        static PAD_TEMPLATES: LazyLock<Vec<gst::PadTemplate>> = LazyLock::new(|| {
            let caps = gst::Caps::new_empty_simple(JOINTS_CAPS);
            let src_pad_template = gst::PadTemplate::new(
                "src",
                gst::PadDirection::Src,
                gst::PadPresence::Always,
                &caps,
            )
            .unwrap();

            let caps = gst::Caps::new_empty_simple(TARGET_CAPS);
            let sink_pad_template = gst::PadTemplate::new(
                "sink",
                gst::PadDirection::Sink,
                gst::PadPresence::Always,
                &caps,
            )
            .unwrap();

            vec![src_pad_template, sink_pad_template]
        });

        PAD_TEMPLATES.as_ref()
    }
}

impl BaseTransformImpl for Ik {
    const MODE: gst_base::subclass::BaseTransformMode =
        gst_base::subclass::BaseTransformMode::NeverInPlace;
    const PASSTHROUGH_ON_SAME_CAPS: bool = false;
    const TRANSFORM_IP_ON_PASSTHROUGH: bool = false;

    fn transform_caps(
        &self,
        direction: gst::PadDirection,
        caps: &gst::Caps,
        filter: Option<&gst::Caps>,
    ) -> Option<gst::Caps> {
        let other_caps = gst::Caps::new_empty_simple(match direction {
            gst::PadDirection::Sink => JOINTS_CAPS,
            _ => TARGET_CAPS,
        });

        gst::debug!(
            CAT,
            imp = self,
            "Transformed caps from {} to {} in direction {:?}",
            caps,
            other_caps,
            direction
        );

        if let Some(filter) = filter {
            Some(filter.intersect_with_mode(&other_caps, gst::CapsIntersectMode::First))
        } else {
            Some(other_caps)
        }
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
        let target = from_bytes(&inmap);
        if target.len() != TARGET_LEN {
            gst::element_imp_error!(
                self,
                gst::StreamError::Format,
                [
                    "Target buffer holds {} values, expected {}",
                    target.len(),
                    TARGET_LEN
                ]
            );
            return Err(gst::FlowError::Error);
        }

        let automatic = *self.automatic_body_yaw.lock().unwrap();
        let Some(joints) = solve(
            &mut self.kin.lock().unwrap(),
            self.head_z_offset,
            automatic,
            &target,
        ) else {
            // The daemon keeps the previous goal on IK failure; dropping does the same.
            gst::warning!(
                CAT,
                imp = self,
                "Head pose out of reach, dropping {:?}",
                inbuf
            );
            return Ok(gst_base::BASE_TRANSFORM_FLOW_DROPPED);
        };

        let mut outmap = outbuf.map_writable().map_err(|_| {
            gst::element_imp_error!(
                self,
                gst::CoreError::Failed,
                ["Failed to map output buffer"]
            );
            gst::FlowError::Error
        })?;
        outmap.copy_from_slice(&to_bytes(&joints));
        Ok(gst::FlowSuccess::Ok)
    }
}
