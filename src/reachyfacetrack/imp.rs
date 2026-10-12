// SPDX-License-Identifier: Apache-2.0

//! Face detections in, head targets out: the daemon's head tracking.
//!
//! Ports reachy_mini's `vision/face_tracking.py` (Tracker, the adaptive
//! center filter, to_observation) and `Backend.set_tracking_face` /
//! `step_head_tracking`: follow one face, aim the head at its nose with
//! `look_at_image_pose` plus a 15 degree pitch trim, ease the aim toward that
//! target, and recenter 2 s after the face is lost. Reads the faces that
//! `yunettensordec` attaches; outputs one target per video frame.
//!
//! Two differences from the daemon, until there is FK of measured joints:
//! the look-at starts from the last commanded aim, not the measured head
//! pose, and the 15% per 20 ms tick easing is applied per frame as
//! 1 - 0.85^(dt / 20 ms), the same for a fixed target.

use std::sync::{LazyLock, Mutex};

use gst::glib;
use gst::prelude::*;
use gst::subclass::prelude::*;
use gst_analytics::prelude::*;
use gst_base::subclass::prelude::*;
use nalgebra::{Matrix3, Vector3};

use crate::camera::{DISTORTION, Intrinsics, intrinsics_for_size, undistort_point};
use crate::pose::{
    IDENTITY, Pose, as_euler_xyz, compose, from_euler_xyz, from_matrix, linear_pose_interpolation,
    look_at_world_pose, rotation,
};
use crate::{TARGET_CAPS, TARGET_LEN, to_bytes};

static CAT: LazyLock<gst::DebugCategory> = LazyLock::new(|| {
    gst::DebugCategory::new(
        "reachyfacetrack",
        gst::DebugColorFlags::empty(),
        Some("Reachy Mini face tracking"),
    )
});

// Backend constants.
const PITCH_TRIM_DEG: f64 = 15.0;
const AIM_ALPHA_PER_TICK: f64 = 0.15;
const TICK_S: f64 = 0.02;
const LOST_TIMEOUT: gst::ClockTime = gst::ClockTime::from_seconds(2);
const INIT_ANTENNAS: [f64; 2] = [-0.1745, 0.1745];

/// face_detector.Face, in pixels.
#[derive(Debug, Clone, Copy, Default)]
struct Face {
    bbox: [f64; 4],
    nose: [f64; 2],
}

impl Face {
    fn area(&self) -> f64 {
        self.bbox[2] * self.bbox[3]
    }

    /// The nose normalized to [-1, 1]: aiming at the eyes looks slightly above.
    fn center(&self, w: f64, h: f64) -> [f64; 2] {
        [
            self.nose[0] / (w - 1.0).max(1.0) * 2.0 - 1.0,
            self.nose[1] / (h - 1.0).max(1.0) * 2.0 - 1.0,
        ]
    }
}

fn dist2(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)
}

/// face_tracking.Tracker: acquire the largest, follow the nearest, drop after misses.
#[derive(Default)]
struct Tracker {
    center: Option<[f64; 2]>,
    misses: u32,
}

impl Tracker {
    const MIN_AREA_FRAC: f64 = 0.003;
    const MAX_JUMP: f64 = 0.5;
    const MAX_MISSES: u32 = 20;

    fn select(&mut self, faces: &[Face], w: f64, h: f64) -> Option<Face> {
        let face = match self.center {
            None => {
                // max() keeps the first of equals, as Python's does.
                let face = faces
                    .iter()
                    .copied()
                    .reduce(|a, b| if b.area() > a.area() { b } else { a })?;
                (face.area() >= Self::MIN_AREA_FRAC * w * h).then_some(face)
            }
            Some(center) => {
                let face = faces.iter().copied().min_by(|a, b| {
                    dist2(a.center(w, h), center).total_cmp(&dist2(b.center(w, h), center))
                })?;
                (dist2(face.center(w, h), center) <= Self::MAX_JUMP.powi(2)).then_some(face)
            }
        };
        match face {
            Some(face) => {
                self.center = Some(face.center(w, h));
                self.misses = 0;
            }
            None => {
                self.misses += 1;
                if self.misses > Self::MAX_MISSES {
                    self.center = None;
                }
            }
        }
        face
    }

    fn has_target(&self) -> bool {
        self.center.is_some()
    }
}

/// face_tracking._AdaptiveCenterFilter.
#[derive(Default)]
struct CenterFilter {
    value: Option<[f64; 2]>,
    previous_input: Option<[f64; 2]>,
}

impl CenterFilter {
    const ALPHA: f64 = 0.3;
    const FAST_ALPHA: f64 = 0.6;
    const MOVEMENT_THRESHOLD: f64 = 0.15;
    const DEAD_ZONE: f64 = 0.02;

    fn update(&mut self, center: [f64; 2]) -> [f64; 2] {
        let (Some(value), Some(previous)) = (self.value, self.previous_input) else {
            self.value = Some(center);
            self.previous_input = Some(center);
            return center;
        };
        let movement = dist2(center, previous).sqrt();
        self.previous_input = Some(center);
        let delta = [center[0] - value[0], center[1] - value[1]];
        if dist2(delta, [0.0, 0.0]).sqrt() < Self::DEAD_ZONE {
            return value;
        }
        let alpha = if movement > Self::MOVEMENT_THRESHOLD {
            Self::FAST_ALPHA
        } else {
            Self::ALPHA
        };
        let filtered = [value[0] + alpha * delta[0], value[1] + alpha * delta[1]];
        self.value = Some(filtered);
        filtered
    }

    fn reset(&mut self) {
        *self = Self::default();
    }
}

/// look_at.DEFAULT_HEAD_TO_CAMERA_TRANSFORM's rotation: optical axes to head axes.
fn head_from_camera() -> Matrix3<f64> {
    Matrix3::new(0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0)
}

/// look_at.look_at_image_pose with the default camera mounting.
fn look_at_image_pose(u: f64, v: f64, k: &Intrinsics, world_from_head: &Pose) -> Pose {
    let (x, y) = undistort_point(u, v, k, &DISTORTION);
    let ray_world = rotation(world_from_head) * head_from_camera() * Vector3::new(x, y, 1.0);
    look_at_world_pose(ray_world)
}

#[derive(Debug, Clone, Copy, Default)]
struct Settings {
    image_width: u32,
    image_height: u32,
    crop_scale: f64,
}

struct State {
    size: Option<(f64, f64)>,
    intrinsics: Option<Intrinsics>,
    tracker: Tracker,
    filter: CenterFilter,
    aim: Pose,
    target: Option<Pose>,
    last_seen: Option<gst::ClockTime>,
    previous_pts: Option<gst::ClockTime>,
}

impl Default for State {
    fn default() -> Self {
        Self {
            size: None,
            intrinsics: None,
            tracker: Tracker::default(),
            filter: CenterFilter::default(),
            aim: IDENTITY,
            target: None,
            last_seen: None,
            previous_pts: None,
        }
    }
}

impl State {
    /// One frame of set_tracking_face then step_head_tracking.
    fn step(&mut self, faces: &[Face], pts: gst::ClockTime, dt: f64) -> Option<()> {
        let (w, h) = self.size?;
        let k = self.intrinsics?;
        let tracked = self.tracker.select(faces, w, h);
        if tracked.is_none() && !self.tracker.has_target() {
            self.filter.reset();
        }
        if let Some(face) = tracked {
            let center = self.filter.update(face.center(w, h));
            let u = (center[0] + 1.0) * 0.5 * (w - 1.0).max(1.0);
            let v = (center[1] + 1.0) * 0.5 * (h - 1.0).max(1.0);
            let look = look_at_image_pose(u, v, &k, &self.aim);
            let [roll, pitch, yaw] = as_euler_xyz(&from_matrix(rotation(&look))?);
            let trimmed = from_euler_xyz(roll, pitch + PITCH_TRIM_DEG.to_radians(), yaw);
            self.target = Some(compose(&trimmed, [look[3], look[7], look[11]]));
            self.last_seen = Some(pts);
        }
        if self
            .last_seen
            .is_some_and(|seen| pts.saturating_sub(seen) >= LOST_TIMEOUT)
        {
            self.target = Some(IDENTITY);
        }
        if let Some(target) = self.target {
            let alpha = 1.0 - (1.0 - AIM_ALPHA_PER_TICK).powf(dt / TICK_S);
            self.aim = linear_pose_interpolation(&self.aim, &target, alpha, false)?;
        }
        Some(())
    }
}

pub struct FaceTrack {
    settings: Mutex<Settings>,
    state: Mutex<State>,
    quarks: [glib::Quark; 2],
}

impl FaceTrack {
    /// Faces and their noses from yunettensordec's relation meta.
    fn faces(&self, buffer: &gst::BufferRef) -> Vec<Face> {
        let [face_q, nose_q] = self.quarks;
        let Some(meta) = buffer.meta::<gst_analytics::AnalyticsRelationMeta>() else {
            return Vec::new();
        };
        let mut faces = Vec::new();
        for od in meta.iter::<gst_analytics::AnalyticsODMtd>() {
            if od.obj_type() != Some(face_q) {
                continue;
            }
            let Ok(l) = od.location() else { continue };
            let nose = meta
                .iter_direct_related::<gst_analytics::AnalyticsODMtd>(
                    od.id(),
                    gst_analytics::RelTypes::CONTAIN,
                )
                .find(|p| p.obj_type() == Some(nose_q))
                .and_then(|p| p.location().ok());
            let Some(nose) = nose else {
                gst::warning!(CAT, imp = self, "Face without a nose, ignored");
                continue;
            };
            faces.push(Face {
                bbox: [l.x.into(), l.y.into(), l.w.into(), l.h.into()],
                nose: [nose.x.into(), nose.y.into()],
            });
        }
        faces
    }
}

#[glib::object_subclass]
impl ObjectSubclass for FaceTrack {
    const NAME: &'static str = "GstReachyFaceTrack";
    type Type = super::FaceTrack;
    type ParentType = gst_base::BaseTransform;

    fn new() -> Self {
        Self {
            settings: Mutex::new(Settings {
                crop_scale: 1.0,
                ..Settings::default()
            }),
            state: Mutex::default(),
            quarks: [glib::Quark::from_str("face"), glib::Quark::from_str("nose")],
        }
    }
}

impl ObjectImpl for FaceTrack {
    fn properties() -> &'static [glib::ParamSpec] {
        static PROPERTIES: LazyLock<Vec<glib::ParamSpec>> = LazyLock::new(|| {
            vec![
                glib::ParamSpecUInt::builder("image-width")
                    .nick("Image width")
                    .blurb("Width of the camera image within the frame, before padding. 0: the frame width")
                    .mutable_ready()
                    .build(),
                glib::ParamSpecUInt::builder("image-height")
                    .nick("Image height")
                    .blurb("Height of the camera image within the frame, before padding. 0: the frame height")
                    .mutable_ready()
                    .build(),
                glib::ParamSpecDouble::builder("crop-scale")
                    .nick("Crop scale")
                    .blurb("Camera mode crop factor (CameraResolution's 4th value, 1.0 at 1280x720)")
                    .minimum(0.1)
                    .maximum(10.0)
                    .default_value(1.0)
                    .mutable_ready()
                    .build(),
            ]
        });

        PROPERTIES.as_ref()
    }

    fn set_property(&self, _id: usize, value: &glib::Value, pspec: &glib::ParamSpec) {
        let mut settings = self.settings.lock().unwrap();
        match pspec.name() {
            "image-width" => settings.image_width = value.get().expect("type checked upstream"),
            "image-height" => settings.image_height = value.get().expect("type checked upstream"),
            "crop-scale" => settings.crop_scale = value.get().expect("type checked upstream"),
            _ => unimplemented!(),
        }
    }

    fn property(&self, _id: usize, pspec: &glib::ParamSpec) -> glib::Value {
        let settings = self.settings.lock().unwrap();
        match pspec.name() {
            "image-width" => settings.image_width.to_value(),
            "image-height" => settings.image_height.to_value(),
            "crop-scale" => settings.crop_scale.to_value(),
            _ => unimplemented!(),
        }
    }
}

impl GstObjectImpl for FaceTrack {}

impl ElementImpl for FaceTrack {
    fn metadata() -> Option<&'static gst::subclass::ElementMetadata> {
        static ELEMENT_METADATA: LazyLock<gst::subclass::ElementMetadata> = LazyLock::new(|| {
            gst::subclass::ElementMetadata::new(
                "Reachy Mini face tracking",
                "Filter/Analyzer/Robotics",
                "Turns face detections into head targets that look at the tracked face",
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
            let caps = gst::Caps::builder("video/x-raw").build();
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

    fn change_state(
        &self,
        transition: gst::StateChange,
    ) -> Result<gst::StateChangeSuccess, gst::StateChangeError> {
        if transition == gst::StateChange::ReadyToPaused {
            *self.state.lock().unwrap() = State::default();
        }
        self.parent_change_state(transition)
    }
}

impl BaseTransformImpl for FaceTrack {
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
        let other_caps = match direction {
            gst::PadDirection::Sink => gst::Caps::new_empty_simple(TARGET_CAPS),
            _ => gst::Caps::builder("video/x-raw").build(),
        };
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

    fn transform_size(
        &self,
        _direction: gst::PadDirection,
        _caps: &gst::Caps,
        _size: usize,
        _othercaps: &gst::Caps,
    ) -> Option<usize> {
        Some(TARGET_LEN * size_of::<f64>())
    }

    fn set_caps(&self, incaps: &gst::Caps, _outcaps: &gst::Caps) -> Result<(), gst::LoggableError> {
        let info = gst_video::VideoInfo::from_caps(incaps)
            .map_err(|_| gst::loggable_error!(CAT, "Invalid video caps {}", incaps))?;
        let settings = *self.settings.lock().unwrap();
        let or_frame = |v: u32, frame: u32| if v == 0 { frame } else { v };
        let w = f64::from(or_frame(settings.image_width, info.width()));
        let h = f64::from(or_frame(settings.image_height, info.height()));
        let mut state = self.state.lock().unwrap();
        state.size = Some((w, h));
        state.intrinsics = Some(intrinsics_for_size(settings.crop_scale, w, h));
        gst::info!(
            CAT,
            imp = self,
            "Tracking on a {}x{} image: {:?}",
            w,
            h,
            state.intrinsics
        );
        Ok(())
    }

    // The video's metas don't describe the targets.
    fn transform_meta<'a>(
        &self,
        _outbuf: &mut gst::BufferRef,
        _meta: gst::MetaRef<'a, gst::Meta>,
        _inbuf: &'a gst::BufferRef,
    ) -> bool {
        false
    }

    fn transform(
        &self,
        inbuf: &gst::Buffer,
        outbuf: &mut gst::BufferRef,
    ) -> Result<gst::FlowSuccess, gst::FlowError> {
        let Some(pts) = inbuf.pts() else {
            gst::element_imp_error!(self, gst::StreamError::Format, ["Video frame without PTS"]);
            return Err(gst::FlowError::Error);
        };
        let faces = self.faces(inbuf);

        let mut state = self.state.lock().unwrap();
        let dt = match state.previous_pts {
            Some(previous) => pts.saturating_sub(previous),
            None => inbuf.duration().unwrap_or(gst::ClockTime::ZERO),
        };
        state.previous_pts = Some(pts);
        state
            .step(&faces, pts, dt.nseconds() as f64 / 1e9)
            .ok_or(gst::FlowError::NotNegotiated)?;
        let mut target = [0.0; TARGET_LEN];
        target[..16].copy_from_slice(&state.aim);
        target[17..].copy_from_slice(&INIT_ANTENNAS);
        gst::trace!(
            CAT,
            imp = self,
            "{} faces, tracking {:?}",
            faces.len(),
            state.tracker.center
        );
        drop(state);

        let mut map = outbuf.map_writable().map_err(|_| gst::FlowError::Error)?;
        map.copy_from_slice(&to_bytes(&target));
        Ok(gst::FlowSuccess::Ok)
    }
}
