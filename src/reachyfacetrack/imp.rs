// SPDX-License-Identifier: Apache-2.0

//! Face detections in, head targets out at 50 Hz: the daemon's head tracking.
//!
//! Ports reachy_mini's `vision/face_tracking.py` (Tracker, the adaptive
//! center filter, to_observation) and `Backend.set_tracking_face` /
//! `step_head_tracking`. Like the daemon, detection and control run apart:
//!
//! - each video frame (with `yunettensordec`'s faces) runs the tracker and
//!   the center filter and leaves the latest observation;
//! - a 50 Hz task on the pipeline clock is the control tick: it takes the
//!   latest observation, aims at the nose with `look_at_image_pose` plus a
//!   15 degree pitch trim, recenters 2 s after the face is lost, eases the
//!   aim 15% toward the target, and pushes one target stamped with the tick
//!   time. Camera rate and inference stalls never slow the output down.
//!
//! Nothing is pushed until a first face gives a target; the aim then starts
//! from the latest measured pose, as Python's starts from the current head
//! pose. A flush on the video pad starts tracking over (no face, no aim). Each frame posts a `reachyfacetrack-face` element message with what
//! was seen (`detected`; `x`, `y` the filtered nose in [-1, 1] and `roll`
//! the eye line when it was; `captured`, the frame's running time): the
//! daemon's `get_tracked_face`.
//!
//! The look-at starts from the head pose when the frame was captured, as in
//! reachy_mini #1396: frames are 50-150 ms old when a tick takes them, and
//! the head may have turned meanwhile. That pose is the measured one from
//! the `pose` pad (`reachyminisrc ! reachyfk`), kept for a second and
//! interpolated at capture time; buffer PTS and tick times share the running
//! time. Without poses, faces aren't projected.
//!
//! A sound leads the head where no face does: the `sound` pad takes the mic
//! array's direction of arrival (reachydoasrc), and speech from outside the
//! camera's view (more than ~34 degrees aside: straight ahead is also where
//! the robot hears its own speaker) becomes a level look toward it, in the
//! world, from the head pose when it was heard, once it has lasted 400 ms
//! from one direction (claps and taps, flagged as speech too, rarely do).
//! It applies while no face has been seen for a second, so a voice turns
//! the head toward a face the camera can't see yet; a face always wins.
//! Like a lost face, it lets the head recenter 2 s after it was last heard.

use std::collections::VecDeque;
use std::sync::{LazyLock, Mutex};

use gst::glib;
use gst::prelude::*;
use gst::subclass::prelude::*;
use gst_analytics::prelude::*;
use nalgebra::{Matrix3, Vector3};

use crate::camera::{
    CALIBRATION_SIZE, Calibration, Intrinsics, intrinsics_for_size, undistort_point,
};
use crate::pose::{
    IDENTITY, INIT_ANTENNAS, Pose, as_euler_xyz, compose, from_euler_xyz, from_matrix,
    linear_pose_interpolation, look_at_world_pose, rotation,
};
use crate::ticker::{self, Tick, Ticker};
use crate::{DOA_CAPS, DOA_LEN, TARGET_CAPS, TARGET_LEN, from_bytes};

static CAT: LazyLock<gst::DebugCategory> = LazyLock::new(|| {
    gst::DebugCategory::new(
        "reachyfacetrack",
        gst::DebugColorFlags::empty(),
        Some("Reachy Mini face tracking"),
    )
});

// Backend constants.
const PITCH_TRIM_DEG: f64 = 15.0; // reachy_mini #1399
const AIM_ALPHA: f64 = 0.15;
const TICK: gst::ClockTime = gst::ClockTime::from_mseconds(20);
const LOST_TIMEOUT: gst::ClockTime = gst::ClockTime::from_seconds(2);
// A face seen this recently keeps the head: sounds are ignored.
const FACE_FIRST: gst::ClockTime = gst::ClockTime::from_seconds(1);
// Speech leads once it has lasted this long, every reading within AGREE_RAD
// of the first: talking does (a word lasts 0.15 to 0.45 s, steady), a clap or a
// tap, which the array also flags as speech, mostly doesn't (shorter, or its
// direction jumps). Measured on a Wireless.
const SUSTAIN: gst::ClockTime = gst::ClockTime::from_mseconds(400);
const AGREE_RAD: f64 = 0.35;
// Within this of straight ahead the camera sees, and it is where the robot
// hears its own speaker, whichever way the head points: only speech from
// further aside leads.
const IN_VIEW_RAD: f64 = 0.6;
// How far back head poses are kept to find the one at capture.
const POSE_HISTORY: gst::ClockTime = gst::ClockTime::from_seconds(1);

/// face_detector.Face, in pixels.
#[derive(Debug, Clone, Copy, Default)]
struct Face {
    bbox: [f64; 4],
    nose: [f64; 2],
    /// to_observation's roll: the eye line's angle, if both eyes were found.
    roll: Option<f64>,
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
fn look_at_image_pose(u: f64, v: f64, camera: &Camera, world_from_head: &Pose) -> Pose {
    let (x, y) = undistort_point(u, v, &camera.k, &camera.distortion);
    let ray_world = rotation(world_from_head) * head_from_camera() * Vector3::new(x, y, 1.0);
    look_at_world_pose(ray_world)
}

#[derive(Debug, Clone)]
struct Settings {
    calibration: Calibration,
    crop_scale: f64,
    pitch_trim_deg: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            calibration: Calibration::default(),
            crop_scale: 1.0,
            pitch_trim_deg: PITCH_TRIM_DEG,
        }
    }
}

/// The camera model for the negotiated frame size.
#[derive(Debug, Clone)]
struct Camera {
    size: (f64, f64),
    k: Intrinsics,
    distortion: Vec<f64>,
    pitch_trim: f64,
}

/// Detection side: what each video frame updates.
#[derive(Default)]
struct Detection {
    camera: Option<Camera>,
    tracker: Tracker,
    filter: CenterFilter,
    /// The video's segment, to turn frame PTS into running time.
    segment: gst::FormattedSegment<gst::ClockTime>,
    /// The latest observation not yet taken by a tick.
    pending: Option<Observation>,
    eos: bool,
}

/// One frame's outcome: the filtered nose center (None without the
/// tracked face) and the frame's capture time, as running time.
#[derive(Debug, Clone, Copy)]
struct Observation {
    center: Option<[f64; 2]>,
    captured: Option<gst::ClockTime>,
}

/// Control side: what the 50 Hz tick owns.
#[derive(Default)]
struct Control {
    /// None until the first target, as Python's `_tracking_aim`.
    aim: Option<Pose>,
    target: Option<Pose>,
    last_seen: Option<gst::ClockTime>,
    /// The last sound's direction, as a world yaw, and when it was heard.
    sound: Option<(f64, gst::ClockTime)>,
    /// The speech run under way: its first reading (angle in the head's
    /// frame) and when it started.
    speech: Option<(f64, gst::ClockTime)>,
}

/// The pose at time `t` in a (time, pose) history, interpolated between
/// entries; the oldest if `t` is older, the latest if `t` is after the last.
fn pose_at(history: &VecDeque<(gst::ClockTime, Pose)>, t: gst::ClockTime) -> Option<Pose> {
    match history.iter().position(|&(time, _)| time > t) {
        Some(0) => Some(history[0].1),
        Some(i) => {
            let ((t0, a), (t1, b)) = (history[i - 1], history[i]);
            let alpha = (t - t0).nseconds() as f64 / (t1 - t0).nseconds() as f64;
            linear_pose_interpolation(&a, &b, alpha, false)
        }
        None => history.back().map(|&(_, pose)| pose),
    }
}

/// Appends and drops what is older than POSE_HISTORY, keeping one entry
/// older than the window to interpolate at its edge.
fn remember(history: &mut VecDeque<(gst::ClockTime, Pose)>, t: gst::ClockTime, pose: Pose) {
    history.push_back((t, pose));
    while history.len() > 2 && t.saturating_sub(history[1].0) > POSE_HISTORY {
        history.pop_front();
    }
}

/// Measured head poses from the `pose` pad.
#[derive(Default)]
struct Measured {
    segment: gst::FormattedSegment<gst::ClockTime>,
    history: VecDeque<(gst::ClockTime, Pose)>,
    /// The `sound` pad's, to place each reading on the same timeline.
    sound_segment: gst::FormattedSegment<gst::ClockTime>,
}

impl Control {
    /// step_head_tracking at tick time `now`, with the latest observation,
    /// the measured head pose at its capture and the latest measured one.
    /// Ok(None) while there is no target yet; Err on a degenerate pose.
    fn step(
        &mut self,
        observation: Option<Observation>,
        measured: Option<Pose>,
        latest: Option<Pose>,
        now: gst::ClockTime,
        camera: Option<Camera>,
    ) -> Result<Option<Pose>, ()> {
        // set_tracking_face, from the head pose when the frame was captured,
        // not now: the head may have turned since, and using the current pose
        // counts that turn twice (reachy_mini #1396).
        if let (Some(obs), Some(camera), Some(head)) = (observation, camera, measured)
            && let Some(center) = obs.center
        {
            let (w, h) = camera.size;
            let u = (center[0] + 1.0) * 0.5 * (w - 1.0).max(1.0);
            let v = (center[1] + 1.0) * 0.5 * (h - 1.0).max(1.0);
            let look = look_at_image_pose(u, v, &camera, &head);
            let [roll, pitch, yaw] = as_euler_xyz(&from_matrix(rotation(&look)).ok_or(())?);
            let trimmed = from_euler_xyz(roll, pitch + camera.pitch_trim, yaw);
            self.target = Some(compose(&trimmed, [look[3], look[7], look[11]]));
            self.last_seen = Some(now);
        }
        let face_recent = self
            .last_seen
            .is_some_and(|seen| now.saturating_sub(seen) < FACE_FIRST);
        if !face_recent
            && let Some((yaw, heard)) = self.sound
            && now.saturating_sub(heard) < LOST_TIMEOUT
        {
            self.target = Some(compose(&from_euler_xyz(0.0, 0.0, yaw), [0.0; 3]));
        }
        // Whichever led last, a face or a sound, the head recenters after it.
        let led = self.last_seen.max(self.sound.map(|(_, heard)| heard));
        if led.is_some_and(|t| now.saturating_sub(t) >= LOST_TIMEOUT) {
            self.target = Some(IDENTITY);
        }
        let Some(target) = self.target else {
            return Ok(None);
        };
        let from = self.aim.or(latest).unwrap_or(IDENTITY);
        let aim = linear_pose_interpolation(&from, &target, AIM_ALPHA, false).ok_or(())?;
        self.aim = Some(aim);
        Ok(Some(aim))
    }
}

pub struct FaceTrack {
    sinkpad: gst::Pad,
    posepad: gst::Pad,
    soundpad: gst::Pad,
    srcpad: gst::Pad,
    settings: Mutex<Settings>,
    detection: Mutex<Detection>,
    measured: Mutex<Measured>,
    control: Mutex<Control>,
    ticker: Ticker,
    /// face, nose, right-eye, left-eye.
    quarks: [glib::Quark; 4],
}

impl FaceTrack {
    /// Faces and their noses from yunettensordec's relation meta.
    fn faces(&self, buffer: &gst::BufferRef) -> Vec<Face> {
        let [face_q, nose_q, right_q, left_q] = self.quarks;
        let Some(meta) = buffer.meta::<gst_analytics::AnalyticsRelationMeta>() else {
            return Vec::new();
        };
        let mut faces = Vec::new();
        for od in meta.iter::<gst_analytics::AnalyticsODMtd>() {
            if od.obj_type() != Some(face_q) {
                continue;
            }
            let Ok(l) = od.location() else { continue };
            let point = |q: glib::Quark| {
                meta.iter_direct_related::<gst_analytics::AnalyticsODMtd>(
                    od.id(),
                    gst_analytics::RelTypes::CONTAIN,
                )
                .find(|p| p.obj_type() == Some(q))
                .and_then(|p| p.location().ok())
                .map(|l| [f64::from(l.x), f64::from(l.y)])
            };
            let Some(nose) = point(nose_q) else {
                gst::warning!(CAT, imp = self, "Face without a nose, ignored");
                continue;
            };
            let roll = point(right_q)
                .zip(point(left_q))
                .map(|(r, l)| (l[1] - r[1]).atan2(l[0] - r[0]));
            faces.push(Face {
                bbox: [l.x.into(), l.y.into(), l.w.into(), l.h.into()],
                nose,
                roll,
            });
        }
        faces
    }

    /// The detector thread's per-frame work in face_tracking.FaceTracker.
    fn sink_chain(
        &self,
        pad: &gst::Pad,
        buffer: gst::Buffer,
    ) -> Result<gst::FlowSuccess, gst::FlowError> {
        gst::log!(CAT, obj = pad, "Handling buffer {:?}", buffer);
        let faces = self.faces(&buffer);
        let mut d = self.detection.lock().unwrap();
        let (w, h) = d.camera.as_ref().ok_or(gst::FlowError::NotNegotiated)?.size;
        let tracked = d.tracker.select(&faces, w, h);
        if tracked.is_none() && !d.tracker.has_target() {
            d.filter.reset();
        }
        let center = tracked.map(|face| d.filter.update(face.center(w, h)));
        let captured = d.segment.to_running_time(buffer.pts());
        d.pending = Some(Observation { center, captured });
        gst::trace!(
            CAT,
            imp = self,
            "{} faces, tracking {:?}",
            faces.len(),
            d.tracker.center
        );
        drop(d);
        // set_tracking_face's FaceTarget, for the application.
        let mut s = gst::Structure::builder("reachyfacetrack-face")
            .field("detected", center.is_some())
            .field("captured", captured.unwrap_or(gst::ClockTime::ZERO));
        if let Some([x, y]) = center {
            s = s.field("x", x).field("y", y);
            if let Some(roll) = tracked.and_then(|f| f.roll) {
                s = s.field("roll", roll);
            }
        }
        let _ = self.obj().post_message(
            gst::message::Element::builder(s.build())
                .src(&*self.obj())
                .build(),
        );
        Ok(gst::FlowSuccess::Ok)
    }

    /// Measured head poses (reachyfk's output), kept by running time.
    fn pose_chain(&self, buffer: gst::Buffer) -> Result<gst::FlowSuccess, gst::FlowError> {
        let map = buffer.map_readable().map_err(|_| gst::FlowError::Error)?;
        let values = from_bytes(&map);
        if values.len() != TARGET_LEN {
            gst::element_imp_error!(
                self,
                gst::StreamError::Format,
                [
                    "Pose buffer holds {} values, expected {}",
                    values.len(),
                    TARGET_LEN
                ]
            );
            return Err(gst::FlowError::Error);
        }
        let mut m = self.measured.lock().unwrap();
        let Some(t) = m.segment.to_running_time(buffer.pts()) else {
            gst::warning!(CAT, imp = self, "Pose without a running time, ignored");
            return Ok(gst::FlowSuccess::Ok);
        };
        let pose: Pose = values[..16].try_into().unwrap();
        remember(&mut m.history, t, pose);
        Ok(gst::FlowSuccess::Ok)
    }

    /// The pose stream ends here: none of its events go downstream.
    fn pose_event(&self, pad: &gst::Pad, event: gst::Event) -> bool {
        gst::log!(CAT, obj = pad, "Handling event {:?}", event);
        if let gst::EventView::Segment(e) = event.view() {
            match e.segment().downcast_ref::<gst::ClockTime>() {
                Some(segment) => self.measured.lock().unwrap().segment = segment.clone(),
                None => gst::warning!(CAT, imp = self, "Pose segment not in time"),
            }
        }
        true
    }

    fn set_video_caps(&self, caps: &gst::CapsRef) -> bool {
        let Ok(info) = gst_video::VideoInfo::from_caps(caps) else {
            gst::error!(CAT, imp = self, "Invalid video caps {}", caps);
            return false;
        };
        let settings = self.settings.lock().unwrap().clone();
        let (w, h) = (f64::from(info.width()), f64::from(info.height()));
        let k = intrinsics_for_size(&settings.calibration, settings.crop_scale, w, h);
        gst::info!(
            CAT,
            imp = self,
            "Tracking on a {}x{} image: {:?}, D {:?}",
            w,
            h,
            k,
            settings.calibration.distortion
        );
        self.detection.lock().unwrap().camera = Some(Camera {
            size: (w, h),
            k,
            distortion: settings.calibration.distortion,
            pitch_trim: settings.pitch_trim_deg.to_radians(),
        });
        true
    }

    fn sink_event(&self, pad: &gst::Pad, event: gst::Event) -> bool {
        use gst::EventView;

        gst::log!(CAT, obj = pad, "Handling event {:?}", event);
        match event.view() {
            EventView::Caps(c) => self.set_video_caps(c.caps()),
            // The video's stream and timeline don't describe the control stream.
            EventView::Segment(e) => {
                match e.segment().downcast_ref::<gst::ClockTime>() {
                    Some(segment) => self.detection.lock().unwrap().segment = segment.clone(),
                    None => gst::warning!(
                        CAT,
                        imp = self,
                        "Video segment not in time, capture times unknown"
                    ),
                }
                true
            }
            EventView::StreamStart(_) => true,
            EventView::FlushStart(_) => true,
            // A fresh start, as Python's new FaceTracker on each enable: the
            // tracked face, its filter and the aim go; the camera and the
            // measured poses stay.
            EventView::FlushStop(_) => {
                {
                    let mut d = self.detection.lock().unwrap();
                    d.tracker = Tracker::default();
                    d.filter.reset();
                    d.pending = None;
                }
                *self.control.lock().unwrap() = Control::default();
                gst::debug!(CAT, imp = self, "Flushed: tracking starts over");
                true
            }
            EventView::Eos(_) => {
                // The tick task forwards it, so the pipeline ends with -e.
                self.detection.lock().unwrap().eos = true;
                true
            }
            _ => gst::Pad::event_default(pad, Some(&*self.obj()), event),
        }
    }

    /// The direction of arrival (reachydoasrc's `[angle, speech]`): speech
    /// from `angle` in the head's frame (sound_doa.py's [sin, cos, 0]) is
    /// kept as the world yaw it points to, from the head pose when heard.
    fn sound_chain(&self, buffer: gst::Buffer) -> Result<gst::FlowSuccess, gst::FlowError> {
        let map = buffer.map_readable().map_err(|_| gst::FlowError::Error)?;
        let values = from_bytes(&map);
        let &[angle, speech] = values.as_slice() else {
            gst::element_imp_error!(
                self,
                gst::StreamError::Format,
                [
                    "DoA buffer holds {} values, expected {}",
                    values.len(),
                    DOA_LEN
                ]
            );
            return Err(gst::FlowError::Error);
        };
        let heard = {
            let m = self.measured.lock().unwrap();
            m.sound_segment
                .to_running_time(buffer.pts())
                .and_then(|t| Some((t, pose_at(&m.history, t)?)))
        };
        let Some((t, head)) = heard else {
            gst::debug!(
                CAT,
                imp = self,
                "DoA without a time or a head pose, ignored"
            );
            return Ok(gst::FlowSuccess::Ok);
        };
        let mut control = self.control.lock().unwrap();
        // Exactly 0 (or pi): the array has no estimate (it reads 0 through
        // silences, now and then with speech flagged). Within IN_VIEW_RAD of
        // straight ahead the camera sees, and it is where the robot hears
        // its own speaker, whichever way the head points. Either ends a run.
        let aside = angle > 0.0
            && angle < std::f64::consts::PI
            && (angle - std::f64::consts::FRAC_PI_2).abs() >= IN_VIEW_RAD;
        if speech < 0.5 || !aside {
            control.speech = None;
            return Ok(gst::FlowSuccess::Ok);
        }
        let started = match control.speech {
            Some((first, at)) if (angle - first).abs() < AGREE_RAD => at,
            _ => {
                control.speech = Some((angle, t));
                return Ok(gst::FlowSuccess::Ok);
            }
        };
        if t.saturating_sub(started) < SUSTAIN {
            return Ok(gst::FlowSuccess::Ok);
        }
        let d = rotation(&head) * Vector3::new(angle.sin(), angle.cos(), 0.0);
        // The array can't tell front from back: never a look behind.
        let yaw =
            d.y.atan2(d.x)
                .clamp(-std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2);
        gst::debug!(
            CAT,
            imp = self,
            "Speech at {:.2} rad: yaw {:.2}",
            angle,
            yaw
        );
        control.sound = Some((yaw, t));
        Ok(gst::FlowSuccess::Ok)
    }

    /// The DoA stream ends here: its segment is all that matters.
    fn sound_event(&self, pad: &gst::Pad, event: gst::Event) -> bool {
        gst::log!(CAT, obj = pad, "Handling event {:?}", event);
        if let gst::EventView::Segment(e) = event.view() {
            match e.segment().downcast_ref::<gst::ClockTime>() {
                Some(segment) => self.measured.lock().unwrap().sound_segment = segment.clone(),
                None => gst::warning!(CAT, imp = self, "DoA segment not in time"),
            }
        }
        true
    }

    /// The control tick, on the src pad's task.
    fn tick(&self) {
        self.ticker
            .run(self.obj().upcast_ref(), &self.srcpad, |now| {
                if self.detection.lock().unwrap().eos {
                    // The video ended: so does the control stream, so -e works.
                    return Tick::Eos;
                }
                let (observation, frame) = {
                    let mut d = self.detection.lock().unwrap();
                    (d.pending.take(), d.camera.clone())
                };
                let (measured, latest) = {
                    let m = self.measured.lock().unwrap();
                    let at_capture = observation
                        .and_then(|o| o.captured)
                        .and_then(|t| pose_at(&m.history, t));
                    (at_capture, m.history.back().map(|&(_, pose)| pose))
                };
                let step =
                    self.control
                        .lock()
                        .unwrap()
                        .step(observation, measured, latest, now, frame);
                let aim = match step {
                    Ok(Some(aim)) => aim,
                    // No face yet: the head stays the application's.
                    Ok(None) => return Tick::Skip,
                    Err(()) => {
                        gst::element_imp_error!(
                            self,
                            gst::StreamError::Failed,
                            ["Degenerate head pose"]
                        );
                        return Tick::Error;
                    }
                };
                let mut target = vec![0.0; TARGET_LEN];
                target[..16].copy_from_slice(&aim);
                target[17..].copy_from_slice(&INIT_ANTENNAS);
                Tick::Push(target)
            });
    }
}

#[glib::object_subclass]
impl ObjectSubclass for FaceTrack {
    const NAME: &'static str = "GstReachyFaceTrack";
    type Type = super::FaceTrack;
    type ParentType = gst::Element;

    fn with_class(klass: &Self::Class) -> Self {
        let templ = klass.pad_template("sink").unwrap();
        let sinkpad = gst::Pad::builder_from_template(&templ)
            .chain_function(|pad, parent, buffer| {
                FaceTrack::catch_panic_pad_function(
                    parent,
                    || Err(gst::FlowError::Error),
                    |t| t.sink_chain(pad, buffer),
                )
            })
            .event_function(|pad, parent, event| {
                FaceTrack::catch_panic_pad_function(parent, || false, |t| t.sink_event(pad, event))
            })
            .build();

        let templ = klass.pad_template("pose").unwrap();
        let posepad = gst::Pad::builder_from_template(&templ)
            .chain_function(|_pad, parent, buffer| {
                FaceTrack::catch_panic_pad_function(
                    parent,
                    || Err(gst::FlowError::Error),
                    |t| t.pose_chain(buffer),
                )
            })
            .event_function(|pad, parent, event| {
                FaceTrack::catch_panic_pad_function(parent, || false, |t| t.pose_event(pad, event))
            })
            .build();

        let templ = klass.pad_template("sound").unwrap();
        let soundpad = gst::Pad::builder_from_template(&templ)
            .chain_function(|_pad, parent, buffer| {
                FaceTrack::catch_panic_pad_function(
                    parent,
                    || Err(gst::FlowError::Error),
                    |t| t.sound_chain(buffer),
                )
            })
            .event_function(|pad, parent, event| {
                FaceTrack::catch_panic_pad_function(parent, || false, |t| t.sound_event(pad, event))
            })
            .build();

        let templ = klass.pad_template("src").unwrap();
        let srcpad = gst::Pad::builder_from_template(&templ)
            .activatemode_function(|pad, parent, mode, active| {
                FaceTrack::catch_panic_pad_function(
                    parent,
                    || Err(gst::loggable_error!(CAT, "Panic activating src pad")),
                    |t| {
                        let imp = t.ref_counted();
                        t.ticker.activate(pad, mode, active, move || imp.tick())
                    },
                )
            })
            .query_function(|pad, parent, query| {
                FaceTrack::catch_panic_pad_function(
                    parent,
                    || false,
                    |t| ticker::query(pad, t.obj().upcast_ref(), query),
                )
            })
            .build();

        Self {
            sinkpad,
            posepad,
            soundpad,
            srcpad,
            settings: Mutex::default(),
            detection: Mutex::default(),
            measured: Mutex::default(),
            control: Mutex::default(),
            ticker: Ticker::new(TICK),
            quarks: ["face", "nose", "right-eye", "left-eye"].map(glib::Quark::from_str),
        }
    }
}

impl ObjectImpl for FaceTrack {
    fn properties() -> &'static [glib::ParamSpec] {
        static PROPERTIES: LazyLock<Vec<glib::ParamSpec>> = LazyLock::new(|| {
            let doubles = |name: &str, nick: &str, blurb: &str| {
                gst::ParamSpecArray::builder(name)
                    .nick(nick)
                    .blurb(blurb)
                    .element_spec(&glib::ParamSpecDouble::builder("value").build())
                    .mutable_ready()
                    .build()
            };
            vec![
                doubles(
                    "camera-matrix",
                    "Camera matrix",
                    "CameraSpecs.K: 3x3 intrinsics, row-major, at the calibration size. Default: the Wireless's",
                ),
                doubles(
                    "distortion",
                    "Distortion",
                    "CameraSpecs.D: OpenCV distortion coefficients, up to 14. Default: the Wireless's 12",
                ),
                glib::ParamSpecUInt::builder("calibration-width")
                    .nick("Calibration width")
                    .blurb(
                        "Image width the camera matrix refers to (camera_utils._CALIBRATION_SIZE)",
                    )
                    .minimum(1)
                    .default_value(CALIBRATION_SIZE.0)
                    .mutable_ready()
                    .build(),
                glib::ParamSpecUInt::builder("calibration-height")
                    .nick("Calibration height")
                    .blurb(
                        "Image height the camera matrix refers to (camera_utils._CALIBRATION_SIZE)",
                    )
                    .minimum(1)
                    .default_value(CALIBRATION_SIZE.1)
                    .mutable_ready()
                    .build(),
                glib::ParamSpecDouble::builder("crop-scale")
                    .nick("Crop scale")
                    .blurb(
                        "Camera mode crop factor (CameraResolution's 4th value, 1.0 at 1280x720)",
                    )
                    .minimum(0.1)
                    .maximum(10.0)
                    .default_value(1.0)
                    .mutable_ready()
                    .build(),
                glib::ParamSpecDouble::builder("pitch-trim")
                    .nick("Pitch trim")
                    .blurb("Degrees added to the look-at pitch, positive looks lower (reachy_mini #1399)")
                    .minimum(-45.0)
                    .maximum(45.0)
                    .default_value(PITCH_TRIM_DEG)
                    .mutable_ready()
                    .build(),
            ]
        });

        PROPERTIES.as_ref()
    }

    fn set_property(&self, _id: usize, value: &glib::Value, pspec: &glib::ParamSpec) {
        let mut settings = self.settings.lock().unwrap();
        let doubles = || -> Vec<f64> {
            let array: gst::Array = value.get().expect("type checked upstream");
            array.iter().filter_map(|v| v.get::<f64>().ok()).collect()
        };
        match pspec.name() {
            "camera-matrix" => match doubles().try_into() {
                Ok(k) => settings.calibration.k = k,
                Err(v) => gst::warning!(
                    CAT,
                    imp = self,
                    "camera-matrix needs 9 values, got {:?}: ignored",
                    v
                ),
            },
            "distortion" => {
                let d = doubles();
                if d.len() <= 14 {
                    settings.calibration.distortion = d;
                } else {
                    gst::warning!(
                        CAT,
                        imp = self,
                        "distortion takes at most 14 values, got {}: ignored",
                        d.len()
                    );
                }
            }
            "calibration-width" => {
                settings.calibration.size.0 = value.get().expect("type checked upstream")
            }
            "calibration-height" => {
                settings.calibration.size.1 = value.get().expect("type checked upstream")
            }
            "crop-scale" => settings.crop_scale = value.get().expect("type checked upstream"),
            "pitch-trim" => settings.pitch_trim_deg = value.get().expect("type checked upstream"),
            _ => unimplemented!(),
        }
    }

    fn property(&self, _id: usize, pspec: &glib::ParamSpec) -> glib::Value {
        let settings = self.settings.lock().unwrap();
        let array = |v: &[f64]| gst::Array::new(v.iter().copied()).to_value();
        match pspec.name() {
            "camera-matrix" => array(&settings.calibration.k),
            "distortion" => array(&settings.calibration.distortion),
            "calibration-width" => settings.calibration.size.0.to_value(),
            "calibration-height" => settings.calibration.size.1.to_value(),
            "crop-scale" => settings.crop_scale.to_value(),
            "pitch-trim" => settings.pitch_trim_deg.to_value(),
            _ => unimplemented!(),
        }
    }

    fn constructed(&self) {
        self.parent_constructed();

        let obj = self.obj();
        obj.add_pad(&self.sinkpad).unwrap();
        obj.add_pad(&self.posepad).unwrap();
        obj.add_pad(&self.soundpad).unwrap();
        obj.add_pad(&self.srcpad).unwrap();
    }
}

impl GstObjectImpl for FaceTrack {}

impl ElementImpl for FaceTrack {
    fn metadata() -> Option<&'static gst::subclass::ElementMetadata> {
        static ELEMENT_METADATA: LazyLock<gst::subclass::ElementMetadata> = LazyLock::new(|| {
            gst::subclass::ElementMetadata::new(
                "Reachy Mini face tracking",
                "Filter/Analyzer/Robotics",
                "Turns face detections into 50 Hz head targets that look at the tracked face",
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

            let caps = gst::Caps::new_empty_simple(TARGET_CAPS);
            let pose_pad_template = gst::PadTemplate::new(
                "pose",
                gst::PadDirection::Sink,
                gst::PadPresence::Always,
                &caps,
            )
            .unwrap();

            let caps = gst::Caps::new_empty_simple(DOA_CAPS);
            let sound_pad_template = gst::PadTemplate::new(
                "sound",
                gst::PadDirection::Sink,
                gst::PadPresence::Always,
                &caps,
            )
            .unwrap();

            vec![
                src_pad_template,
                sink_pad_template,
                pose_pad_template,
                sound_pad_template,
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
                *self.detection.lock().unwrap() = Detection::default();
                *self.measured.lock().unwrap() = Measured::default();
                *self.control.lock().unwrap() = Control::default();
            }
            // Don't leave the task blocked on a tick that PAUSED will never reach.
            gst::StateChange::PlayingToPaused => self.ticker.unschedule(false),
            _ => (),
        }
        let success = self.parent_change_state(transition)?;
        Ok(ticker::no_preroll(transition, success))
    }
}
