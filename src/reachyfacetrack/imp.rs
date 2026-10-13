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
//! The look-at starts from the head pose when the frame was captured, as in
//! reachy_mini #1396: frames are 50-150 ms old when a tick takes them, and
//! the head may have turned meanwhile. That pose is the measured one from
//! the `pose` pad (`reachyminisrc ! reachyfk`), interpolated at capture time;
//! with nothing on that pad, the commanded aim at capture time. Both keep a
//! one second history; buffer PTS and tick times share the running time.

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
    IDENTITY, Pose, as_euler_xyz, compose, from_euler_xyz, from_matrix, linear_pose_interpolation,
    look_at_world_pose, rotation,
};
use crate::{TARGET_CAPS, TARGET_LEN, from_bytes, to_bytes};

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
// How far back head poses are kept to find the one at capture.
const POSE_HISTORY: gst::ClockTime = gst::ClockTime::from_seconds(1);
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
struct Control {
    aim: Pose,
    /// (tick time, aim sent) for the last POSE_HISTORY, oldest first.
    history: VecDeque<(gst::ClockTime, Pose)>,
    target: Option<Pose>,
    last_seen: Option<gst::ClockTime>,
    next_tick: u64,
    started: bool,
    clock_id: Option<gst::SingleShotClockId>,
    flushing: bool,
}

impl Default for Control {
    fn default() -> Self {
        Self {
            aim: IDENTITY,
            history: VecDeque::from([(gst::ClockTime::ZERO, IDENTITY)]),
            target: None,
            last_seen: None,
            next_tick: 1,
            started: false,
            clock_id: None,
            flushing: false,
        }
    }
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
}

impl Control {
    /// step_head_tracking at tick time `now`, with the latest observation.
    /// `measured` is the measured head pose at the observation's capture, if any.
    fn step(
        &mut self,
        observation: Option<Observation>,
        measured: Option<Pose>,
        now: gst::ClockTime,
        camera: Option<Camera>,
    ) -> Option<Pose> {
        if let (Some(obs), Some(camera)) = (observation, camera)
            && let (Some(center), Some(captured)) = (obs.center, obs.captured)
        {
            // set_tracking_face, from the head pose when the frame was
            // captured, not now: the head may have turned since, and using
            // the current pose counts that turn twice (reachy_mini #1396).
            let head = match measured {
                Some(pose) => pose,
                None => pose_at(&self.history, captured)?,
            };
            let (w, h) = camera.size;
            let u = (center[0] + 1.0) * 0.5 * (w - 1.0).max(1.0);
            let v = (center[1] + 1.0) * 0.5 * (h - 1.0).max(1.0);
            let look = look_at_image_pose(u, v, &camera, &head);
            let [roll, pitch, yaw] = as_euler_xyz(&from_matrix(rotation(&look))?);
            let trimmed = from_euler_xyz(roll, pitch + camera.pitch_trim, yaw);
            self.target = Some(compose(&trimmed, [look[3], look[7], look[11]]));
            self.last_seen = Some(now);
        }
        if self
            .last_seen
            .is_some_and(|seen| now.saturating_sub(seen) >= LOST_TIMEOUT)
        {
            self.target = Some(IDENTITY);
        }
        if let Some(target) = self.target {
            self.aim = linear_pose_interpolation(&self.aim, &target, AIM_ALPHA, false)?;
        }
        remember(&mut self.history, now, self.aim);
        Some(self.aim)
    }
}

pub struct FaceTrack {
    sinkpad: gst::Pad,
    posepad: gst::Pad,
    srcpad: gst::Pad,
    settings: Mutex<Settings>,
    detection: Mutex<Detection>,
    measured: Mutex<Measured>,
    control: Mutex<Control>,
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
            EventView::FlushStart(_) | EventView::FlushStop(_) => true,
            EventView::Eos(_) => {
                // The tick task forwards it, so the pipeline ends with -e.
                self.detection.lock().unwrap().eos = true;
                true
            }
            _ => gst::Pad::event_default(pad, Some(&*self.obj()), event),
        }
    }

    /// The control tick, on the src pad's task.
    fn tick(&self) {
        let obj = self.obj();
        if self.detection.lock().unwrap().eos {
            gst::debug!(CAT, imp = self, "Video ended, ending the control stream");
            self.srcpad.push_event(gst::event::Eos::new());
            let _ = self.srcpad.pause_task();
            return;
        }
        let clock = obj.clock();
        let base_time = obj.base_time();
        let (Some(clock), Some(base_time), gst::State::Playing) =
            (clock, base_time, obj.current_state())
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
        let now = TICK * control.next_tick;
        let id = clock.new_single_shot_id(base_time + now);
        control.clock_id = Some(id.clone());
        drop(control);

        let (wait, _jitter) = id.wait();
        let mut control = self.control.lock().unwrap();
        control.clock_id = None;
        if wait == Err(gst::ClockError::Unscheduled) || control.flushing {
            return;
        }
        let (observation, frame) = {
            let mut d = self.detection.lock().unwrap();
            (d.pending.take(), d.camera.clone())
        };
        let measured = observation.and_then(|o| o.captured).and_then(|t| {
            let m = self.measured.lock().unwrap();
            pose_at(&m.history, t)
        });
        let Some(aim) = control.step(observation, measured, now, frame) else {
            drop(control);
            gst::element_imp_error!(self, gst::StreamError::Failed, ["Degenerate head pose"]);
            let _ = self.srcpad.pause_task();
            return;
        };
        // Like the daemon's loop, a late tick is not replayed: resume from now.
        let late_by = clock.time().saturating_sub(base_time).saturating_sub(now);
        control.next_tick += 1 + late_by.nseconds() / TICK.nseconds();
        drop(control);

        let mut target = [0.0; TARGET_LEN];
        target[..16].copy_from_slice(&aim);
        target[17..].copy_from_slice(&INIT_ANTENNAS);
        let mut buffer = gst::Buffer::from_mut_slice(to_bytes(&target));
        let b = buffer.get_mut().unwrap();
        b.set_pts(now);
        b.set_duration(TICK);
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

        let templ = klass.pad_template("src").unwrap();
        let srcpad = gst::Pad::builder_from_template(&templ)
            .activatemode_function(|pad, parent, mode, active| {
                FaceTrack::catch_panic_pad_function(
                    parent,
                    || Err(gst::loggable_error!(CAT, "Panic activating src pad")),
                    |t| t.src_activatemode(pad, mode, active),
                )
            })
            .query_function(|pad, parent, query| {
                FaceTrack::catch_panic_pad_function(parent, || false, |t| t.src_query(pad, query))
            })
            .build();

        Self {
            sinkpad,
            posepad,
            srcpad,
            settings: Mutex::default(),
            detection: Mutex::default(),
            measured: Mutex::default(),
            control: Mutex::default(),
            quarks: [glib::Quark::from_str("face"), glib::Quark::from_str("nose")],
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

            vec![src_pad_template, sink_pad_template, pose_pad_template]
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
