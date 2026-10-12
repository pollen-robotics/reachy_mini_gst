// SPDX-License-Identifier: Apache-2.0

//! Resamples targets onto a fixed-rate grid, like the daemon's move player.
//!
//! Each grid time is evaluated as `RecordedMove.evaluate` does: the two
//! surrounding frames (`bisect_right` semantics), linear antennas and body
//! yaw, and `linear_pose_interpolation` for the head (geodesic slerp through
//! the rotation vector, linear translation), all from the line-for-line
//! ports in `pose.rs`, so the output matches the Python player to float
//! precision.

use std::sync::{LazyLock, Mutex};

use crate::pose::linear_pose_interpolation;
use crate::{TARGET_CAPS, TARGET_LEN, from_bytes, to_bytes};
use gst::glib;
use gst::prelude::*;
use gst::subclass::prelude::*;

static CAT: LazyLock<gst::DebugCategory> = LazyLock::new(|| {
    gst::DebugCategory::new(
        "reachyinterp",
        gst::DebugColorFlags::empty(),
        Some("Reachy Mini target interpolator"),
    )
});

// The daemon's control loop writes the motors at 50 Hz.
const DEFAULT_RATE: u32 = 50;

type Target = [f64; TARGET_LEN];

fn lerp(v0: f64, v1: f64, alpha: f64) -> f64 {
    v0 + alpha * (v1 - v0)
}

/// RecordedMove.evaluate between two frames. None on a degenerate rotation.
fn interpolate(a: &Target, b: &Target, alpha: f64) -> Option<Target> {
    let head = linear_pose_interpolation(&a[..16], &b[..16], alpha, false)?;
    let mut out = [0.0; TARGET_LEN];
    out[..16].copy_from_slice(&head);
    for i in 16..TARGET_LEN {
        out[i] = lerp(a[i], b[i], alpha);
    }
    Some(out)
}

struct Settings {
    rate: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Self { rate: DEFAULT_RATE }
    }
}

#[derive(Default)]
struct State {
    prev: Option<(gst::ClockTime, Target)>,
    // Index of the next grid point to output.
    next: u64,
}

pub struct Interp {
    sinkpad: gst::Pad,
    srcpad: gst::Pad,
    settings: Mutex<Settings>,
    state: Mutex<State>,
}

impl Interp {
    fn grid(&self, k: u64) -> gst::ClockTime {
        let rate = u64::from(self.settings.lock().unwrap().rate);
        gst::ClockTime::from_nseconds(k * 1_000_000_000 / rate)
    }

    fn make_buffer(&self, pts: gst::ClockTime, target: &Target) -> gst::Buffer {
        let rate = u64::from(self.settings.lock().unwrap().rate);
        let mut buffer = gst::Buffer::from_mut_slice(to_bytes(target));
        let buffer_ref = buffer.get_mut().unwrap();
        buffer_ref.set_pts(pts);
        buffer_ref.set_duration(gst::ClockTime::from_nseconds(1_000_000_000 / rate));
        buffer
    }

    fn degenerate(&self) -> gst::FlowError {
        gst::element_imp_error!(
            self,
            gst::StreamError::Format,
            ["Head pose is not a rotation (determinant <= 0)"]
        );
        gst::FlowError::Error
    }

    fn sink_chain(
        &self,
        pad: &gst::Pad,
        buffer: gst::Buffer,
    ) -> Result<gst::FlowSuccess, gst::FlowError> {
        gst::log!(CAT, obj = pad, "Handling buffer {:?}", buffer);
        let Some(pts) = buffer.pts() else {
            gst::element_imp_error!(self, gst::StreamError::Format, ["Target without PTS"]);
            return Err(gst::FlowError::Error);
        };
        let map = buffer.map_readable().map_err(|_| {
            gst::element_imp_error!(self, gst::CoreError::Failed, ["Failed to map buffer"]);
            gst::FlowError::Error
        })?;
        let target: Target = from_bytes(&map).try_into().map_err(|v: Vec<f64>| {
            gst::element_imp_error!(
                self,
                gst::StreamError::Format,
                [
                    "Target buffer holds {} values, expected {}",
                    v.len(),
                    TARGET_LEN
                ]
            );
            gst::FlowError::Error
        })?;

        let mut state = self.state.lock().unwrap();
        let mut out = Vec::new();
        if let Some((tp, prev)) = state.prev {
            if pts < tp {
                gst::element_imp_error!(self, gst::StreamError::Format, ["PTS went backwards"]);
                return Err(gst::FlowError::Error);
            }
            // Grid points in [tp, pts): bisect_right puts them between prev
            // and this frame. Equal timestamps emit nothing, so the later
            // duplicate becomes prev, as bisect_right picks it.
            loop {
                let t = self.grid(state.next);
                if t >= pts {
                    break;
                }
                // Grid points before the first frame hold it (alpha clamps to 0).
                let alpha = (t.saturating_sub(tp).nseconds() as f64 / (pts - tp).nseconds() as f64)
                    .clamp(0.0, 1.0);
                let target = interpolate(&prev, &target, alpha).ok_or_else(|| self.degenerate())?;
                out.push(self.make_buffer(t, &target));
                state.next += 1;
            }
        }
        state.prev = Some((pts, target));
        drop(state);

        for buffer in out {
            self.srcpad.push(buffer)?;
        }
        Ok(gst::FlowSuccess::Ok)
    }

    /// Outputs the last frame at its own time, so the move ends on it.
    fn drain(&self) -> Result<gst::FlowSuccess, gst::FlowError> {
        let Some((pts, last)) = self.state.lock().unwrap().prev.take() else {
            return Ok(gst::FlowSuccess::Ok);
        };
        // Same orthonormalisation as every other output.
        let last = interpolate(&last, &last, 0.0).ok_or_else(|| self.degenerate())?;
        self.srcpad.push(self.make_buffer(pts, &last))
    }

    fn sink_event(&self, pad: &gst::Pad, event: gst::Event) -> bool {
        use gst::EventView;

        gst::log!(CAT, obj = pad, "Handling event {:?}", event);
        match event.view() {
            EventView::FlushStop(_) => {
                *self.state.lock().unwrap() = State::default();
            }
            EventView::Eos(_) => {
                if let Err(err) = self.drain() {
                    gst::debug!(CAT, obj = pad, "Draining stopped: {:?}", err);
                }
            }
            _ => (),
        }
        gst::Pad::event_default(pad, Some(&*self.obj()), event)
    }
}

#[glib::object_subclass]
impl ObjectSubclass for Interp {
    const NAME: &'static str = "GstReachyInterp";
    type Type = super::Interp;
    type ParentType = gst::Element;

    fn with_class(klass: &Self::Class) -> Self {
        let templ = klass.pad_template("sink").unwrap();
        let sinkpad = gst::Pad::builder_from_template(&templ)
            .chain_function(|pad, parent, buffer| {
                Interp::catch_panic_pad_function(
                    parent,
                    || Err(gst::FlowError::Error),
                    |interp| interp.sink_chain(pad, buffer),
                )
            })
            .event_function(|pad, parent, event| {
                Interp::catch_panic_pad_function(
                    parent,
                    || false,
                    |interp| interp.sink_event(pad, event),
                )
            })
            .flags(gst::PadFlags::PROXY_CAPS | gst::PadFlags::PROXY_ALLOCATION)
            .build();

        let templ = klass.pad_template("src").unwrap();
        let srcpad = gst::Pad::builder_from_template(&templ)
            .flags(gst::PadFlags::PROXY_CAPS | gst::PadFlags::PROXY_ALLOCATION)
            .build();

        Self {
            sinkpad,
            srcpad,
            settings: Mutex::default(),
            state: Mutex::default(),
        }
    }
}

impl ObjectImpl for Interp {
    fn properties() -> &'static [glib::ParamSpec] {
        static PROPERTIES: LazyLock<Vec<glib::ParamSpec>> = LazyLock::new(|| {
            vec![
                glib::ParamSpecUInt::builder("rate")
                    .nick("Rate")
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
        match pspec.name() {
            "rate" => {
                self.settings.lock().unwrap().rate = value.get().expect("type checked upstream")
            }
            _ => unimplemented!(),
        }
    }

    fn property(&self, _id: usize, pspec: &glib::ParamSpec) -> glib::Value {
        match pspec.name() {
            "rate" => self.settings.lock().unwrap().rate.to_value(),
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

impl GstObjectImpl for Interp {}

impl ElementImpl for Interp {
    fn metadata() -> Option<&'static gst::subclass::ElementMetadata> {
        static ELEMENT_METADATA: LazyLock<gst::subclass::ElementMetadata> = LazyLock::new(|| {
            gst::subclass::ElementMetadata::new(
                "Reachy Mini target interpolator",
                "Filter/Robotics",
                "Resamples head and antenna targets to a fixed rate, like the daemon's move player",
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
        gst::trace!(CAT, imp = self, "Changing state {:?}", transition);

        if matches!(
            transition,
            gst::StateChange::ReadyToPaused | gst::StateChange::PausedToReady
        ) {
            *self.state.lock().unwrap() = State::default();
        }

        self.parent_change_state(transition)
    }
}
