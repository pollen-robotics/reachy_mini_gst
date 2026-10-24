// SPDX-License-Identifier: Apache-2.0

//! IMU readings in, the same with the head's orientation out: ahrs'
//! Madgwick filter (`updateIMU`, gain 0.033), as Pollen's bmi088 library
//! runs it for the daemon (scripts/imu_ref.py). Steps by the time between
//! buffer timestamps, where Python assumed the nominal 20 ms; the first
//! buffer steps by its duration.

use std::sync::{LazyLock, Mutex};

use gst::glib;
use gst::prelude::*;
use gst::subclass::prelude::*;
use gst_base::subclass::prelude::*;

use crate::{IMU_CAPS, IMU_LEN, IMU_ORIENTATION_CAPS, IMU_ORIENTATION_LEN, from_bytes, to_bytes};

static CAT: LazyLock<gst::DebugCategory> = LazyLock::new(|| {
    gst::DebugCategory::new(
        "reachymadgwick",
        gst::DebugColorFlags::empty(),
        Some("Reachy Mini IMU orientation"),
    )
});

/// ahrs' Madgwick gain for an IMU without magnetometer.
const DEFAULT_GAIN: f64 = 0.033;
/// The step when nothing tells it: the control loop's period.
const DEFAULT_DT: f64 = 0.02;

fn mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

fn norm<const N: usize>(v: [f64; N]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// ahrs.filters.Madgwick.updateIMU, line for line: `gyr` in rad/s, `acc` in
/// any unit (normalised). A zero gyro keeps `q`; a zero accel skips the
/// correction.
pub(crate) fn update(q: [f64; 4], gyr: [f64; 3], acc: [f64; 3], dt: f64, gain: f64) -> [f64; 4] {
    if norm(gyr) == 0.0 {
        return q;
    }
    let q = q.map(|v| v / norm(q));
    let mut dq = mul(q, [0.0, gyr[0], gyr[1], gyr[2]]).map(|v| 0.5 * v);
    let a_norm = norm(acc);
    if a_norm > 0.0 {
        let a = acc.map(|v| v / a_norm);
        let [w, x, y, z] = q;
        let f = [
            2.0 * (x * z - w * y) - a[0],
            2.0 * (w * x + y * z) - a[1],
            2.0 * (0.5 - x * x - y * y) - a[2],
        ];
        if norm(f) > 0.0 {
            let j = [
                [-2.0 * y, 2.0 * z, -2.0 * w, 2.0 * x],
                [2.0 * x, 2.0 * w, 2.0 * z, 2.0 * y],
                [0.0, -4.0 * x, -4.0 * y, 0.0],
            ];
            let grad: [f64; 4] = std::array::from_fn(|c| (0..3).map(|r| j[r][c] * f[r]).sum());
            let g = norm(grad);
            for (d, gr) in dq.iter_mut().zip(grad) {
                *d -= gain * gr / g;
            }
        }
    }
    let next: [f64; 4] = std::array::from_fn(|i| q[i] + dq[i] * dt);
    next.map(|v| v / norm(next))
}

struct State {
    q: [f64; 4],
    last: Option<gst::ClockTime>,
}

impl Default for State {
    fn default() -> Self {
        Self {
            q: [1.0, 0.0, 0.0, 0.0],
            last: None,
        }
    }
}

pub struct Madgwick {
    gain: Mutex<f64>,
    state: Mutex<State>,
}

#[glib::object_subclass]
impl ObjectSubclass for Madgwick {
    const NAME: &'static str = "GstReachyMadgwick";
    type Type = super::Madgwick;
    type ParentType = gst_base::BaseTransform;

    fn new() -> Self {
        Self {
            gain: Mutex::new(DEFAULT_GAIN),
            state: Mutex::default(),
        }
    }
}

impl ObjectImpl for Madgwick {
    fn properties() -> &'static [glib::ParamSpec] {
        static PROPERTIES: LazyLock<Vec<glib::ParamSpec>> = LazyLock::new(|| {
            vec![
                glib::ParamSpecDouble::builder("gain")
                    .nick("Gain")
                    .blurb("Filter gain: how hard the accelerometer pulls the gyro's estimate")
                    .minimum(0.0)
                    .maximum(1.0)
                    .default_value(DEFAULT_GAIN)
                    .mutable_playing()
                    .build(),
            ]
        });
        PROPERTIES.as_ref()
    }

    fn set_property(&self, _id: usize, value: &glib::Value, pspec: &glib::ParamSpec) {
        match pspec.name() {
            "gain" => *self.gain.lock().unwrap() = value.get().expect("type checked upstream"),
            _ => unimplemented!(),
        }
    }

    fn property(&self, _id: usize, pspec: &glib::ParamSpec) -> glib::Value {
        match pspec.name() {
            "gain" => self.gain.lock().unwrap().to_value(),
            _ => unimplemented!(),
        }
    }
}

impl GstObjectImpl for Madgwick {}

impl ElementImpl for Madgwick {
    fn metadata() -> Option<&'static gst::subclass::ElementMetadata> {
        static ELEMENT_METADATA: LazyLock<gst::subclass::ElementMetadata> = LazyLock::new(|| {
            gst::subclass::ElementMetadata::new(
                "Reachy Mini IMU orientation",
                "Filter/Converter/Robotics",
                "Adds the orientation quaternion (w first) to IMU readings: Madgwick filter",
                "Pollen Robotics",
            )
        });
        Some(&*ELEMENT_METADATA)
    }

    fn pad_templates() -> &'static [gst::PadTemplate] {
        static PAD_TEMPLATES: LazyLock<Vec<gst::PadTemplate>> = LazyLock::new(|| {
            vec![
                gst::PadTemplate::new(
                    "src",
                    gst::PadDirection::Src,
                    gst::PadPresence::Always,
                    &gst::Caps::new_empty_simple(IMU_ORIENTATION_CAPS),
                )
                .unwrap(),
                gst::PadTemplate::new(
                    "sink",
                    gst::PadDirection::Sink,
                    gst::PadPresence::Always,
                    &gst::Caps::new_empty_simple(IMU_CAPS),
                )
                .unwrap(),
            ]
        });
        PAD_TEMPLATES.as_ref()
    }
}

impl BaseTransformImpl for Madgwick {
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
        let other = gst::Caps::new_empty_simple(match direction {
            gst::PadDirection::Sink => IMU_ORIENTATION_CAPS,
            _ => IMU_CAPS,
        });
        Some(match filter {
            Some(filter) => filter.intersect_with_mode(&other, gst::CapsIntersectMode::First),
            None => other,
        })
    }

    fn unit_size(&self, caps: &gst::Caps) -> Option<usize> {
        let s = caps.structure(0)?;
        let len = if s.has_name(IMU_ORIENTATION_CAPS) {
            IMU_ORIENTATION_LEN
        } else {
            IMU_LEN
        };
        Some(len * size_of::<f64>())
    }

    fn start(&self) -> Result<(), gst::ErrorMessage> {
        *self.state.lock().unwrap() = State::default();
        Ok(())
    }

    fn transform(
        &self,
        inbuf: &gst::Buffer,
        outbuf: &mut gst::BufferRef,
    ) -> Result<gst::FlowSuccess, gst::FlowError> {
        let inmap = inbuf.map_readable().map_err(|_| gst::FlowError::Error)?;
        let v = from_bytes(&inmap);
        if v.len() != IMU_LEN {
            gst::element_imp_error!(
                self,
                gst::StreamError::Format,
                ["IMU buffer holds {} values, expected {}", v.len(), IMU_LEN]
            );
            return Err(gst::FlowError::Error);
        }
        let gain = *self.gain.lock().unwrap();
        let q = {
            let mut state = self.state.lock().unwrap();
            let dt = match (state.last, inbuf.pts()) {
                (Some(last), Some(pts)) if pts > last => (pts - last).seconds_f64(),
                _ => inbuf.duration().map_or(DEFAULT_DT, |d| d.seconds_f64()),
            };
            state.last = inbuf.pts();
            state.q = update(state.q, [v[3], v[4], v[5]], [v[0], v[1], v[2]], dt, gain);
            state.q
        };
        gst::trace!(CAT, imp = self, "Orientation {:?}", q);
        let mut out = [0.0; IMU_ORIENTATION_LEN];
        out[..IMU_LEN].copy_from_slice(&v);
        out[IMU_LEN..].copy_from_slice(&q);
        let mut outmap = outbuf.map_writable().map_err(|_| gst::FlowError::Error)?;
        outmap.copy_from_slice(&to_bytes(&out));
        Ok(gst::FlowSuccess::Ok)
    }
}
