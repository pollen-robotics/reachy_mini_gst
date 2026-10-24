// SPDX-License-Identifier: Apache-2.0

//! Reads the Wireless's BMI088 IMU at a fixed rate, on the pipeline clock.
//!
//! Live source, as reachyminisrc: each buffer is stamped with the running
//! time of its read (the middle of the i2c transactions) and leaves once the
//! read is over, READ_LATENCY being the latency it reports. The IMU is not
//! vital: a failing read is skipped with one warning per failing streak,
//! never an error. `mock` stands for a robot at rest (1 g on z, 30 °C).

use std::sync::{LazyLock, Mutex};

use gst::glib;
use gst::prelude::*;
use gst::subclass::prelude::*;
use gst_base::prelude::*;
use gst_base::subclass::base_src::CreateSuccess;
use gst_base::subclass::prelude::*;

use crate::bmi088::Bmi088;
use crate::{IMU_CAPS, to_bytes};

static CAT: LazyLock<gst::DebugCategory> = LazyLock::new(|| {
    gst::DebugCategory::new(
        "reachyimusrc",
        gst::DebugColorFlags::empty(),
        Some("Reachy Mini IMU"),
    )
});

const DEFAULT_DEVICE: &str = "/dev/i2c-4";
/// The daemon's control loop rate, where Python read the IMU.
const DEFAULT_RATE: u32 = 50;
/// From a buffer's PTS to its push: half of three short i2c reads.
const READ_LATENCY: gst::ClockTime = gst::ClockTime::from_mseconds(2);
const MOCK: [f64; 7] = [0.0, 0.0, 9.80665, 0.0, 0.0, 0.0, 30.0];

#[derive(Debug, Clone)]
struct Settings {
    device: String,
    rate: u32,
    mock: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            device: DEFAULT_DEVICE.into(),
            rate: DEFAULT_RATE,
            mock: false,
        }
    }
}

struct State {
    /// None: mock.
    imu: Option<Bmi088>,
    period: gst::ClockTime,
    next: u64,
    failing: bool,
}

#[derive(Default)]
struct ClockWait {
    clock_id: Option<gst::SingleShotClockId>,
    flushing: bool,
}

#[derive(Default)]
pub struct ImuSrc {
    settings: Mutex<Settings>,
    state: Mutex<Option<State>>,
    clock_wait: Mutex<ClockWait>,
}

impl ImuSrc {
    /// Waits until `at` (running time); Err(Flushing) if unlocked meanwhile.
    fn wait_until(&self, at: gst::ClockTime) -> Result<(), gst::FlowError> {
        let obj = self.obj();
        let (Some(clock), Some(base_time)) = (obj.clock(), obj.base_time()) else {
            return Err(gst::FlowError::Flushing);
        };
        let id = clock.new_single_shot_id(base_time + at);
        {
            let mut wait = self.clock_wait.lock().unwrap();
            if wait.flushing {
                return Err(gst::FlowError::Flushing);
            }
            wait.clock_id = Some(id.clone());
        }
        let (result, _jitter) = id.wait();
        self.clock_wait.lock().unwrap().clock_id = None;
        match result {
            Err(gst::ClockError::Unscheduled) => Err(gst::FlowError::Flushing),
            _ => Ok(()),
        }
    }

    fn running_time(&self) -> Option<gst::ClockTime> {
        let obj = self.obj();
        Some(obj.clock()?.time().saturating_sub(obj.base_time()?))
    }
}

#[glib::object_subclass]
impl ObjectSubclass for ImuSrc {
    const NAME: &'static str = "GstReachyImuSrc";
    type Type = super::ImuSrc;
    type ParentType = gst_base::PushSrc;
}

impl ObjectImpl for ImuSrc {
    fn properties() -> &'static [glib::ParamSpec] {
        static PROPERTIES: LazyLock<Vec<glib::ParamSpec>> = LazyLock::new(|| {
            vec![
                glib::ParamSpecString::builder("device")
                    .nick("Device")
                    .blurb("i2c-dev bus of the BMI088")
                    .default_value(Some(DEFAULT_DEVICE))
                    .mutable_ready()
                    .build(),
                glib::ParamSpecUInt::builder("rate")
                    .nick("Rate")
                    .blurb("Reads per second")
                    .minimum(1)
                    .maximum(400)
                    .default_value(DEFAULT_RATE)
                    .mutable_ready()
                    .build(),
                glib::ParamSpecBoolean::builder("mock")
                    .nick("Mock")
                    .blurb("No hardware: a robot at rest")
                    .mutable_ready()
                    .build(),
            ]
        });
        PROPERTIES.as_ref()
    }

    fn set_property(&self, _id: usize, value: &glib::Value, pspec: &glib::ParamSpec) {
        let mut settings = self.settings.lock().unwrap();
        match pspec.name() {
            "device" => {
                settings.device = value
                    .get::<Option<String>>()
                    .expect("type checked upstream")
                    .unwrap_or_else(|| DEFAULT_DEVICE.into())
            }
            "rate" => settings.rate = value.get().expect("type checked upstream"),
            "mock" => settings.mock = value.get().expect("type checked upstream"),
            _ => unimplemented!(),
        }
    }

    fn property(&self, _id: usize, pspec: &glib::ParamSpec) -> glib::Value {
        let settings = self.settings.lock().unwrap();
        match pspec.name() {
            "device" => settings.device.to_value(),
            "rate" => settings.rate.to_value(),
            "mock" => settings.mock.to_value(),
            _ => unimplemented!(),
        }
    }

    fn constructed(&self) {
        self.parent_constructed();
        let obj = self.obj();
        obj.set_live(true);
        obj.set_format(gst::Format::Time);
    }
}

impl GstObjectImpl for ImuSrc {}

impl ElementImpl for ImuSrc {
    fn metadata() -> Option<&'static gst::subclass::ElementMetadata> {
        static ELEMENT_METADATA: LazyLock<gst::subclass::ElementMetadata> = LazyLock::new(|| {
            gst::subclass::ElementMetadata::new(
                "Reachy Mini IMU",
                "Source/Robotics",
                "Reads the BMI088: acceleration (m/s²), angular rate (rad/s), temperature (°C)",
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
                    &gst::Caps::new_empty_simple(IMU_CAPS),
                )
                .unwrap(),
            ]
        });
        PAD_TEMPLATES.as_ref()
    }
}

impl BaseSrcImpl for ImuSrc {
    fn start(&self) -> Result<(), gst::ErrorMessage> {
        let settings = self.settings.lock().unwrap().clone();
        let imu = if settings.mock {
            None
        } else {
            Some(Bmi088::open(&settings.device).map_err(|e| {
                gst::error_msg!(
                    gst::ResourceError::OpenReadWrite,
                    ["BMI088 on {}: {}", settings.device, e]
                )
            })?)
        };
        *self.state.lock().unwrap() = Some(State {
            imu,
            period: gst::ClockTime::SECOND / u64::from(settings.rate),
            next: 0,
            failing: false,
        });
        gst::info!(CAT, imp = self, "Started at {} Hz", settings.rate);
        Ok(())
    }

    fn stop(&self) -> Result<(), gst::ErrorMessage> {
        *self.state.lock().unwrap() = None;
        Ok(())
    }

    fn query(&self, query: &mut gst::QueryRef) -> bool {
        match query.view_mut() {
            gst::QueryViewMut::Latency(q) => {
                q.set(true, READ_LATENCY, gst::ClockTime::NONE);
                true
            }
            _ => BaseSrcImplExt::parent_query(self, query),
        }
    }

    fn unlock(&self) -> Result<(), gst::ErrorMessage> {
        let mut wait = self.clock_wait.lock().unwrap();
        wait.flushing = true;
        if let Some(id) = wait.clock_id.take() {
            id.unschedule();
        }
        Ok(())
    }

    fn unlock_stop(&self) -> Result<(), gst::ErrorMessage> {
        self.clock_wait.lock().unwrap().flushing = false;
        Ok(())
    }
}

impl PushSrcImpl for ImuSrc {
    fn create(
        &self,
        _buffer: Option<&mut gst::BufferRef>,
    ) -> Result<CreateSuccess, gst::FlowError> {
        loop {
            let at = {
                let state = self.state.lock().unwrap();
                let state = state.as_ref().ok_or(gst::FlowError::Flushing)?;
                state.period * state.next
            };
            self.wait_until(at)?;

            let mut state = self.state.lock().unwrap();
            let state = state.as_mut().ok_or(gst::FlowError::Flushing)?;
            let before = self.running_time();
            let read = match &mut state.imu {
                Some(imu) => imu.read(),
                None => Ok(MOCK),
            };
            let after = self.running_time().ok_or(gst::FlowError::Flushing)?;
            // A late read is not replayed: resume from now.
            state.next = state.next.max(after.nseconds() / state.period.nseconds()) + 1;
            let values = match read {
                Ok(v) => {
                    state.failing = false;
                    v
                }
                Err(e) => {
                    if !state.failing {
                        state.failing = true;
                        gst::element_imp_warning!(
                            self,
                            gst::ResourceError::Read,
                            ["IMU read failed: {}", e]
                        );
                    }
                    continue;
                }
            };
            let pts = before.map_or(after, |b| b + (after - b) / 2);
            let mut buffer = gst::Buffer::from_mut_slice(to_bytes(&values));
            let buffer_ref = buffer.get_mut().unwrap();
            buffer_ref.set_pts(pts);
            buffer_ref.set_duration(state.period);
            gst::trace!(CAT, imp = self, "IMU at {}: {:?}", pts, values);
            return Ok(CreateSuccess::NewBuffer(buffer));
        }
    }
}
