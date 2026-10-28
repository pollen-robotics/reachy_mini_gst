// SPDX-License-Identifier: Apache-2.0

//! Reads the mic array's direction of arrival at a fixed rate, on the
//! pipeline clock: `[angle, speech]` per buffer, the angle in radians in the
//! head's frame (0 left, pi/2 front or back, pi right), speech 1 or 0.
//!
//! Live source, as reachyimusrc: each buffer is stamped with the running
//! time of its read and leaves once the read is over. DoA is not vital: a
//! failing read (the array unplugged or reset) is skipped with one warning
//! per failing streak, and the device opened again on the next read.
//! `mock` stands for silence straight ahead.

use std::sync::{LazyLock, Mutex};

use gst::glib;
use gst::prelude::*;
use gst::subclass::prelude::*;
use gst_base::prelude::*;
use gst_base::subclass::base_src::CreateSuccess;
use gst_base::subclass::prelude::*;

use crate::xvf3800::Xvf3800;
use crate::{DOA_CAPS, to_bytes};

static CAT: LazyLock<gst::DebugCategory> = LazyLock::new(|| {
    gst::DebugCategory::new(
        "reachydoasrc",
        gst::DebugColorFlags::empty(),
        Some("Reachy Mini direction of arrival"),
    )
});

/// Backend.DOA_POLL_INTERVAL_S.
const DEFAULT_RATE: u32 = 10;
/// From a buffer's PTS to its push: half a USB control transfer.
const READ_LATENCY: gst::ClockTime = gst::ClockTime::from_mseconds(2);
const MOCK: [f64; 2] = [std::f64::consts::FRAC_PI_2, 0.0];

#[derive(Debug, Clone)]
struct Settings {
    device: Option<String>,
    rate: u32,
    mock: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            device: None,
            rate: DEFAULT_RATE,
            mock: false,
        }
    }
}

struct State {
    /// None while to be (re)opened; never opened when mock.
    array: Option<Xvf3800>,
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
pub struct DoaSrc {
    settings: Mutex<Settings>,
    state: Mutex<Option<State>>,
    clock_wait: Mutex<ClockWait>,
}

impl DoaSrc {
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

    /// One reading, opening the array first if needed.
    fn read(&self, state: &mut State) -> std::io::Result<[f64; 2]> {
        if self.settings.lock().unwrap().mock {
            return Ok(MOCK);
        }
        if state.array.is_none() {
            let device = self.settings.lock().unwrap().device.clone();
            state.array = Some(Xvf3800::open(device.as_deref())?);
        }
        let read = state.array.as_ref().unwrap().read();
        if read.is_err() {
            state.array = None;
        }
        let (angle, speech) = read?;
        Ok([angle, if speech { 1.0 } else { 0.0 }])
    }
}

#[glib::object_subclass]
impl ObjectSubclass for DoaSrc {
    const NAME: &'static str = "GstReachyDoaSrc";
    type Type = super::DoaSrc;
    type ParentType = gst_base::PushSrc;
}

impl ObjectImpl for DoaSrc {
    fn properties() -> &'static [glib::ParamSpec] {
        static PROPERTIES: LazyLock<Vec<glib::ParamSpec>> = LazyLock::new(|| {
            vec![
                glib::ParamSpecString::builder("device")
                    .nick("Device")
                    .blurb("usbfs node of the XVF3800 (/dev/bus/usb/BBB/DDD); unset: found by its USB ids")
                    .mutable_ready()
                    .build(),
                glib::ParamSpecUInt::builder("rate")
                    .nick("Rate")
                    .blurb("Reads per second")
                    .minimum(1)
                    .maximum(50)
                    .default_value(DEFAULT_RATE)
                    .mutable_ready()
                    .build(),
                glib::ParamSpecBoolean::builder("mock")
                    .nick("Mock")
                    .blurb("No hardware: silence straight ahead")
                    .mutable_ready()
                    .build(),
            ]
        });
        PROPERTIES.as_ref()
    }

    fn set_property(&self, _id: usize, value: &glib::Value, pspec: &glib::ParamSpec) {
        let mut settings = self.settings.lock().unwrap();
        match pspec.name() {
            "device" => settings.device = value.get().expect("type checked upstream"),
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

impl GstObjectImpl for DoaSrc {}

impl ElementImpl for DoaSrc {
    fn metadata() -> Option<&'static gst::subclass::ElementMetadata> {
        static ELEMENT_METADATA: LazyLock<gst::subclass::ElementMetadata> = LazyLock::new(|| {
            gst::subclass::ElementMetadata::new(
                "Reachy Mini direction of arrival",
                "Source/Audio/Robotics",
                "Reads the XVF3800 mic array: where the sound comes from (radians, head frame) and whether it is speech",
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
                    &gst::Caps::new_empty_simple(DOA_CAPS),
                )
                .unwrap(),
            ]
        });
        PAD_TEMPLATES.as_ref()
    }
}

impl BaseSrcImpl for DoaSrc {
    fn start(&self) -> Result<(), gst::ErrorMessage> {
        let settings = self.settings.lock().unwrap().clone();
        // Opened now so a robot without the array fails to start, plainly.
        let array = if settings.mock {
            None
        } else {
            Some(Xvf3800::open(settings.device.as_deref()).map_err(|e| {
                gst::error_msg!(gst::ResourceError::OpenReadWrite, ["XVF3800: {}", e])
            })?)
        };
        *self.state.lock().unwrap() = Some(State {
            array,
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

impl PushSrcImpl for DoaSrc {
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

            let mut guard = self.state.lock().unwrap();
            let state = guard.as_mut().ok_or(gst::FlowError::Flushing)?;
            let before = self.running_time();
            let read = self.read(state);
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
                            ["DoA read failed: {}", e]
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
            gst::trace!(CAT, imp = self, "DoA at {}: {:?}", pts, values);
            return Ok(CreateSuccess::NewBuffer(buffer));
        }
    }
}
