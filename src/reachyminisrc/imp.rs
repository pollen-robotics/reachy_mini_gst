// SPDX-License-Identifier: Apache-2.0

//! Reads the motors' present positions at a fixed rate, on the pipeline clock.
//!
//! Live source: each buffer is stamped with the running time of its read
//! (the middle of the bus transaction), and leaves once the read is over:
//! that delay is the latency it reports, at least READ_LATENCY, raised (with
//! a LATENCY message) if a read ever takes longer. Shares the serial connection with a
//! reachyminisink on the same port through the pipeline's context; alone, it
//! opens the port itself and only reads, torque is left as it is.

use std::sync::{Arc, LazyLock, Mutex};

use gst::glib;
use gst::prelude::*;
use gst::subclass::prelude::*;
use gst_base::prelude::*;
use gst_base::subclass::base_src::CreateSuccess;
use gst_base::subclass::prelude::*;

use crate::motorbus::{self, Bus, MotorBus};
use crate::{JOINTS_CAPS, to_bytes};

static CAT: LazyLock<gst::DebugCategory> = LazyLock::new(|| {
    gst::DebugCategory::new(
        "reachyminisrc",
        gst::DebugColorFlags::empty(),
        Some("Reachy Mini motor positions"),
    )
});

const DEFAULT_RATE: u32 = 50;
// From a buffer's PTS to its push: half a sync read of the 9 motors, about
// 1 ms on the robot; 2 ms is an upper bound.
const READ_LATENCY: gst::ClockTime = gst::ClockTime::from_mseconds(2);

#[derive(Debug, Clone)]
struct Settings {
    serial_port: Option<String>,
    rate: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            serial_port: None,
            rate: DEFAULT_RATE,
        }
    }
}

struct State {
    bus: Arc<Bus>,
    period: gst::ClockTime,
    next: u64,
}

#[derive(Default)]
struct ClockWait {
    clock_id: Option<gst::SingleShotClockId>,
    flushing: bool,
}

#[derive(Default)]
pub struct Src {
    settings: Mutex<Settings>,
    state: Mutex<Option<State>>,
    /// The bus from the pipeline's context, shared with reachyminisink.
    bus: Mutex<Option<MotorBus>>,
    clock_wait: Mutex<ClockWait>,
    /// Longest PTS-to-push delay seen beyond READ_LATENCY, 0 if none.
    latency: Mutex<gst::ClockTime>,
}

impl Src {
    fn latency(&self) -> gst::ClockTime {
        (*self.latency.lock().unwrap()).max(READ_LATENCY)
    }
}

impl Src {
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
impl ObjectSubclass for Src {
    const NAME: &'static str = "GstReachyMiniSrc";
    type Type = super::Src;
    type ParentType = gst_base::PushSrc;
}

impl ObjectImpl for Src {
    fn properties() -> &'static [glib::ParamSpec] {
        static PROPERTIES: LazyLock<Vec<glib::ParamSpec>> = LazyLock::new(|| {
            vec![
                glib::ParamSpecString::builder("serial-port")
                    .nick("Serial port")
                    .blurb("Motor bus serial device, shared with a reachyminisink on the same port")
                    .mutable_ready()
                    .build(),
                glib::ParamSpecUInt::builder("rate")
                    .nick("Rate")
                    .blurb("Position reads per second")
                    .minimum(1)
                    .maximum(200)
                    .default_value(DEFAULT_RATE)
                    .mutable_ready()
                    .build(),
            ]
        });

        PROPERTIES.as_ref()
    }

    fn set_property(&self, _id: usize, value: &glib::Value, pspec: &glib::ParamSpec) {
        let mut settings = self.settings.lock().unwrap();
        match pspec.name() {
            "serial-port" => settings.serial_port = value.get().expect("type checked upstream"),
            "rate" => settings.rate = value.get().expect("type checked upstream"),
            _ => unimplemented!(),
        }
    }

    fn property(&self, _id: usize, pspec: &glib::ParamSpec) -> glib::Value {
        let settings = self.settings.lock().unwrap();
        match pspec.name() {
            "serial-port" => settings.serial_port.to_value(),
            "rate" => settings.rate.to_value(),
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

impl GstObjectImpl for Src {}

impl ElementImpl for Src {
    fn metadata() -> Option<&'static gst::subclass::ElementMetadata> {
        static ELEMENT_METADATA: LazyLock<gst::subclass::ElementMetadata> = LazyLock::new(|| {
            gst::subclass::ElementMetadata::new(
                "Reachy Mini motor positions",
                "Source/Robotics",
                "Reads the present joint positions of Reachy Mini's motors",
                "Pollen Robotics",
            )
        });

        Some(&*ELEMENT_METADATA)
    }

    fn pad_templates() -> &'static [gst::PadTemplate] {
        static PAD_TEMPLATES: LazyLock<Vec<gst::PadTemplate>> = LazyLock::new(|| {
            let caps = gst::Caps::new_empty_simple(JOINTS_CAPS);
            vec![
                gst::PadTemplate::new(
                    "src",
                    gst::PadDirection::Src,
                    gst::PadPresence::Always,
                    &caps,
                )
                .unwrap(),
            ]
        });

        PAD_TEMPLATES.as_ref()
    }

    fn set_context(&self, context: &gst::Context) {
        if let Some(bus) = motorbus::from_context(context) {
            *self.bus.lock().unwrap() = Some(bus);
        }
        self.parent_set_context(context)
    }
}

impl BaseSrcImpl for Src {
    fn start(&self) -> Result<(), gst::ErrorMessage> {
        let settings = self.settings.lock().unwrap().clone();
        let port = settings.serial_port.ok_or_else(|| {
            gst::error_msg!(gst::ResourceError::Settings, ["serial-port is not set"])
        })?;
        let bus = motorbus::acquire(self.obj().upcast_ref(), &self.bus, &port)?;
        *self.state.lock().unwrap() = Some(State {
            bus,
            period: gst::ClockTime::SECOND / u64::from(settings.rate),
            next: 0,
        });
        *self.latency.lock().unwrap() = gst::ClockTime::ZERO;
        gst::info!(CAT, imp = self, "Started at {} Hz", settings.rate);
        Ok(())
    }

    fn stop(&self) -> Result<(), gst::ErrorMessage> {
        *self.state.lock().unwrap() = None;
        gst::info!(CAT, imp = self, "Stopped");
        Ok(())
    }

    fn query(&self, query: &mut gst::QueryRef) -> bool {
        match query.view_mut() {
            // Buffers wait for nothing once read: no maximum.
            gst::QueryViewMut::Latency(q) => {
                q.set(true, self.latency(), gst::ClockTime::NONE);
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

impl PushSrcImpl for Src {
    fn create(
        &self,
        _buffer: Option<&mut gst::BufferRef>,
    ) -> Result<CreateSuccess, gst::FlowError> {
        loop {
            let (bus, period, at) = {
                let state = self.state.lock().unwrap();
                let state = state.as_ref().ok_or(gst::FlowError::Flushing)?;
                (state.bus.clone(), state.period, state.period * state.next)
            };
            self.wait_until(at)?;

            // Timed inside the lock: waiting for the sink's write is not reading.
            let (before, read, after) = {
                let mut controller = bus.controller.lock().unwrap();
                let before = self.running_time();
                let read = controller.read_all_positions();
                (
                    before,
                    read,
                    self.running_time().ok_or(gst::FlowError::Flushing)?,
                )
            };

            // Like the daemon's loop, a late read is not replayed: resume from now.
            if let Some(state) = self.state.lock().unwrap().as_mut() {
                state.next = state.next.max(after.nseconds() / period.nseconds()) + 1;
            }
            let positions = match read {
                Ok(positions) => positions,
                Err(err) => {
                    gst::warning!(CAT, imp = self, "Position read failed: {}", err);
                    continue;
                }
            };
            let pts = before.map_or(after, |b| b + (after - b) / 2);
            if after - pts > self.latency() {
                *self.latency.lock().unwrap() = after - pts;
                gst::info!(
                    CAT,
                    imp = self,
                    "Read took longer, latency now {}",
                    after - pts
                );
                let _ = self
                    .obj()
                    .post_message(gst::message::Latency::builder().src(&*self.obj()).build());
            }

            let mut buffer = gst::Buffer::from_mut_slice(to_bytes(&positions));
            let buffer_ref = buffer.get_mut().unwrap();
            buffer_ref.set_pts(pts);
            buffer_ref.set_duration(period);
            gst::trace!(CAT, imp = self, "Positions at {}: {:?}", pts, positions);
            return Ok(CreateSuccess::NewBuffer(buffer));
        }
    }
}
