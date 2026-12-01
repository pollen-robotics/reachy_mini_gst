// SPDX-License-Identifier: Apache-2.0

//! The daemon's control tick on the pipeline clock, shared by the elements
//! that push on their own schedule: head targets (reachymix,
//! reachyfacetrack), base commands (navcontrol).
//!
//! The src pad runs a task that waits for each period on the pipeline clock
//! and pushes what the element computes for that time. Like the daemon's
//! loop, a late tick is not replayed. The stream is live: no preroll, zero
//! latency, each target leaves at its own time.

use std::sync::{LazyLock, Mutex};

use gst::prelude::*;

use crate::{TARGET_CAPS, to_bytes};

static CAT: LazyLock<gst::DebugCategory> = LazyLock::new(|| {
    gst::DebugCategory::new(
        "reachyticker",
        gst::DebugColorFlags::empty(),
        Some("Reachy Mini control tick"),
    )
});

/// What the element does with a tick.
pub enum Tick {
    Push(Vec<f64>),
    Skip,
    /// Nothing for this tick, said downstream with a GAP event: a sink after a
    /// stream that is silent on purpose (navcontrol before START) can still
    /// preroll, instead of holding the pipeline out of PLAYING.
    Gap,
    /// End the stream.
    Eos,
    /// The element posted an error: stop ticking.
    Error,
}

struct State {
    next: u64,
    started: bool,
    clock_id: Option<gst::SingleShotClockId>,
    flushing: bool,
}

impl State {
    /// The first tick is one period after the start.
    fn fresh() -> Self {
        Self {
            next: 1,
            started: false,
            clock_id: None,
            flushing: false,
        }
    }
}

pub struct Ticker {
    period: gst::ClockTime,
    /// The media type of the pushed buffers (f64 LE values).
    caps: &'static str,
    state: Mutex<State>,
}

impl Ticker {
    /// Head targets (TARGET_CAPS) every `period`.
    pub fn new(period: gst::ClockTime) -> Self {
        Self::with_caps(period, TARGET_CAPS)
    }

    /// `caps` buffers every `period`.
    pub fn with_caps(period: gst::ClockTime, caps: &'static str) -> Self {
        Self {
            period,
            caps,
            state: Mutex::new(State::fresh()),
        }
    }

    /// The src pad's activate-mode function: starts `task` on activation.
    pub fn activate(
        &self,
        pad: &gst::Pad,
        mode: gst::PadMode,
        active: bool,
        task: impl FnMut() + Send + 'static,
    ) -> Result<(), gst::LoggableError> {
        if mode != gst::PadMode::Push {
            return Err(gst::loggable_error!(CAT, "Push mode only"));
        }
        if active {
            *self.state.lock().unwrap() = State::fresh();
            pad.start_task(task)
                .map_err(|_| gst::loggable_error!(CAT, "Failed to start the tick task"))
        } else {
            self.unschedule(true);
            pad.stop_task()
                .map_err(|_| gst::loggable_error!(CAT, "Failed to stop the tick task"))
        }
    }

    /// Wakes the task from its clock wait; `flushing` also stops it.
    pub fn unschedule(&self, flushing: bool) {
        let mut state = self.state.lock().unwrap();
        state.flushing |= flushing;
        if let Some(id) = state.clock_id.take() {
            id.unschedule();
        }
    }

    /// One task iteration: waits for the next tick, then pushes `f(now)`.
    pub fn run(
        &self,
        element: &gst::Element,
        pad: &gst::Pad,
        f: impl FnOnce(gst::ClockTime) -> Tick,
    ) {
        let (Some(clock), Some(base_time), gst::State::Playing) = (
            element.clock(),
            element.base_time(),
            element.current_state(),
        ) else {
            // Ticks only run on the pipeline clock, in PLAYING.
            std::thread::sleep(std::time::Duration::from_millis(5));
            return;
        };

        let mut state = self.state.lock().unwrap();
        if state.flushing {
            drop(state);
            let _ = pad.pause_task();
            return;
        }
        if !state.started {
            state.started = true;
            drop(state);
            // create_stream_id wants at most one sink pad: name the stream ourselves.
            let stream_id = format!("{}/ticks", element.path_string());
            pad.push_event(gst::event::StreamStart::new(&stream_id));
            pad.push_event(gst::event::Caps::new(&gst::Caps::new_empty_simple(
                self.caps,
            )));
            let segment = gst::FormattedSegment::<gst::ClockTime>::new();
            pad.push_event(gst::event::Segment::new(&segment));
            state = self.state.lock().unwrap();
        }
        let now = self.period * state.next;
        let id = clock.new_single_shot_id(base_time + now);
        state.clock_id = Some(id.clone());
        drop(state);

        let (wait, _jitter) = id.wait();
        let mut state = self.state.lock().unwrap();
        state.clock_id = None;
        if wait == Err(gst::ClockError::Unscheduled) || state.flushing {
            return;
        }
        let late_by = clock.time().saturating_sub(base_time).saturating_sub(now);
        state.next += 1 + late_by.nseconds() / self.period.nseconds();
        drop(state);

        match f(now) {
            Tick::Push(values) => {
                let mut buffer = gst::Buffer::from_mut_slice(to_bytes(&values));
                let b = buffer.get_mut().unwrap();
                b.set_pts(now);
                b.set_duration(self.period);
                if let Err(err) = pad.push(buffer) {
                    gst::debug!(CAT, obj = pad, "Pausing after {:?}", err);
                    let _ = pad.pause_task();
                }
            }
            Tick::Skip => (),
            Tick::Gap => {
                pad.push_event(gst::event::Gap::builder(now).duration(self.period).build());
            }
            Tick::Eos => {
                gst::debug!(CAT, obj = pad, "Ending the control stream");
                pad.push_event(gst::event::Eos::new());
                let _ = pad.pause_task();
            }
            Tick::Error => {
                let _ = pad.pause_task();
            }
        }
    }
}

/// The src pad's query function: a live stream with no latency.
pub fn query(pad: &gst::Pad, parent: &gst::Element, query: &mut gst::QueryRef) -> bool {
    match query.view_mut() {
        gst::QueryViewMut::Latency(q) => {
            q.set(true, gst::ClockTime::ZERO, gst::ClockTime::NONE);
            true
        }
        _ => gst::Pad::query_default(pad, Some(parent), query),
    }
}

/// Targets only flow in PLAYING, like a live source: no preroll.
pub fn no_preroll(
    transition: gst::StateChange,
    success: gst::StateChangeSuccess,
) -> gst::StateChangeSuccess {
    match transition {
        gst::StateChange::ReadyToPaused | gst::StateChange::PlayingToPaused => {
            gst::StateChangeSuccess::NoPreroll
        }
        _ => success,
    }
}
