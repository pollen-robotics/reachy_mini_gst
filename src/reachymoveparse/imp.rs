// SPDX-License-Identifier: Apache-2.0

//! Recorded-move JSON in, timestamped targets out.
//!
//! Buffers the whole file, then on EOS pushes one target buffer per frame with
//! PTS = time[i] - time[0], so a synced sink plays the move on the clock.

use std::sync::{LazyLock, Mutex};

use gst::glib;
use gst::prelude::*;
use gst::subclass::prelude::*;
use serde::Deserialize;

use crate::{TARGET_CAPS, TARGET_LEN, to_bytes};

static CAT: LazyLock<gst::DebugCategory> = LazyLock::new(|| {
    gst::DebugCategory::new(
        "reachymoveparse",
        gst::DebugColorFlags::empty(),
        Some("Reachy Mini move parser"),
    )
});

#[derive(Deserialize)]
struct Move {
    time: Vec<f64>,
    set_target_data: Vec<Frame>,
}

#[derive(Deserialize)]
struct Frame {
    head: [[f64; 4]; 4],
    antennas: [f64; 2],
    #[serde(default)]
    body_yaw: f64,
}

struct Target {
    pts: gst::ClockTime,
    duration: gst::ClockTime,
    values: [f64; TARGET_LEN],
}

fn parse(bytes: &[u8]) -> Result<Vec<Target>, String> {
    let m: Move = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    let n = m.time.len();
    if n == 0 || n != m.set_target_data.len() {
        return Err(format!(
            "{n} timestamps for {} frames",
            m.set_target_data.len()
        ));
    }
    if m.time.iter().any(|t| !t.is_finite()) || m.time.windows(2).any(|w| w[1] < w[0]) {
        return Err("timestamps are not finite and increasing".into());
    }
    let ns = |s: f64| gst::ClockTime::from_nseconds((s * 1e9).round() as u64);
    Ok(m.set_target_data
        .iter()
        .enumerate()
        .map(|(i, f)| {
            // The last frame lasts as long as the one before it.
            let duration = match i {
                _ if i + 1 < n => m.time[i + 1] - m.time[i],
                0 => 0.0,
                _ => m.time[i] - m.time[i - 1],
            };
            let mut values = [0.0; TARGET_LEN];
            values[..16].copy_from_slice(f.head.as_flattened());
            values[16] = f.body_yaw;
            values[17..].copy_from_slice(&f.antennas);
            Target {
                pts: ns(m.time[i] - m.time[0]),
                duration: ns(duration),
                values,
            }
        })
        .collect())
}

#[derive(Default)]
struct State {
    data: Vec<u8>,
    // Sticky events after caps, held until we have sent our own caps.
    pending_events: Vec<gst::Event>,
}

pub struct MoveParse {
    sinkpad: gst::Pad,
    srcpad: gst::Pad,
    state: Mutex<State>,
}

impl MoveParse {
    fn sink_chain(
        &self,
        pad: &gst::Pad,
        buffer: gst::Buffer,
    ) -> Result<gst::FlowSuccess, gst::FlowError> {
        gst::log!(CAT, obj = pad, "Handling buffer {:?}", buffer);
        let map = buffer.map_readable().map_err(|_| {
            gst::element_imp_error!(self, gst::ResourceError::Read, ["Failed to map buffer"]);
            gst::FlowError::Error
        })?;
        self.state.lock().unwrap().data.extend_from_slice(&map);
        Ok(gst::FlowSuccess::Ok)
    }

    /// Parses everything received so far and pushes the whole move.
    fn drain(&self) -> Result<gst::FlowSuccess, gst::FlowError> {
        let mut state = self.state.lock().unwrap();
        let targets = parse(&state.data).map_err(|err| {
            gst::element_imp_error!(self, gst::StreamError::Decode, ["Invalid move: {}", err]);
            gst::FlowError::Error
        })?;
        gst::debug!(CAT, imp = self, "Parsed {} frames", targets.len());

        let caps = gst::Caps::new_empty_simple(TARGET_CAPS);
        let segment = gst::FormattedSegment::<gst::ClockTime>::new();
        let mut events = vec![
            gst::event::Caps::new(&caps),
            gst::event::Segment::new(&segment),
        ];
        events.append(&mut state.pending_events);
        state.data.clear();
        // Never hold the state mutex while pushing downstream.
        drop(state);

        for event in events {
            gst::debug!(CAT, imp = self, "Pushing event {:?}", event);
            self.srcpad.push_event(event);
        }
        for target in targets {
            let mut buffer = gst::Buffer::from_mut_slice(to_bytes(&target.values));
            let buffer_ref = buffer.get_mut().unwrap();
            buffer_ref.set_pts(target.pts);
            buffer_ref.set_duration(target.duration);
            self.srcpad.push(buffer).inspect_err(|&err| {
                if err != gst::FlowError::Flushing {
                    gst::error!(CAT, imp = self, "Pushing buffer returned {:?}", err);
                }
            })?;
        }
        Ok(gst::FlowSuccess::Ok)
    }

    fn sink_event(&self, pad: &gst::Pad, event: gst::Event) -> bool {
        use gst::EventView;

        gst::log!(CAT, obj = pad, "Handling event {:?}", event);
        match event.view() {
            // Upstream's byte caps and segment don't describe our output: we
            // send our own when draining.
            EventView::Caps(_) | EventView::Segment(_) => true,
            EventView::FlushStop(_) => {
                *self.state.lock().unwrap() = State::default();
                gst::Pad::event_default(pad, Some(&*self.obj()), event)
            }
            EventView::Eos(_) => {
                if let Err(err) = self.drain() {
                    gst::debug!(CAT, obj = pad, "Draining stopped: {:?}", err);
                }
                gst::Pad::event_default(pad, Some(&*self.obj()), event)
            }
            _ if event.is_sticky()
                && !self.srcpad.has_current_caps()
                && event.type_() > gst::EventType::Caps =>
            {
                gst::log!(CAT, obj = pad, "Deferring sticky event until we have caps");
                self.state.lock().unwrap().pending_events.push(event);
                true
            }
            _ => gst::Pad::event_default(pad, Some(&*self.obj()), event),
        }
    }
}

#[glib::object_subclass]
impl ObjectSubclass for MoveParse {
    const NAME: &'static str = "GstReachyMoveParse";
    type Type = super::MoveParse;
    type ParentType = gst::Element;

    fn with_class(klass: &Self::Class) -> Self {
        let templ = klass.pad_template("sink").unwrap();
        let sinkpad = gst::Pad::builder_from_template(&templ)
            .chain_function(|pad, parent, buffer| {
                MoveParse::catch_panic_pad_function(
                    parent,
                    || Err(gst::FlowError::Error),
                    |parse| parse.sink_chain(pad, buffer),
                )
            })
            .event_function(|pad, parent, event| {
                MoveParse::catch_panic_pad_function(
                    parent,
                    || false,
                    |parse| parse.sink_event(pad, event),
                )
            })
            .build();

        let templ = klass.pad_template("src").unwrap();
        let srcpad = gst::Pad::builder_from_template(&templ).build();

        Self {
            sinkpad,
            srcpad,
            state: Mutex::default(),
        }
    }
}

impl ObjectImpl for MoveParse {
    fn constructed(&self) {
        self.parent_constructed();

        let obj = self.obj();
        obj.add_pad(&self.sinkpad).unwrap();
        obj.add_pad(&self.srcpad).unwrap();
    }
}

impl GstObjectImpl for MoveParse {}

impl ElementImpl for MoveParse {
    fn metadata() -> Option<&'static gst::subclass::ElementMetadata> {
        static ELEMENT_METADATA: LazyLock<gst::subclass::ElementMetadata> = LazyLock::new(|| {
            gst::subclass::ElementMetadata::new(
                "Reachy Mini move parser",
                "Parser/Robotics",
                "Parses a recorded-move JSON into timestamped head and antenna targets",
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

            let caps = gst::Caps::new_any();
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
