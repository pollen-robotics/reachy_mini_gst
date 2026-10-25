// SPDX-License-Identifier: Apache-2.0

//! Speech in, head sway out: the daemon's head wobbler
//! (motion/speech_tapper.SwayRollRT, scripts/wobble_ref.py). Mono F32 audio
//! in; per 50 ms hop, a VAD with hysteresis and the loudness drive six
//! oscillators, out as speech offsets stamped with the hop's first sample.
//! A sink with `sync=true` downstream applies each at its playback time,
//! which Python schedules by hand with GLib timeouts. At EOS a last zero
//! offset brings the head back.

use std::f64::consts::TAU;
use std::sync::{LazyLock, Mutex};

use gst::glib;
use gst::prelude::*;
use gst::subclass::prelude::*;

use crate::{SPEECH_OFFSETS_CAPS, SPEECH_OFFSETS_LEN, to_bytes};

static CAT: LazyLock<gst::DebugCategory> = LazyLock::new(|| {
    gst::DebugCategory::new(
        "reachywobble",
        gst::DebugColorFlags::empty(),
        Some("Reachy Mini head wobbler"),
    )
});

// speech_tapper.py's tunables.
const FRAME_MS: u64 = 20;
const HOP_MS: u64 = 50;
const SWAY_MASTER: f64 = 1.5;
const SENS_DB_OFFSET: f64 = 4.0;
const VAD_DB_ON: f64 = -35.0;
const VAD_DB_OFF: f64 = -45.0;
const ENV_FOLLOW_GAIN: f64 = 0.65;
const SWAY_DB_LOW: f64 = -46.0;
const SWAY_DB_HIGH: f64 = -18.0;
const LOUDNESS_GAMMA: f64 = 0.9;
// VAD and sway attack/release, in hops: max(1, int(ms / HOP_MS)).
const ATTACK_FR: u32 = 1; // 40 ms
const RELEASE_FR: u32 = 5; // 250 ms
const SWAY_ATTACK_FR: u32 = 1; // 50 ms
const SWAY_RELEASE_FR: u32 = 5; // 250 ms

/// Frequency (Hz) and amplitude per axis, in the output's order: x, y, z
/// (mm), roll, pitch, yaw (deg).
const OSC: [(f64, f64); 6] = [
    (0.35, 4.5),
    (0.45, 3.75),
    (0.25, 2.25),
    (1.3, 2.25),
    (2.2, 4.5),
    (0.6, 7.5),
];
/// The phases SwayRollRT draws from numpy's default_rng(7), same order.
const PHASES: [f64; 6] = [
    1.4150185072200883,
    1.8860003910648933,
    5.488698173149897,
    4.873776931938056,
    3.927590651355011,
    5.637360571650786,
];

fn rms_dbfs(x: &[f32]) -> f64 {
    let mean = x.iter().map(|v| f64::from(v * v)).sum::<f64>() / x.len() as f64;
    20.0 * ((mean + 1e-12).sqrt() + 1e-12).log10()
}

fn loudness_gain(db: f64) -> f64 {
    ((db + SENS_DB_OFFSET - SWAY_DB_LOW) / (SWAY_DB_HIGH - SWAY_DB_LOW))
        .clamp(0.0, 1.0)
        .powf(LOUDNESS_GAMMA)
}

/// SwayRollRT: samples in, one offset per hop out.
pub(crate) struct Sway {
    frame: usize,
    hop: usize,
    carry: Vec<f32>,
    vad_on: bool,
    vad_above: u32,
    vad_below: u32,
    env: f64,
    up: u32,
    down: u32,
    t: f64,
}

impl Sway {
    pub(crate) fn new(rate: u32) -> Self {
        Self {
            frame: (u64::from(rate) * FRAME_MS / 1000) as usize,
            hop: (u64::from(rate) * HOP_MS / 1000) as usize,
            carry: Vec::new(),
            vad_on: false,
            vad_above: 0,
            vad_below: 0,
            env: 0.0,
            up: 0,
            down: 0,
            t: 0.0,
        }
    }

    /// Samples not yet in a hop.
    fn pending(&self) -> usize {
        self.carry.len()
    }

    pub(crate) fn feed(&mut self, pcm: &[f32]) -> Vec<[f64; SPEECH_OFFSETS_LEN]> {
        self.carry.extend_from_slice(pcm);
        let hops = self.carry.len() / self.hop;
        let out = (0..hops)
            .map(|i| {
                // The default hop is longer than a frame: its last frame.
                let end = (i + 1) * self.hop;
                let db = rms_dbfs(&self.carry[end - self.frame.min(self.hop)..end]);
                self.step(db)
            })
            .collect();
        self.carry.drain(..hops * self.hop);
        out
    }

    fn step(&mut self, db: f64) -> [f64; SPEECH_OFFSETS_LEN] {
        if db >= VAD_DB_ON {
            self.vad_above += 1;
            self.vad_below = 0;
            if !self.vad_on && self.vad_above >= ATTACK_FR {
                self.vad_on = true;
            }
        } else if db <= VAD_DB_OFF {
            self.vad_below += 1;
            self.vad_above = 0;
            if self.vad_on && self.vad_below >= RELEASE_FR {
                self.vad_on = false;
            }
        }
        if self.vad_on {
            self.up = (self.up + 1).min(SWAY_ATTACK_FR);
            self.down = 0;
        } else {
            self.down = (self.down + 1).min(SWAY_RELEASE_FR);
            self.up = 0;
        }
        let target = if self.vad_on {
            f64::from(self.up) / f64::from(SWAY_ATTACK_FR)
        } else {
            1.0 - f64::from(self.down) / f64::from(SWAY_RELEASE_FR)
        };
        self.env = (self.env + ENV_FOLLOW_GAIN * (target - self.env)).clamp(0.0, 1.0);
        let gain = loudness_gain(db) * SWAY_MASTER * self.env;
        self.t += HOP_MS as f64 / 1000.0;
        std::array::from_fn(|i| {
            let (f, a) = OSC[i];
            // mm to m for x, y, z; degrees to radians for the angles.
            let a = if i < 3 { a / 1000.0 } else { a.to_radians() };
            a * gain * (TAU * f * self.t + PHASES[i]).sin()
        })
    }
}

#[derive(Default)]
struct State {
    sway: Option<Sway>,
    rate: u32,
    /// Running time of the sample after the last hop: the EOS zero's stamp.
    next: Option<gst::ClockTime>,
}

pub struct Wobble {
    sinkpad: gst::Pad,
    srcpad: gst::Pad,
    state: Mutex<State>,
}

impl Wobble {
    fn sink_chain(
        &self,
        _pad: &gst::Pad,
        buffer: gst::Buffer,
    ) -> Result<gst::FlowSuccess, gst::FlowError> {
        let map = buffer.map_readable().map_err(|_| gst::FlowError::Error)?;
        let (samples, _) = map.as_chunks::<4>();
        let pcm: Vec<f32> = samples.iter().map(|c| f32::from_le_bytes(*c)).collect();
        let out = {
            let mut state = self.state.lock().unwrap();
            let rate = state.rate;
            let Some(sway) = state.sway.as_mut() else {
                return Err(gst::FlowError::NotNegotiated);
            };
            let samples_to = |n: usize| {
                gst::ClockTime::from_nseconds(n as u64 * 1_000_000_000 / u64::from(rate))
            };
            // The first carried sample's time: hops start there.
            let start = buffer
                .pts()
                .map(|pts| pts.saturating_sub(samples_to(sway.pending())));
            let hop = samples_to(sway.hop);
            let hops = sway.feed(&pcm);
            let out: Vec<gst::Buffer> = hops
                .iter()
                .enumerate()
                .map(|(i, offsets)| {
                    let mut buf = gst::Buffer::from_mut_slice(to_bytes(offsets));
                    let b = buf.get_mut().unwrap();
                    b.set_pts(start.map(|s| s + hop * i as u64));
                    b.set_duration(hop);
                    buf
                })
                .collect();
            if let Some(start) = start {
                state.next = Some(start + hop * hops.len() as u64);
            }
            out
        };
        gst::trace!(CAT, imp = self, "{} hops", out.len());
        for buf in out {
            self.srcpad.push(buf)?;
        }
        Ok(gst::FlowSuccess::Ok)
    }

    fn sink_event(&self, pad: &gst::Pad, event: gst::Event) -> bool {
        use gst::EventView;
        match event.view() {
            EventView::Caps(c) => {
                let rate = c
                    .caps()
                    .structure(0)
                    .and_then(|s| s.get::<i32>("rate").ok())
                    .unwrap_or(0);
                if rate <= 0 {
                    return false;
                }
                *self.state.lock().unwrap() = State {
                    sway: Some(Sway::new(rate as u32)),
                    rate: rate as u32,
                    next: None,
                };
                self.srcpad
                    .push_event(gst::event::Caps::new(&gst::Caps::new_empty_simple(
                        SPEECH_OFFSETS_CAPS,
                    )))
            }
            EventView::FlushStop(_) => {
                let mut state = self.state.lock().unwrap();
                state.sway = Some(Sway::new(state.rate));
                state.next = None;
                drop(state);
                self.srcpad.push_event(event)
            }
            EventView::Eos(_) => {
                // The sound is over: the head goes back to its target.
                let next = self.state.lock().unwrap().next;
                let mut zero = gst::Buffer::from_mut_slice(to_bytes(&[0.0; SPEECH_OFFSETS_LEN]));
                zero.get_mut().unwrap().set_pts(next);
                let _ = self.srcpad.push(zero);
                self.srcpad.push_event(event)
            }
            _ => gst::Pad::event_default(pad, Some(&*self.obj()), event),
        }
    }
}

#[glib::object_subclass]
impl ObjectSubclass for Wobble {
    const NAME: &'static str = "GstReachyWobble";
    type Type = super::Wobble;
    type ParentType = gst::Element;

    fn with_class(klass: &Self::Class) -> Self {
        let templ = klass.pad_template("sink").unwrap();
        let sinkpad = gst::Pad::builder_from_template(&templ)
            .chain_function(|pad, parent, buffer| {
                Wobble::catch_panic_pad_function(
                    parent,
                    || Err(gst::FlowError::Error),
                    |w| w.sink_chain(pad, buffer),
                )
            })
            .event_function(|pad, parent, event| {
                Wobble::catch_panic_pad_function(parent, || false, |w| w.sink_event(pad, event))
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

impl ObjectImpl for Wobble {
    fn constructed(&self) {
        self.parent_constructed();
        let obj = self.obj();
        obj.add_pad(&self.sinkpad).unwrap();
        obj.add_pad(&self.srcpad).unwrap();
    }
}

impl GstObjectImpl for Wobble {}

impl ElementImpl for Wobble {
    fn metadata() -> Option<&'static gst::subclass::ElementMetadata> {
        static ELEMENT_METADATA: LazyLock<gst::subclass::ElementMetadata> = LazyLock::new(|| {
            gst::subclass::ElementMetadata::new(
                "Reachy Mini head wobbler",
                "Filter/Analyzer/Audio/Robotics",
                "Turns speech into head sway offsets (x, y, z, roll, pitch, yaw) every 50 ms",
                "Pollen Robotics",
            )
        });
        Some(&*ELEMENT_METADATA)
    }

    fn pad_templates() -> &'static [gst::PadTemplate] {
        static PAD_TEMPLATES: LazyLock<Vec<gst::PadTemplate>> = LazyLock::new(|| {
            let audio = gst::Caps::builder("audio/x-raw")
                .field("format", "F32LE")
                .field("channels", 1)
                .field("layout", "interleaved")
                // Below 20 Hz a hop holds no sample.
                .field("rate", gst::IntRange::new(1000, i32::MAX))
                .build();
            vec![
                gst::PadTemplate::new(
                    "src",
                    gst::PadDirection::Src,
                    gst::PadPresence::Always,
                    &gst::Caps::new_empty_simple(SPEECH_OFFSETS_CAPS),
                )
                .unwrap(),
                gst::PadTemplate::new(
                    "sink",
                    gst::PadDirection::Sink,
                    gst::PadPresence::Always,
                    &audio,
                )
                .unwrap(),
            ]
        });
        PAD_TEMPLATES.as_ref()
    }

    fn change_state(
        &self,
        transition: gst::StateChange,
    ) -> Result<gst::StateChangeSuccess, gst::StateChangeError> {
        if transition == gst::StateChange::PausedToReady {
            let mut state = self.state.lock().unwrap();
            state.sway = state.sway.as_ref().map(|_| Sway::new(state.rate));
            state.next = None;
        }
        self.parent_change_state(transition)
    }
}
