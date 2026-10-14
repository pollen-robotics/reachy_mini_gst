// SPDX-License-Identifier: Apache-2.0

//! Face tracking session: stand up, track faces until Ctrl-C, go to sleep.
//!
//!     face_tracking [--port /dev/ttyAMA3] [--model yunet_gst.onnx] [--pitch-trim 15]
//!                   [--sounds <dir with wake_up.wav, go_sleep.wav>] [--audio-device reachymini_audio_sink]
//!
//! Each phase is its own pipeline, built element by element. Torque stays
//! on between them, and each reachyminisink pins its goals to the present
//! pose when it starts, so the head never snaps. Moves start from the
//! measured pose (reachyminisrc ! reachyfk), as the daemon's goto_target
//! does. The daemon's sounds play in the pipeline of their move, on its clock.

use std::error::Error;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use gst::prelude::*;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

// The daemon's poses (reachy_mini.py).
#[rustfmt::skip]
const SLEEP_HEAD_POSE: [f64; 16] = [
    0.911, 0.004, 0.413, -0.021,
    -0.004, 1.0, -0.001, 0.001,
    -0.413, -0.001, 0.911, -0.044,
    0.0, 0.0, 0.0, 1.0,
];
const SLEEP_ANTENNAS: [f64; 2] = [-3.05, 3.05];
const INIT_HEAD_POSE: [f64; 6] = [0.0; 6];
const INIT_ANTENNAS: [f64; 2] = [-0.1745, 0.1745];
// wake_up's nod: roll 20 degrees, as <x, y, z, roll, pitch, yaw>.
const NOD_HEAD_POSE: [f64; 6] = [0.0, 0.0, 0.0, 20.0, 0.0, 0.0];

/// One goto: head (6 or 16 values), antennas, duration in s (0: wake_up's
/// lift timing, 20 ms per magic-mm).
struct Move<'a> {
    head: &'a [f64],
    antennas: [f64; 2],
    duration: f64,
}

static QUIT: AtomicBool = AtomicBool::new(false);

unsafe extern "C" {
    fn signal(signum: i32, handler: extern "C" fn(i32)) -> usize;
}

/// SIGINT: only flags it (an atomic store is async-signal-safe).
extern "C" fn on_sigint(_: i32) {
    QUIT.store(true, Ordering::SeqCst);
}

struct Args {
    port: String,
    model: String,
    pitch_trim: f64,
    sounds: String,
    audio_device: String,
}

fn args() -> Result<Args> {
    let mut a = Args {
        port: "/dev/ttyAMA3".into(),
        model: "/tmp/reachy_gst/face_detection_yunet_2026may_gst.onnx".into(),
        pitch_trim: 15.0,
        sounds: "/venvs/mini_daemon/lib/python3.12/site-packages/reachy_mini/assets".into(),
        audio_device: "reachymini_audio_sink".into(),
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let value = it.next().ok_or(format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--port" => a.port = value,
            "--model" => a.model = value,
            "--pitch-trim" => a.pitch_trim = value.parse()?,
            "--sounds" => a.sounds = value,
            "--audio-device" => a.audio_device = value,
            _ => return Err(format!("unknown option {flag}").into()),
        }
    }
    Ok(a)
}

fn make<'a>(factory: &'a str, name: &str) -> gst::element_factory::ElementBuilder<'a> {
    gst::ElementFactory::make(factory).name(name)
}

fn capsfilter(name: &str, caps: gst::Caps) -> Result<gst::Element> {
    Ok(make("capsfilter", name).property("caps", caps).build()?)
}

fn motors(port: &str, sync: bool) -> Result<gst::Element> {
    Ok(make("reachyminisink", "motors")
        .property("serial-port", port)
        .property("sync", sync)
        .build()?)
}

fn pipeline(name: &str, elements: &[&gst::Element]) -> Result<gst::Pipeline> {
    let pipeline = gst::Pipeline::with_name(name);
    pipeline.add_many(elements)?;
    Ok(pipeline)
}

/// Plays a pipeline until EOS. On Ctrl-C, if `stop_on_quit`, sends EOS so
/// it ends cleanly (sources first, the sink last). Errors end it too.
/// `before_stop` runs after the end, before the pipeline goes to NULL.
/// Bus handling as reachy_mini's handle_default_bus_message: warnings logged,
/// latency recalculated on LATENCY.
fn run(pipeline: &gst::Pipeline, stop_on_quit: bool, before_stop: impl FnOnce()) -> Result<()> {
    let bus = pipeline.bus().ok_or("pipeline without a bus")?;
    pipeline.set_state(gst::State::Playing)?;
    let mut eos_sent: Option<Instant> = None;
    let result = loop {
        if stop_on_quit && eos_sent.is_none() && QUIT.load(Ordering::SeqCst) {
            pipeline.send_event(gst::event::Eos::new());
            eos_sent = Some(Instant::now());
        }
        if eos_sent.is_some_and(|t| t.elapsed() > Duration::from_secs(5)) {
            break Err("no EOS 5 s after Ctrl-C".into());
        }
        let Some(msg) = bus.timed_pop(gst::ClockTime::from_mseconds(100)) else {
            continue;
        };
        match msg.view() {
            gst::MessageView::Eos(_) => break Ok(()),
            // Graph with negotiated caps, if GST_DEBUG_DUMP_DOT_DIR is set.
            gst::MessageView::StateChanged(c)
                if c.src() == Some(pipeline.upcast_ref()) && c.current() == gst::State::Playing =>
            {
                pipeline.debug_to_dot_file_with_ts(gst::DebugGraphDetails::all(), pipeline.name());
            }
            gst::MessageView::Error(e) => {
                break Err(format!(
                    "{}: {} ({:?})",
                    e.src().map(|s| s.path_string()).unwrap_or_default(),
                    e.error(),
                    e.debug()
                )
                .into());
            }
            gst::MessageView::Warning(w) => eprintln!(
                "Warning from {}: {} ({:?})",
                w.src().map(|s| s.path_string()).unwrap_or_default(),
                w.error(),
                w.debug()
            ),
            // An element's latency changed: redistribute it, or the sinks
            // (audio and motors) stop agreeing on when to render.
            gst::MessageView::Latency(_) => {
                let _ = pipeline.recalculate_latency();
            }
            _ => (),
        }
    };
    before_stop();
    pipeline.set_state(gst::State::Null)?;
    result
}

/// The measured head pose, body yaw and antennas (reachyfk's 19 values).
fn measured(port: &str) -> Result<Vec<f64>> {
    let positions = make("reachyminisrc", "positions")
        .property("serial-port", port)
        .property("num-buffers", 1i32)
        .build()?;
    let fk = make("reachyfk", "fk").build()?;
    let out = make("fakesink", "out").build()?;
    let p = pipeline("measure", &[&positions, &fk, &out])?;
    gst::Element::link_many([&positions, &fk, &out])?;

    let pose = Arc::new(Mutex::new(None));
    let slot = pose.clone();
    let pad = out.static_pad("sink").unwrap();
    pad.add_probe(gst::PadProbeType::BUFFER, move |_, info| {
        if let Some(map) = info.buffer().and_then(|b| b.map_readable().ok()) {
            let values = map
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| f64::from_le_bytes(*c));
            *slot.lock().unwrap() = Some(values.collect::<Vec<_>>());
        }
        gst::PadProbeReturn::Ok
    });
    run(&p, false, || {})?;
    let pose = pose.lock().unwrap().take();
    pose.ok_or_else(|| "no pose read".into())
}

/// Gotos chained from the measured pose, like the daemon's goto_target, with
/// an optional sound played alongside from the start. The pipeline ends when
/// both the moves and the sound have; with `torque_off`, the motors are then
/// disabled (goto_sleep's end).
fn goto(a: &Args, moves: &[Move], sound: Option<&str>, torque_off: bool) -> Result<()> {
    let measured = measured(&a.port)?;
    let ik = make("reachyik", "ik").build()?;
    // Synced on the clock: the sink paces the moves.
    let sink = motors(&a.port, true)?;
    let p = pipeline("goto", &[&ik, &sink])?;
    gst::Element::link_many([&ik, &sink])?;

    let array = |v: &[f64]| gst::Array::new(v.iter().copied());
    let concat = make("concat", "moves").build()?;
    p.add(&concat)?;
    concat.link(&ik)?;
    // Each move starts where the previous one ends.
    let (mut head, mut body_yaw, mut antennas) =
        (&measured[..16], measured[16], [measured[17], measured[18]]);
    for (i, m) in moves.iter().enumerate() {
        let goto = make("reachygoto", &format!("goto{i}"))
            .property("start-head", array(head))
            .property("start-body-yaw", body_yaw)
            .property("start-antennas", array(&antennas))
            .property("head", array(m.head))
            .property("antennas", array(&m.antennas))
            .property("duration", m.duration)
            .build()?;
        p.add(&goto)?;
        goto.link(&concat)?;
        (head, body_yaw, antennas) = (m.head, 0.0, m.antennas);
    }

    if let Some(sound) = sound {
        let file = make("filesrc", "sound")
            .property("location", format!("{}/{sound}", a.sounds))
            .build()?;
        let parse = make("wavparse", "wav").build()?;
        let convert = make("audioconvert", "convert").build()?;
        let resample = make("audioresample", "resample").build()?;
        let speaker = make("alsasink", "speaker")
            .property("device", &a.audio_device)
            .build()?;
        let audio = [&file, &parse, &convert, &resample, &speaker];
        p.add_many(audio)?;
        gst::Element::link_many(audio)?;
    }
    run(&p, false, || {
        if torque_off {
            sink.set_property_from_str("mode", "disabled");
        }
    })
}

fn track(a: &Args) -> Result<()> {
    // Measured head pose, for the look-at at each frame's capture time.
    let positions = make("reachyminisrc", "positions")
        .property("serial-port", &a.port)
        .build()?;
    let fk = make("reachyfk", "fk").build()?;

    // Camera to face detections, at the daemon's 10 fps detection rate.
    let camera = make("libcamerasrc", "camera").build()?;
    let camera_caps = capsfilter(
        "camera_caps",
        gst::Caps::builder("video/x-raw")
            .field("width", 1280i32)
            .field("height", 720i32)
            .build(),
    )?;
    let rate = make("videorate", "rate")
        .property("drop-only", true)
        .build()?;
    let rate_caps = capsfilter(
        "rate_caps",
        gst::Caps::builder("video/x-raw")
            .field("framerate", gst::Fraction::new(10, 1))
            .build(),
    )?;
    // The ISP converts and scales.
    let scale = make("v4l2convert", "scale").build()?;
    let scale_caps = capsfilter(
        "scale_caps",
        gst::Caps::builder("video/x-raw")
            .field("format", "RGB")
            .field("width", 320i32)
            .field("height", 180i32)
            .build(),
    )?;
    // Inference gets its own thread and only ever the newest frame.
    let latest = make("queue", "latest")
        .property_from_str("leaky", "downstream")
        .property("max-size-buffers", 1u32)
        .build()?;
    let onnx = make("onnxinference", "onnx")
        .property("model-file", &a.model)
        .property_from_str("input-image-format", "chw")
        .build()?;
    let decoder = make("yunettensordec", "decoder").build()?;

    // Faces to 50 Hz head targets, to the motors.
    let tracker = make("reachyfacetrack", "tracker")
        .property("pitch-trim", a.pitch_trim)
        .build()?;
    let ik = make("reachyik", "ik").build()?;
    // Targets leave at their tick: no clock wait in the sink.
    let sink = motors(&a.port, false)?;

    let video = [
        &camera,
        &camera_caps,
        &rate,
        &rate_caps,
        &scale,
        &scale_caps,
        &latest,
        &onnx,
        &decoder,
    ];
    let p = pipeline("track", &[&positions, &fk, &tracker, &ik, &sink])?;
    p.add_many(video)?;
    gst::Element::link_many(video)?;
    decoder.link_pads(Some("src"), &tracker, Some("sink"))?;
    gst::Element::link_many([&positions, &fk])?;
    fk.link_pads(Some("src"), &tracker, Some("pose"))?;
    gst::Element::link_many([&tracker, &ik, &sink])?;
    run(&p, true, || {})
}

fn main() -> Result<()> {
    let a = args()?;
    gst::init()?;
    gstreachymini::plugin_register_static()?;
    unsafe {
        signal(2 /* SIGINT */, on_sigint)
    };

    // wake_up: lift to the init pose, then a roll nod with its sound.
    println!("Standing up");
    let init = |duration| Move {
        head: &INIT_HEAD_POSE,
        antennas: INIT_ANTENNAS,
        duration,
    };
    let nod = Move {
        head: &NOD_HEAD_POSE,
        antennas: INIT_ANTENNAS,
        duration: 0.2,
    };
    let mut result = goto(&a, &[init(0.0)], None, false).and_then(|()| {
        std::thread::sleep(Duration::from_millis(100));
        goto(&a, &[nod, init(0.2)], Some("wake_up.wav"), false)
    });
    if result.is_ok() && !QUIT.load(Ordering::SeqCst) {
        println!("Tracking faces, Ctrl-C to stop");
        result = track(&a);
    }

    // goto_sleep: back to init, then down onto the body with its sound, then
    // torque off once the sound is over.
    if QUIT.load(Ordering::SeqCst) {
        println!();
    }
    println!("Going to sleep");
    let down = Move {
        head: &SLEEP_HEAD_POSE,
        antennas: SLEEP_ANTENNAS,
        duration: 2.0,
    };
    let slept = goto(&a, &[init(1.0)], None, false).and_then(|()| {
        std::thread::sleep(Duration::from_millis(200));
        goto(&a, &[down], Some("go_sleep.wav"), true)
    });
    result.and(slept)
}
