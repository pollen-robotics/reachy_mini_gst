// SPDX-License-Identifier: Apache-2.0

//! `reachywobble` against the Python daemon's SwayRollRT
//! (scripts/wobble_ref.py, tests/data/wobble_ref.json).

fn init() {
    use std::sync::Once;
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        gst::init().unwrap();
        gstreachymini::plugin_register_static().expect("reachymini test");
    });
}

fn values(buf: &gst::Buffer) -> Vec<f64> {
    let map = buf.map_readable().unwrap();
    map.as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect()
}

/// wobble_ref.py's signal: 0.5 s silence, 2 s of a swelling 220 Hz tone,
/// 0.6 s silence.
fn signal(rate: u32) -> Vec<f32> {
    use std::f64::consts::TAU;
    (0..(3.1 * f64::from(rate)) as usize)
        .map(|i| {
            let t = i as f64 / f64::from(rate);
            let tone = 0.3 * (0.6 + 0.4 * (TAU * 3.0 * t).sin()) * (TAU * 220.0 * t).sin();
            if (0.5..2.5).contains(&t) {
                tone as f32
            } else {
                0.0
            }
        })
        .collect()
}

#[test]
fn sways_like_python_on_its_playback_timeline() {
    init();
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("data/wobble_ref.json")).unwrap();
    let rate = reference["rate"].as_u64().unwrap() as u32;
    let chunk = reference["chunk"].as_u64().unwrap() as usize;
    let hops: Vec<Vec<f64>> = serde_json::from_value(reference["hops"].clone()).unwrap();

    let mut h = gst_check::Harness::new("reachywobble");
    h.set_src_caps(
        gst::Caps::builder("audio/x-raw")
            .field("format", "F32LE")
            .field("channels", 1)
            .field("layout", "interleaved")
            .field("rate", rate as i32)
            .build(),
    );
    // Stamped from 10 s: the hops' times follow the audio's, not zero.
    let origin = gst::ClockTime::from_seconds(10);
    for (n, pcm) in signal(rate).chunks(chunk).enumerate() {
        let bytes: Vec<u8> = pcm.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut buf = gst::Buffer::from_mut_slice(bytes);
        let first = (n * chunk) as u64;
        buf.get_mut().unwrap().set_pts(
            origin + gst::ClockTime::from_nseconds(first * 1_000_000_000 / u64::from(rate)),
        );
        h.push(buf).unwrap();
    }
    let mut got = Vec::new();
    while let Some(buf) = h.try_pull() {
        got.push(buf);
    }
    assert_eq!(got.len(), hops.len(), "one offset per 50 ms hop");
    let mut moved = 0.0f64;
    for (i, (buf, want)) in got.iter().zip(&hops).enumerate() {
        let v = values(buf);
        for (a, b) in v.iter().zip(want) {
            assert!((a - b).abs() < 1e-6, "hop {i}: {v:?} vs {want:?}");
        }
        moved = moved.max(v[5].abs());
        assert_eq!(
            buf.pts(),
            Some(origin + gst::ClockTime::from_mseconds(50 * i as u64)),
            "hop {i} is stamped with its first sample"
        );
    }
    assert!(moved > 0.01, "the tone sways the head: max yaw {moved}");

    h.push_event(gst::event::Eos::new());
    let last = h.pull().unwrap();
    assert_eq!(values(&last), vec![0.0; 6], "EOS brings the head back");
    assert_eq!(
        last.pts(),
        Some(origin + gst::ClockTime::from_mseconds(50 * hops.len() as u64))
    );
}
