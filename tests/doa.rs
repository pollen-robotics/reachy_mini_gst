// SPDX-License-Identifier: Apache-2.0

//! `reachydoasrc mock=true` as a live source on the pipeline clock; without
//! the mic array, a real one refuses to start.

use gst::prelude::*;

fn init() {
    use std::sync::Once;
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        gst::init().unwrap();
        gstreachymini::plugin_register_static().expect("reachymini test");
    });
}

/// Silence straight ahead, at the requested rate, stamped on the clock.
#[test]
fn mock_source_is_live_and_paced() {
    init();
    let pipeline = gst::parse::launch(
        "reachydoasrc mock=true rate=20 num-buffers=6 ! appsink name=out sync=false",
    )
    .unwrap()
    .downcast::<gst::Pipeline>()
    .unwrap();
    let sink = pipeline
        .by_name("out")
        .unwrap()
        .downcast::<gst_app::AppSink>()
        .unwrap();
    pipeline.set_state(gst::State::Playing).unwrap();
    let mut pts = Vec::new();
    while let Some(sample) = sink.try_pull_sample(gst::ClockTime::from_seconds(2)) {
        let buf = sample.buffer_owned().unwrap();
        pts.push(buf.pts().unwrap());
        let map = buf.map_readable().unwrap();
        let v: Vec<f64> = map
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect();
        assert_eq!(v, [std::f64::consts::FRAC_PI_2, 0.0]);
    }
    pipeline.set_state(gst::State::Null).unwrap();
    assert_eq!(pts.len(), 6);
    for w in pts.windows(2) {
        let gap = (w[1] - w[0]).mseconds();
        assert!((49..=51).contains(&gap), "{pts:?}");
    }
}

/// No array (a laptop, a container): an error at start, not a silent source.
#[test]
fn without_the_array_it_does_not_start() {
    init();
    let src = gst::ElementFactory::make("reachydoasrc")
        .property("device", "/nonexistent/usb/001/001")
        .build()
        .unwrap();
    let pipeline = gst::Pipeline::new();
    let sink = gst::ElementFactory::make("fakesink").build().unwrap();
    pipeline.add_many([&src, &sink]).unwrap();
    src.link(&sink).unwrap();
    assert!(pipeline.set_state(gst::State::Playing).is_err());
    pipeline.set_state(gst::State::Null).unwrap();
}
