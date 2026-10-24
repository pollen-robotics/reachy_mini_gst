// SPDX-License-Identifier: Apache-2.0

//! `reachymadgwick` against ahrs' Madgwick (scripts/imu_ref.py), and
//! `reachyimusrc mock=true` as a live source on the pipeline clock.

use gst::prelude::*;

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

/// scripts/imu_ref.py's samples: gyro (rad/s), accel (g).
fn sample(i: u32) -> ([f64; 3], [f64; 3]) {
    let i = f64::from(i);
    let mut gyr = [
        0.3 * (i / 7.0).sin(),
        -0.2 + 0.01 * i,
        0.05 * (i / 3.0).cos(),
    ];
    let mut acc = [0.1 * (i / 5.0).sin(), 0.2, 0.98 + 0.01 * i.cos()];
    if i == 5.0 {
        gyr = [0.0; 3];
    }
    if i == 7.0 {
        acc = [0.0; 3];
    }
    (gyr, acc)
}

#[test]
fn madgwick_matches_ahrs() {
    init();
    // scripts/imu_ref.py's output.
    #[rustfmt::skip]
    let expected = [
        (1, [0.999997369907670, 0.001083880006074, -0.001965234627724, 0.000472477230495]),
        (10, [0.999640063151145, 0.022540446977114, -0.014533239527686, -0.000676270713941]),
        (50, [0.998997587816997, 0.033950949883314, 0.029168947429437, -0.000570126039379]),
    ];
    let mut h = gst_check::Harness::new("reachymadgwick");
    h.set_src_caps_str("application/x-reachy-imu");
    let period = gst::ClockTime::from_mseconds(20);
    for i in 1..=50u32 {
        let (gyr, acc) = sample(i);
        // The accel unit doesn't matter: the filter normalises it.
        let input = [acc[0], acc[1], acc[2], gyr[0], gyr[1], gyr[2], 30.0];
        let mut buf = gst::Buffer::from_slice(
            input
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        let b = buf.get_mut().unwrap();
        b.set_pts(period * u64::from(i));
        b.set_duration(period);
        assert_eq!(h.push(buf), Ok(gst::FlowSuccess::Ok));
        let out = values(&h.pull().unwrap());
        assert_eq!(out.len(), 11);
        assert_eq!(&out[..7], &input, "readings pass through");
        if let Some((_, want)) = expected.iter().find(|(n, _)| *n == i) {
            for (got, want) in out[7..].iter().zip(want) {
                assert!(
                    (got - want).abs() < 1e-12,
                    "step {i}: {:?} vs {want:?}",
                    &out[7..]
                );
            }
        }
    }
}

/// The mock reports a robot at rest at the requested rate, stamped on the
/// pipeline clock; the filter then stays upright.
#[test]
fn mock_source_is_live_and_paced() {
    init();
    let pipeline = gst::parse::launch(
        "reachyimusrc mock=true rate=100 num-buffers=10 ! reachymadgwick ! appsink name=out sync=false",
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
        let v = values(&buf);
        assert_eq!(&v[..7], &[0.0, 0.0, 9.80665, 0.0, 0.0, 0.0, 30.0]);
        assert_eq!(&v[7..], &[1.0, 0.0, 0.0, 0.0], "zero gyro keeps q");
    }
    pipeline.set_state(gst::State::Null).unwrap();
    assert_eq!(pts.len(), 10);
    for w in pts.windows(2) {
        let gap = (w[1] - w[0]).mseconds();
        assert!((9..=11).contains(&gap), "{pts:?}");
    }
}
