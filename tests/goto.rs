// SPDX-License-Identifier: Apache-2.0

//! `reachygoto` against the daemon's GotoMove (scripts/goto_ref.py).

fn init() {
    use std::sync::Once;
    static INIT: Once = Once::new();

    INIT.call_once(|| {
        gst::init().unwrap();
        gstreachymini::plugin_register_static().expect("reachymini test");
    });
}

/// Runs a reachygoto to EOS and returns (pts, target) per buffer.
fn run(description: &str) -> Vec<(gst::ClockTime, Vec<f64>)> {
    init();
    let mut h = gst_check::Harness::new_parse(description);
    h.play();
    let mut out = Vec::new();
    while let Some(buf) = h.pull_until_eos().expect("pull") {
        let map = buf.map_readable().unwrap();
        let values = map
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c));
        out.push((buf.pts().unwrap(), values.collect()));
    }
    out
}

fn check(out: &[(gst::ClockTime, Vec<f64>)], i: usize, expected: &[f64; 19]) {
    for (j, (a, b)) in out[i].1.iter().zip(expected).enumerate() {
        assert!((a - b).abs() < 1e-9, "buffer {i} value {j}: {a} != {b}");
    }
}

/// wake_up's lift: sleep pose to init pose, 20 ms per magic-mm = 1.4624 s.
#[rustfmt::skip]
const LIFT_REF: [(usize, [f64; 19]); 5] = [
    (0, [0.910768663921785, 0.004027475599764295, 0.4128973483305745, -0.021, -0.004027475599764548, 0.9999915109767017, -0.0008702958275417739, 0.001, -0.4128973483305744, -0.0008702958275417764, 0.9107771529450844, -0.044, 0.0, 0.0, 0.0, 1.0, 0.0, -3.05, 3.05]),
    (10, [0.9143574343793109, 0.003948061302112748, 0.40488874398683755, -0.020567012632944207, -0.003955869058142062, 0.9999918414559367, -0.0008173870324939098, 0.000979381553949724, -0.4048886677782905, -0.0008543029444013134, 0.9143655925674375, -0.043092788373787855, 0.0, 0.0, 0.0, 1.0, 0.0, -2.9907116583824314, 2.9907116583824314]),
    (36, [0.9761275410538964, 0.00211800726720332, 0.21718779349053957, -0.010801731704753636, -0.0021692679235257436, 0.999997647132703, -2.394792667061374e-06, 0.0005143681764168398, -0.2171872875486709, -0.0004688008907227581, 0.9761298388805542, -0.022632199762340946, 0.0, 0.0, 0.0, 1.0, 0.0, -1.6535656912866226, 1.6535656912866226]),
    (72, [0.9999999998877994, 1.4846740892124288e-07, 1.4979278886511093e-05, -7.390519806173279e-07, -1.4846790522953577e-07, 0.9999999999999889, 3.311721144793845e-08, 3.519295145798865e-08, -1.4979278881245545e-05, -3.311943521611571e-08, 0.9999999998878104, -1.5484898641462963e-06, 0.0, 0.0, 0.0, 1.0, 0.0, -0.17460119733191748, 0.17460119733191748]),
    // The end, exactly on the target.
    (74, [0.9999999999999999, -1.2791096096345832e-16, 3.2514768945018706e-16, 0.0, -9.131286465801032e-17, 1.0000000000000004, 1.0848581317859338e-16, 0.0, 8.89505997922551e-17, 6.182327330466877e-17, 1.0000000000000004, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745000000000001, 0.1745000000000001]),
];

#[test]
fn default_goto_is_wake_up_lift() {
    let out = run("reachygoto");

    // Grid points k * 20 ms before 1.4624 s (k = 0..=73), then the end.
    assert_eq!(out.len(), 75);
    for (k, (pts, _)) in out[..74].iter().enumerate() {
        assert_eq!(pts.nseconds(), k as u64 * 20_000_000);
    }
    assert_eq!(out[74].0.nseconds(), 1_462_416_588);
    for (i, expected) in &LIFT_REF {
        check(&out, *i, expected);
    }
}

#[test]
fn nod_with_pose_properties() {
    let out = run(
        "reachygoto start-head=\"<0.0, 0.0, 0.0, 0.0, 0.0, 0.0>\" head=\"<0.0, 0.0, 0.0, 20.0, 0.0, 0.0>\" \
         start-antennas=\"<-0.1745, 0.1745>\" antennas=\"<-0.1745, 0.1745>\" duration=0.2",
    );

    assert_eq!(out.len(), 11);
    #[rustfmt::skip]
    let refs: [(usize, [f64; 19]); 2] = [
        (3, [1.0, 0.0, 0.0, 0.0, 0.0, 0.9983801721763902, -0.056894918973855485, 0.0, 0.0, 0.056894918973855485, 0.9983801721763902, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745, 0.1745]),
        (7, [1.0, 0.0, 0.0, 0.0, 0.0, 0.9576296888750588, -0.2880023940613306, 0.0, 0.0, 0.2880023940613306, 0.9576296888750588, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745, 0.1745]),
    ];
    for (i, expected) in &refs {
        check(&out, *i, expected);
    }
}
