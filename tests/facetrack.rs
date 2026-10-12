// SPDX-License-Identifier: Apache-2.0

//! `reachyfacetrack` against the daemon's head tracking (scripts/facetrack_ref.py):
//! the same scripted faces at 30 fps, as yunettensordec's relation meta, and
//! the 50 Hz control ticks released one by one on the harness test clock.

use gst::glib;
use gst_analytics::prelude::*;

const FRAME_NS: u64 = 33_333_333;
const TICK_NS: u64 = 20_000_000;
const LAST_FRAME: u64 = 140;

/// Python's aim at tick j (j * 20 ms): head row-major x16, body yaw, antennas.
#[rustfmt::skip]
const PYTHON_AIM: [(u64, [f64; 19]); 15] = [
    (1, [0.9999731684385053, 0.006496633412697344, -0.003384694573770562, 0.0, -0.0064995359295295695, 0.9999785188701801, -0.0008472490198065735, 0.0, 0.0033791176004160633, 0.0008692252307851351, 0.9999939129873445, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745, 0.1745]),
    (2, [0.999892139389843, 0.013031006068674683, -0.006775135957349348, 0.0, -0.013042656606717712, 0.9999135325209195, -0.001678269994813119, 0.0, 0.006752680581935396, 0.0017664547473432571, 0.9999756401745914, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745, 0.1745]),
    (5, [0.9993574617225418, 0.03183457206806092, -0.016468871264337576, 0.0, -0.03190371576992808, 0.9994831304466384, -0.0039528309677834255, 0.0, 0.016334522323886037, 0.0044757093104511834, 0.9998565654165695, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745, 0.1745]),
    (25, [0.9829276298563192, 0.16491380771322453, -0.08158866643452449, 0.0, -0.16669514041893418, 0.9858869820079256, -0.015478658469512808, 0.0, 0.07788455961068479, 0.028814835290690333, 0.996545884865027, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745, 0.1745]),
    (49, [0.9262604280248334, 0.3400528828961905, -0.1624981732489405, 0.0, -0.3475302166478163, 0.9374730587225677, -0.019157575161668817, 0.0, 0.14582307084948812, 0.0742179291232439, 0.9865228486987426, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745, 0.1745]),
    (55, [0.9133038661162142, 0.36755867543794907, -0.17543280265525232, 0.0, -0.37633023809025196, 0.9263022416631956, -0.018431196072774523, 0.0, 0.1557292523455711, 0.08285395102250226, 0.9843188623428133, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745, 0.1745]),
    (66, [0.8872585341513193, 0.41069866549399714, -0.20999738031009443, 0.0, -0.4226868827233574, 0.9061728326908163, -0.013660031724430649, 0.0, 0.1846837641734196, 0.10088311778762411, 0.9776065178773027, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745, 0.1745]),
    (75, [0.8549219541507869, 0.4533861292260304, -0.25209020238088825, 0.0, -0.46976128298888503, 0.8827767446244494, -0.005436557265055984, 0.0, 0.22007450855479976, 0.12307004906026803, 0.9676884693477888, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745, 0.1745]),
    (82, [0.8275011171794212, 0.4860870132628055, -0.281000563351846, 0.0, -0.5060993217734456, 0.8624737849104613, 0.0015642386907583526, 0.0, 0.24311597554925934, 0.14091978526618756, 0.9597063282865564, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745, 0.1745]),
    (88, [0.8532735651800037, 0.4937724537928329, -0.1676692781651157, 0.0, -0.504743089169205, 0.8628250327725908, -0.02770156596486547, 0.0, 0.13099098022739694, 0.10826692337174107, 0.9854540255144748, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745, 0.1745]),
    (100, [0.8708052997394746, 0.4891425627131783, -0.04937290034045374, 0.0, -0.49138839752317376, 0.869115816836771, -0.05634837800469211, 0.0, 0.015348378587047951, 0.07332973657757605, 0.9971896394408698, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745, 0.1745]),
    (180, [0.8723604475720083, 0.48796563232600776, -0.029610659915735565, 0.0, -0.48884720619531125, 0.8702399171420268, -0.06091712080915483, 0.0, -0.003957083143528595, 0.06761677514727919, 0.997703519694943, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745, 0.1745]),
    (186, [0.8723604494862922, 0.48796563059044473, -0.029610632119967503, 0.0, -0.4888472025594442, 0.8702399187376305, -0.06091712719201689, 0.0, -0.003957110294160479, 0.06761676713650444, 0.9977035201301675, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745, 0.1745]),
    (200, [0.9986220149284198, 0.052456086197074786, -0.0015589487443764551, 0.0, -0.0524656035685158, 0.9985991218697738, -0.006866894720904543, 0.0, 0.001196554425788303, 0.006939223429297129, 0.999975207410516, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745, 0.1745]),
    (235, [0.9999999841995009, 0.00017770536794516653, -4.66906174861689e-06, 0.0, -0.00017770547707495423, 0.9999999839370006, -2.338294928634715e-05, 0.0, 4.664906398024242e-06, 2.338377863473928e-05, 0.9999999997157188, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.1745, 0.1745]),
];

fn init() {
    use std::sync::Once;
    static INIT: Once = Once::new();

    INIT.call_once(|| {
        gst::init().unwrap();
        gstreachymini::plugin_register_static().expect("reachymini test");
    });
}

/// (nose x, nose y, size), as facetrack_ref.py's face().
type ScriptedFace = (i32, i32, i32);

/// facetrack_ref.py's faces_at.
fn faces_at(k: i32) -> Vec<ScriptedFace> {
    match k {
        0..30 => vec![(166 - k / 6, 52, 40)],
        30..36 => vec![],
        36..50 => vec![(158, 50 + (k - 36) / 4, 40), (30, 150, 60)],
        50..53 => vec![(150, 90, 4)],
        _ => vec![],
    }
}

/// A frame with faces in yunettensordec's layout: face boxes CONTAINing
/// 1x1 eye and nose boxes.
fn frame(k: u64, faces: &[ScriptedFace]) -> gst::Buffer {
    let mut buffer = gst::Buffer::from_mut_slice(vec![0u8; 320 * 192]);
    {
        let b = buffer.get_mut().unwrap();
        b.set_pts(gst::ClockTime::from_nseconds(k * FRAME_NS));
        b.set_duration(gst::ClockTime::from_nseconds(FRAME_NS));
        let mut meta = gst_analytics::AnalyticsRelationMeta::add(b);
        let q = glib::Quark::from_str;
        for &(x, y, size) in faces {
            let face = meta
                .add_od_mtd(q("face"), x - size / 2, y - size / 2, size, size + 10, 0.9)
                .unwrap()
                .id();
            for (kind, px, py) in [
                ("right-eye", x - 8, y - 8),
                ("left-eye", x + 8, y - 8),
                ("nose", x, y),
            ] {
                let point = meta.add_od_mtd(q(kind), px, py, 1, 1, 0.9).unwrap().id();
                meta.set_relation(gst_analytics::RelTypes::CONTAIN, face, point)
                    .unwrap();
            }
        }
    }
    buffer
}

#[test]
fn ticks_at_50hz_like_python_head_tracking() {
    init();
    let mut h = gst_check::Harness::new_parse("reachyfacetrack image-height=180");
    h.use_testclock();
    h.set_src_caps_str("video/x-raw,format=GRAY8,width=320,height=192,framerate=30/1");
    h.play();

    let mut out = Vec::new();
    let mut next_frame = 0;
    for j in 1..=235u64 {
        // Every frame captured by this tick reaches the tracker first.
        while next_frame <= LAST_FRAME && next_frame * FRAME_NS <= j * TICK_NS {
            let faces = faces_at(next_frame as i32);
            assert_eq!(h.push(frame(next_frame, &faces)), Ok(gst::FlowSuccess::Ok));
            next_frame += 1;
        }
        assert!(h.crank_single_clock_wait().is_ok(), "tick {j} never waited");
        let buf = h.pull().expect("target");
        assert_eq!(
            buf.pts(),
            Some(gst::ClockTime::from_nseconds(j * TICK_NS)),
            "tick {j} time"
        );
        let map = buf.map_readable().unwrap();
        out.push(
            map.as_chunks::<8>()
                .0
                .iter()
                .map(|c| f64::from_le_bytes(*c))
                .collect::<Vec<_>>(),
        );
    }

    for (j, expected) in PYTHON_AIM {
        for (i, (a, b)) in out[j as usize - 1].iter().zip(expected).enumerate() {
            assert!((a - b).abs() < 1e-9, "tick {j} value {i}: {a} != {b}");
        }
    }
}

/// With no video at all, targets still come out every 20 ms.
#[test]
fn keeps_ticking_without_frames() {
    init();
    let mut h = gst_check::Harness::new_parse("reachyfacetrack");
    h.use_testclock();
    h.set_src_caps_str("video/x-raw,format=GRAY8,width=320,height=180,framerate=30/1");
    h.play();
    for j in 1..=10u64 {
        assert!(h.crank_single_clock_wait().is_ok());
        let buf = h.pull().expect("target");
        assert_eq!(buf.pts(), Some(gst::ClockTime::from_nseconds(j * TICK_NS)));
    }
}
