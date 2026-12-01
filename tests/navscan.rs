// SPDX-License-Identifier: Apache-2.0

//! navscan on synthetic logits: the scan it pushes is navette-core's, called
//! as Navette's runtime calls it, for the same mask, rays, 'up' and height.

use gst::prelude::*;
use navette_core::geometry::up_from_pitch;
use navette_core::scan::{FreeSpace, ScanParams, drive_mask, seg_probs};

const H: usize = 192;
const W: usize = 320;

fn init() {
    use std::sync::Once;
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        gst::init().unwrap();
        gstreachymini::plugin_register_static().expect("reachymini test");
    });
}

/// Pinhole rays (z = 1) of every mask pixel, through its centre (dv 0) or lower edge (dv 0.5).
fn pinhole(f: f64, dv: f64) -> Vec<[f64; 3]> {
    (0..H)
        .flat_map(|v| {
            (0..W).map(move |u| {
                let x = (u as f64 + 0.5 - W as f64 / 2.0) / f;
                let y = (v as f64 + 0.5 + dv - H as f64 / 2.0) / f;
                [x, y, 1.0]
            })
        })
        .collect()
}

/// 3-channel logits: floor below `row`, a wall above, 'under' off.
fn logits(row: usize) -> Vec<f32> {
    let px = H * W;
    let mut z = vec![0.0f32; 3 * px];
    for i in 0..px {
        let floor = i / W >= row;
        z[i] = if floor { -4.0 } else { 4.0 }; // not floor
        z[px + i] = if floor { 4.0 } else { -4.0 }; // floor
        z[2 * px + i] = -6.0; // under
    }
    z
}

#[test]
fn scan_is_navette_cores() {
    init();
    let (rays, low) = (pinhole(250.0, 0.0), pinhole(250.0, 0.5));
    let path = std::env::temp_dir().join(format!("navscan-rays-{}.bin", std::process::id()));
    let bytes: Vec<u8> = rays
        .iter()
        .chain(&low)
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    std::fs::write(&path, bytes).unwrap();

    let mut h = gst_check::Harness::new("navscan");
    h.element()
        .unwrap()
        .set_property("rays-file", path.to_str().unwrap());
    h.set_src_caps_str("video/x-raw,format=RGB,width=320,height=192,framerate=15/2");
    let z = logits(120);
    let mut buffer = gst::Buffer::with_size(W * H * 3).unwrap();
    {
        let b = buffer.get_mut().unwrap();
        b.set_pts(gst::ClockTime::from_mseconds(400));
        let data = gst::Buffer::from_mut_slice(
            z.iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<u8>>(),
        );
        let tensor = gst_analytics::Tensor::new_simple(
            gst::glib::Quark::from_str("floor-seg-out-logits"),
            gst_analytics::TensorDataType::Float32,
            data,
            gst_analytics::TensorDimOrder::RowMajor,
            &[1, 3, H, W],
        );
        let mut meta = gst_analytics::TensorMeta::add(b);
        meta.set(gst::glib::Slice::from(vec![tensor]));
    }
    h.push(buffer).unwrap();
    let out = h.pull().unwrap();
    assert_eq!(out.pts(), Some(gst::ClockTime::from_mseconds(400)));
    let caps = h.sinkpad().unwrap().current_caps().unwrap();
    assert_eq!(
        caps.structure(0).unwrap().get::<i32>("sectors").unwrap(),
        180
    );

    let map = out.map_readable().unwrap();
    let got: Vec<f64> = map
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    let (p_floor, p_under) = seg_probs(&z, H * W);
    let mask = drive_mask(&p_floor, p_under.as_deref(), 0.7, Some(0.5));
    let mut fs = FreeSpace::new(rays, low, (H, W), ScanParams::default()).unwrap();
    let want = fs.scan(&mask, &up_from_pitch(15.0), 0.27).unwrap();
    assert_eq!(got.len(), want.len() * 6);
    let rows: Vec<&[f64]> = got.chunks(6).collect();
    for (k, row) in rows.iter().enumerate() {
        let flag = |b: bool| if b { 1.0 } else { 0.0 };
        let expect = [
            want.bearing_deg[k],
            flag(want.seen[k]),
            want.obstacle[k],
            flag(want.near[k]),
            want.floor[k],
            want.closest[k],
        ];
        for (a, b) in row.iter().zip(expect) {
            assert!(
                a == &b || (a.is_nan() && b.is_nan()),
                "sector {k}: {row:?} vs {expect:?}"
            );
        }
    }
    // The wall is seen ahead, at a finite distance within range.
    let ahead = rows
        .iter()
        .find(|r| r[0].abs() <= 1.0 && r[1] == 1.0)
        .expect("a seen sector ahead");
    assert!(
        ahead[2].is_finite() && ahead[2] < 2.5,
        "obstacle ahead: {ahead:?}"
    );
    std::fs::remove_file(path).unwrap();
}
