// SPDX-License-Identifier: Apache-2.0

//! navfloormask and navscan on synthetic logits: the mask navfloormask pushes
//! is navette-core's drive_mask, and the scan navscan makes of it is
//! navette-core's FreeSpace::scan, for the same rays, 'up' and height.

use gst::prelude::*;
use gstreachymini::navette::scan_from_bytes;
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

/// 3-channel logits: floor below `row`, a wall above, a strip of 'under'
/// (floor with something low above it) at the bottom left.
fn logits(row: usize) -> Vec<f32> {
    let px = H * W;
    let mut z = vec![0.0f32; 3 * px];
    for i in 0..px {
        let floor = i / W >= row;
        z[i] = if floor { -4.0 } else { 4.0 }; // not floor
        z[px + i] = if floor { 4.0 } else { -4.0 }; // floor
        z[2 * px + i] = if i / W > 170 && i % W < 40 { 6.0 } else { -6.0 }; // under
    }
    z
}

/// An RGB frame carrying the logits as onnxinference attaches them.
fn frame_with_logits(z: &[f32], dims: &[usize]) -> gst::Buffer {
    let mut buffer = gst::Buffer::with_size(W * H * 3).unwrap();
    let b = buffer.get_mut().unwrap();
    b.set_pts(gst::ClockTime::from_mseconds(400));
    let data =
        gst::Buffer::from_mut_slice(z.iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<u8>>());
    let tensor = gst_analytics::Tensor::new_simple(
        gst::glib::Quark::from_str("floor-seg-out-logits"),
        gst_analytics::TensorDataType::Float32,
        data,
        gst_analytics::TensorDimOrder::RowMajor,
        dims,
    );
    gst_analytics::TensorMeta::add(b).set(gst::glib::Slice::from(vec![tensor]));
    buffer
}

fn expected_mask() -> Vec<bool> {
    let (p_floor, p_under) = seg_probs(&logits(120), H * W);
    drive_mask(&p_floor, p_under.as_deref(), 0.7, Some(0.5))
}

#[test]
fn floor_mask_is_navette_cores_drive_mask() {
    init();
    let mut h = gst_check::Harness::new("navfloormask");
    h.set_src_caps_str("video/x-raw,format=RGB,width=320,height=192,framerate=15/2");
    h.push(frame_with_logits(&logits(120), &[1, 3, H, W]))
        .unwrap();
    let out = h.pull().unwrap();
    assert_eq!(out.pts(), Some(gst::ClockTime::from_mseconds(400)));
    let info =
        gst_video::VideoInfo::from_caps(&h.sinkpad().unwrap().current_caps().unwrap()).unwrap();
    assert_eq!(
        (info.format(), info.width(), info.height()),
        (gst_video::VideoFormat::Gray8, 320, 192)
    );

    let map = out.map_readable().unwrap();
    let stride = info.stride()[0] as usize;
    let got: Vec<bool> = (0..H)
        .flat_map(|r| map[r * stride..r * stride + W].iter().map(|&p| p == 255))
        .collect();
    let want = expected_mask();
    assert_eq!(got, want);
    assert!(
        !want[180 * W + 10] && want[180 * W + 100],
        "'under' is not drivable, plain floor is"
    );
}

#[test]
fn a_tensor_of_another_size_is_an_error() {
    init();
    let mut h = gst_check::Harness::new("navfloormask");
    h.set_src_caps_str("video/x-raw,format=RGB,width=320,height=192,framerate=15/2");
    let z = vec![0.0f32; 3 * 96 * 160];
    assert!(h.push(frame_with_logits(&z, &[1, 3, 96, 160])).is_err());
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
    h.set_src_caps_str("video/x-raw,format=GRAY8,width=320,height=192,framerate=15/2");
    let mask = expected_mask();
    let mut buffer = gst::Buffer::from_mut_slice(
        mask.iter()
            .map(|&m| if m { 255u8 } else { 0 })
            .collect::<Vec<u8>>(),
    );
    buffer
        .get_mut()
        .unwrap()
        .set_pts(gst::ClockTime::from_mseconds(400));
    h.push(buffer).unwrap();
    let out = h.pull().unwrap();
    assert_eq!(out.pts(), Some(gst::ClockTime::from_mseconds(400)));
    let caps = h.sinkpad().unwrap().current_caps().unwrap();
    assert_eq!(
        caps.structure(0).unwrap().get::<i32>("sectors").unwrap(),
        180
    );

    let map = out.map_readable().unwrap();
    let (camera_height, got) = scan_from_bytes(&map).expect("a scan");
    let mut fs = FreeSpace::new(rays, low, (H, W), ScanParams::default()).unwrap();
    let want = fs.scan(&mask, &up_from_pitch(15.0), 0.27).unwrap();
    assert_eq!((camera_height, &got), (0.27, &want));
    // The wall is seen ahead, at a finite distance within range.
    let ahead = (0..got.len())
        .find(|&k| got.bearing_deg[k].abs() <= 1.0 && got.seen[k])
        .expect("a seen sector ahead");
    assert!(
        got.obstacle[ahead] < 2.5,
        "obstacle ahead: {}",
        got.obstacle[ahead]
    );
    std::fs::remove_file(path).unwrap();
}
