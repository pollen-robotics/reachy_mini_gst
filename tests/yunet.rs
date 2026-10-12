// SPDX-License-Identifier: Apache-2.0

//! `onnxinference ! yunettensordec` against the daemon's FaceDetector
//! (scripts/yunet_ref.py), on the synthetic frame tests/data/yunet_frame.bgr.
//! Needs Debian's onnxinference and the tensor-id model copy
//! (scripts/yunet_gst_model.py) in target-docker/models.

use gst::glib;
use gst_analytics::prelude::*;

const MODEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/target-docker/models/face_detection_yunet_2026may_gst.onnx"
);
const FRAME: &[u8] = include_bytes!("data/yunet_frame.bgr");

/// FaceDetector at score 0.015: [x, y, w, h, right eye, left eye, nose].
#[rustfmt::skip]
const PYTHON_FACES: [[f64; 10]; 15] = [
    [300.25927734375, 30.63591766357422, 17.684656143188477, 26.099611282348633, 306.36334228515625, 37.13694763183594, 310.8112487792969, 36.176124572753906, 306.7100830078125, 42.85513687133789],
    [286.03521728515625, 42.94773864746094, 18.615358352661133, 25.01222038269043, 291.90289306640625, 50.676509857177734, 298.8294982910156, 49.55671691894531, 295.18206787109375, 56.71928024291992],
    [236.8765106201172, 108.17790985107422, 18.715450286865234, 22.40712547302246, 242.97213745117188, 114.92890167236328, 250.35784912109375, 115.23985290527344, 245.3870391845703, 122.37445831298828],
    [143.38180541992188, 140.7963104248047, 16.709447860717773, 21.045101165771484, 148.53704833984375, 148.89691162109375, 156.41049194335938, 148.91258239746094, 152.34579467773438, 152.8729248046875],
    [305.6008605957031, 140.51487731933594, 15.921111106872559, 23.040973663330078, 308.79156494140625, 148.59828186035156, 313.39996337890625, 148.65074157714844, 310.4475402832031, 151.766357421875],
    [29.654773712158203, 93.97332000732422, 16.889516830444336, 21.087982177734375, 34.32117462158203, 99.31103515625, 41.774375915527344, 99.95174407958984, 35.891929626464844, 104.90904998779297],
    [156.02203369140625, 73.98924255371094, 20.00235939025879, 23.284343719482422, 162.90213012695312, 79.97402954101562, 170.51124572753906, 79.7409439086914, 167.28012084960938, 85.8609848022461],
    [192.7422332763672, 126.34681701660156, 14.688468933105469, 18.966882705688477, 196.50921630859375, 133.54148864746094, 204.0216064453125, 133.5544891357422, 200.48182678222656, 137.681884765625],
    [172.79249572753906, 47.43277359008789, 19.952449798583984, 22.135597229003906, 179.8413543701172, 54.10584259033203, 187.723876953125, 54.261417388916016, 183.60824584960938, 61.29714584350586],
    [-0.45746326446533203, 74.14332580566406, 15.415846824645996, 23.05599594116211, 2.8838305473327637, 82.8687973022461, 6.139010429382324, 82.8634033203125, 3.7430105209350586, 86.48529052734375],
    [128.22720336914062, 26.139240264892578, 16.944917678833008, 20.892641067504883, 132.8202667236328, 35.028079986572266, 139.5538787841797, 35.02347946166992, 136.13780212402344, 38.970680236816406],
    [102.8818359375, 164.7015380859375, 29.63788604736328, 25.017105102539062, 112.16905212402344, 177.4593963623047, 122.7166519165039, 178.01116943359375, 117.98912811279297, 186.9559326171875],
    [0.22432422637939453, 172.142822265625, 17.644065856933594, 20.564132690429688, 4.493582248687744, 179.01806640625, 5.691241264343262, 178.99063110351562, 3.784970998764038, 182.06130981445312],
    [300.11370849609375, 56.12855911254883, 15.704486846923828, 24.455360412597656, 304.48175048828125, 59.92749786376953, 310.98846435546875, 60.7471809387207, 305.7189636230469, 66.61381530761719],
    [292.0359191894531, 125.44112396240234, 18.871782302856445, 28.017324447631836, 297.48175048828125, 132.8154296875, 306.8736572265625, 133.76641845703125, 300.19903564453125, 139.26986694335938],
];

fn init() {
    use std::sync::Once;
    static INIT: Once = Once::new();

    INIT.call_once(|| {
        gst::init().unwrap();
        gstreachymini::plugin_register_static().expect("reachymini test");
    });
}

/// Faces read back from the relation meta: [x, y, w, h, right eye, left eye, nose].
fn faces(buffer: &gst::BufferRef) -> Vec<[f64; 10]> {
    let meta = buffer
        .meta::<gst_analytics::AnalyticsRelationMeta>()
        .expect("relation meta");
    let quark = glib::Quark::from_str;
    let mut out = Vec::new();
    for face in meta.iter::<gst_analytics::AnalyticsODMtd>() {
        if face.obj_type() != Some(quark("face")) {
            continue;
        }
        let l = face.location().unwrap();
        let mut f = [
            l.x as f64, l.y as f64, l.w as f64, l.h as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        for point in meta.iter_direct_related::<gst_analytics::AnalyticsODMtd>(
            face.id(),
            gst_analytics::RelTypes::CONTAIN,
        ) {
            let p = point.location().unwrap();
            let slot = match point.obj_type().map(|q| q.as_str().to_string()).as_deref() {
                Some("right-eye") => 4,
                Some("left-eye") => 6,
                Some("nose") => 8,
                other => panic!("unexpected landmark {other:?}"),
            };
            f[slot] = p.x as f64;
            f[slot + 1] = p.y as f64;
        }
        out.push(f);
    }
    out
}

#[test]
fn decodes_like_python_face_detector() {
    init();
    assert!(
        std::path::Path::new(MODEL).exists(),
        "{MODEL} missing: run scripts/yunet_gst_model.py"
    );
    let mut h = gst_check::Harness::new_parse(&format!(
        "videoconvert ! video/x-raw,format=RGB ! videobox bottom=-12 ! onnxinference model-file={MODEL} input-image-format=chw \
         ! yunettensordec score-threshold=0.015"
    ));
    h.set_src_caps_str("video/x-raw,format=BGR,width=320,height=180,framerate=30/1");
    assert_eq!(
        h.push(gst::Buffer::from_slice(FRAME)),
        Ok(gst::FlowSuccess::Ok)
    );
    let out = h.pull().expect("buffer");
    let ours = faces(&out);

    assert_eq!(ours.len(), PYTHON_FACES.len(), "face count, ours: {ours:?}");
    // Boxes are whole pixels (0.5 px rounding) and the ONNX Runtime versions
    // differ (pip vs Debian 1.21), hence 1 px.
    for py in &PYTHON_FACES {
        let close = |f: &[f64; 10]| f.iter().zip(py).all(|(a, b)| (a - b).abs() <= 1.0);
        assert!(
            ours.iter().any(close),
            "no match for Python face {py:?} in {ours:?}"
        );
    }
}
