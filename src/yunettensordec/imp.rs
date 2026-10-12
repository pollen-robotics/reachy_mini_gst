// SPDX-License-Identifier: Apache-2.0

//! Decodes YuNet output tensors into face detections.
//!
//! Port of reachy_mini's `vision/face_detector.py` `FaceDetector._decode`:
//! per stride, score = sqrt(cls * obj), anchor-relative boxes and landmarks,
//! then greedy IoU non-maximum suppression. Reads the tensors that
//! `onnxinference` attaches (ids `yunet-2026may-out-<output>`, see
//! scripts/yunet_gst_model.py) and adds an analytics relation meta: one
//! "face" box per face, and "right-eye", "left-eye", "nose" boxes of 1x1
//! pixel that the face CONTAINs. GStreamer 1.26 has no keypoint type, and
//! boxes are whole pixels, so landmarks are rounded to the nearest pixel.

use std::sync::{LazyLock, Mutex};

use gst::glib;
use gst::prelude::*;
use gst::subclass::prelude::*;
use gst_analytics::prelude::*;
use gst_base::subclass::prelude::*;

static CAT: LazyLock<gst::DebugCategory> = LazyLock::new(|| {
    gst::DebugCategory::new(
        "yunettensordec",
        gst::DebugColorFlags::empty(),
        Some("YuNet face detection tensor decoder"),
    )
});

const STRIDES: [usize; 3] = [8, 16, 32];
const TENSOR_ID_PREFIX: &str = "yunet-2026may-out-";
const DEFAULT_SCORE_THRESHOLD: f32 = 0.6;
const DEFAULT_NMS_THRESHOLD: f32 = 0.3;

/// A face in pixels: box (x, y, w, h), then eyes and nose.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Face {
    bbox: [f32; 4],
    right_eye: [f32; 2],
    left_eye: [f32; 2],
    nose: [f32; 2],
    score: f32,
}

/// One stride's outputs: cls, obj (per anchor), bbox (x4), kps (x10).
struct StrideTensors<'a> {
    cls: &'a [f32],
    obj: &'a [f32],
    bbox: &'a [f32],
    kps: &'a [f32],
}

/// FaceDetector._decode for one stride, `width` being the padded input width.
fn decode_stride(
    t: &StrideTensors,
    stride: usize,
    width: usize,
    threshold: f32,
    out: &mut Vec<Face>,
) {
    let cols = width / stride;
    let s = stride as f32;
    for i in 0..t.cls.len() {
        let score = (t.cls[i].clamp(0.0, 1.0) * t.obj[i].clamp(0.0, 1.0)).sqrt();
        if score < threshold {
            continue;
        }
        let (col, row) = ((i % cols) as f32, (i / cols) as f32);
        let b = &t.bbox[i * 4..i * 4 + 4];
        let k = &t.kps[i * 10..i * 10 + 10];
        let (cx, cy) = ((col + b[0]) * s, (row + b[1]) * s);
        let (w, h) = (b[2].exp() * s, b[3].exp() * s);
        let point = |j: usize| [(col + k[j]) * s, (row + k[j + 1]) * s];
        out.push(Face {
            bbox: [cx - w / 2.0, cy - h / 2.0, w, h],
            right_eye: point(0),
            left_eye: point(2),
            nose: point(4),
            score,
        });
    }
}

/// Greedy IoU non-maximum suppression, highest score first, like _nms.
fn nms(faces: Vec<Face>, iou_threshold: f32) -> Vec<Face> {
    let mut order: Vec<usize> = (0..faces.len()).collect();
    order.sort_by(|&a, &b| faces[b].score.total_cmp(&faces[a].score));
    let iou = |a: &Face, b: &Face| {
        let [ax, ay, aw, ah] = a.bbox;
        let [bx, by, bw, bh] = b.bbox;
        let w = ((ax + aw).min(bx + bw) - ax.max(bx)).max(0.0);
        let h = ((ay + ah).min(by + bh) - ay.max(by)).max(0.0);
        let inter = w * h;
        inter / (aw * ah + bw * bh - inter)
    };
    let mut keep: Vec<Face> = Vec::new();
    while let Some((&first, rest)) = order.split_first() {
        let kept = faces[first];
        order = rest
            .iter()
            .copied()
            .filter(|&i| iou(&kept, &faces[i]) <= iou_threshold)
            .collect();
        keep.push(kept);
    }
    keep
}

#[derive(Clone, Copy)]
struct Settings {
    score_threshold: f32,
    nms_threshold: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            score_threshold: DEFAULT_SCORE_THRESHOLD,
            nms_threshold: DEFAULT_NMS_THRESHOLD,
        }
    }
}

struct Quarks {
    face: glib::Quark,
    right_eye: glib::Quark,
    left_eye: glib::Quark,
    nose: glib::Quark,
}

pub struct YunetTensorDec {
    settings: Mutex<Settings>,
    width: Mutex<Option<usize>>,
    quarks: Quarks,
}

impl YunetTensorDec {
    fn decode(&self, meta: &gst_analytics::TensorMeta, width: usize) -> Result<Vec<Face>, String> {
        let settings = *self.settings.lock().unwrap();
        // Tensor data as f32, mapped for the duration of this call.
        let maps: Vec<(glib::Quark, gst::BufferMap<'_, gst::buffer::Readable>)> = meta
            .as_slice()
            .iter()
            .map(|t| t.data().map_readable().map(|m| (t.id(), m)))
            .collect::<Result<_, _>>()
            .map_err(|_| "cannot map a tensor".to_string())?;
        let tensor = |name: String| -> Result<&[f32], String> {
            let id = glib::Quark::from_str(format!("{TENSOR_ID_PREFIX}{name}"));
            let (_, map) = maps
                .iter()
                .find(|(i, _)| *i == id)
                .ok_or_else(|| format!("no tensor {TENSOR_ID_PREFIX}{name}"))?;
            let (prefix, floats, suffix) = unsafe { map.as_slice().align_to::<f32>() };
            if !prefix.is_empty() || !suffix.is_empty() {
                return Err(format!("tensor {name} is not f32 data"));
            }
            Ok(floats)
        };

        let mut faces = Vec::new();
        for stride in STRIDES {
            let t = StrideTensors {
                cls: tensor(format!("cls-{stride}"))?,
                obj: tensor(format!("obj-{stride}"))?,
                bbox: tensor(format!("bbox-{stride}"))?,
                kps: tensor(format!("kps-{stride}"))?,
            };
            let anchors = t.cls.len();
            if t.obj.len() != anchors || t.bbox.len() != anchors * 4 || t.kps.len() != anchors * 10
            {
                return Err(format!(
                    "stride {stride} tensors disagree on the anchor count"
                ));
            }
            decode_stride(&t, stride, width, settings.score_threshold, &mut faces);
        }
        Ok(nms(faces, settings.nms_threshold))
    }

    fn attach(&self, buffer: &mut gst::BufferRef, faces: &[Face]) -> Result<(), glib::BoolError> {
        let q = &self.quarks;
        let mut rmeta = gst_analytics::AnalyticsRelationMeta::add(buffer);
        let px = |v: f32| v.round() as i32;
        for f in faces {
            let [x, y, w, h] = f.bbox;
            let face = rmeta
                .add_od_mtd(q.face, px(x), px(y), px(w), px(h), f.score)?
                .id();
            for (kind, [lx, ly]) in [
                (q.right_eye, f.right_eye),
                (q.left_eye, f.left_eye),
                (q.nose, f.nose),
            ] {
                let point = rmeta.add_od_mtd(kind, px(lx), px(ly), 1, 1, f.score)?.id();
                rmeta.set_relation(gst_analytics::RelTypes::CONTAIN, face, point)?;
                rmeta.set_relation(gst_analytics::RelTypes::IS_PART_OF, point, face)?;
            }
        }
        Ok(())
    }
}

#[glib::object_subclass]
impl ObjectSubclass for YunetTensorDec {
    const NAME: &'static str = "GstYunetTensorDec";
    type Type = super::YunetTensorDec;
    type ParentType = gst_base::BaseTransform;

    fn new() -> Self {
        Self {
            settings: Mutex::default(),
            width: Mutex::default(),
            quarks: Quarks {
                face: glib::Quark::from_str("face"),
                right_eye: glib::Quark::from_str("right-eye"),
                left_eye: glib::Quark::from_str("left-eye"),
                nose: glib::Quark::from_str("nose"),
            },
        }
    }
}

impl ObjectImpl for YunetTensorDec {
    fn properties() -> &'static [glib::ParamSpec] {
        static PROPERTIES: LazyLock<Vec<glib::ParamSpec>> = LazyLock::new(|| {
            vec![
                glib::ParamSpecFloat::builder("score-threshold")
                    .nick("Score threshold")
                    .blurb("Minimum face score, sqrt(cls * obj)")
                    .minimum(0.0)
                    .maximum(1.0)
                    .default_value(DEFAULT_SCORE_THRESHOLD)
                    .mutable_playing()
                    .build(),
                glib::ParamSpecFloat::builder("nms-threshold")
                    .nick("NMS threshold")
                    .blurb("Faces overlapping a better one beyond this IoU are dropped")
                    .minimum(0.0)
                    .maximum(1.0)
                    .default_value(DEFAULT_NMS_THRESHOLD)
                    .mutable_playing()
                    .build(),
            ]
        });

        PROPERTIES.as_ref()
    }

    fn set_property(&self, _id: usize, value: &glib::Value, pspec: &glib::ParamSpec) {
        let mut settings = self.settings.lock().unwrap();
        match pspec.name() {
            "score-threshold" => {
                settings.score_threshold = value.get().expect("type checked upstream")
            }
            "nms-threshold" => settings.nms_threshold = value.get().expect("type checked upstream"),
            _ => unimplemented!(),
        }
    }

    fn property(&self, _id: usize, pspec: &glib::ParamSpec) -> glib::Value {
        let settings = self.settings.lock().unwrap();
        match pspec.name() {
            "score-threshold" => settings.score_threshold.to_value(),
            "nms-threshold" => settings.nms_threshold.to_value(),
            _ => unimplemented!(),
        }
    }
}

impl GstObjectImpl for YunetTensorDec {}

impl ElementImpl for YunetTensorDec {
    fn metadata() -> Option<&'static gst::subclass::ElementMetadata> {
        static ELEMENT_METADATA: LazyLock<gst::subclass::ElementMetadata> = LazyLock::new(|| {
            gst::subclass::ElementMetadata::new(
                "YuNet face detection tensor decoder",
                "Tensordecoder/Video",
                "Decodes YuNet output tensors into face boxes with eyes and nose",
                "Pollen Robotics",
            )
        });

        Some(&*ELEMENT_METADATA)
    }

    fn pad_templates() -> &'static [gst::PadTemplate] {
        static PAD_TEMPLATES: LazyLock<Vec<gst::PadTemplate>> = LazyLock::new(|| {
            let caps = gst::Caps::builder("video/x-raw").build();
            let src_pad_template = gst::PadTemplate::new(
                "src",
                gst::PadDirection::Src,
                gst::PadPresence::Always,
                &caps,
            )
            .unwrap();
            let sink_pad_template = gst::PadTemplate::new(
                "sink",
                gst::PadDirection::Sink,
                gst::PadPresence::Always,
                &caps,
            )
            .unwrap();

            vec![src_pad_template, sink_pad_template]
        });

        PAD_TEMPLATES.as_ref()
    }
}

impl BaseTransformImpl for YunetTensorDec {
    const MODE: gst_base::subclass::BaseTransformMode =
        gst_base::subclass::BaseTransformMode::AlwaysInPlace;
    const PASSTHROUGH_ON_SAME_CAPS: bool = false;
    const TRANSFORM_IP_ON_PASSTHROUGH: bool = false;

    fn set_caps(&self, incaps: &gst::Caps, _outcaps: &gst::Caps) -> Result<(), gst::LoggableError> {
        let info = gst_video::VideoInfo::from_caps(incaps)
            .map_err(|_| gst::loggable_error!(CAT, "Invalid video caps {}", incaps))?;
        // YuNet's anchor grid needs stride-aligned input, like FaceDetector pads it.
        if info.width() % 32 != 0 || info.height() % 32 != 0 {
            return Err(gst::loggable_error!(
                CAT,
                "{}x{} is not a multiple of 32: pad it before onnxinference (videobox)",
                info.width(),
                info.height()
            ));
        }
        *self.width.lock().unwrap() = Some(info.width() as usize);
        Ok(())
    }

    fn transform_ip(
        &self,
        buffer: &mut gst::BufferRef,
    ) -> Result<gst::FlowSuccess, gst::FlowError> {
        let width = self
            .width
            .lock()
            .unwrap()
            .ok_or(gst::FlowError::NotNegotiated)?;
        let Some(meta) = buffer.meta::<gst_analytics::TensorMeta>() else {
            gst::warning!(
                CAT,
                imp = self,
                "No tensor meta, is onnxinference upstream?"
            );
            return Ok(gst::FlowSuccess::Ok);
        };
        let faces = self.decode(&meta, width).map_err(|err| {
            gst::element_imp_error!(self, gst::StreamError::Decode, ["{}", err]);
            gst::FlowError::Error
        })?;
        gst::trace!(CAT, imp = self, "{} faces: {:?}", faces.len(), faces);
        self.attach(buffer, &faces).map_err(|err| {
            gst::element_imp_error!(
                self,
                gst::CoreError::Failed,
                ["Cannot add analytics meta: {}", err]
            );
            gst::FlowError::Error
        })?;
        Ok(gst::FlowSuccess::Ok)
    }
}
