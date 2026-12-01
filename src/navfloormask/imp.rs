// SPDX-License-Identifier: Apache-2.0

//! The floor model's logits (the tensor `onnxinference` attaches, id
//! `floor-seg-out-logits`, scripts/floor_gst_model.py) to the drivable mask,
//! as a GRAY8 video frame: 255 where the robot may drive, 0 elsewhere.
//!
//! navette-core's `seg_probs` and `drive_mask`, as Navette's FloorModel: a
//! softmax for the floor probability, a sigmoid for the 'under' channel
//! (floor with something low above it), both thresholded. The mask is the
//! model's input size, so the output caps follow the frame's: a model whose
//! output size differs is an error.
//!
//! A video stream on purpose: navscan projects it, and it can be shown,
//! overlaid on the camera or recorded, the first thing to look at when the
//! robot sees a doorstep or a rug as an obstacle.

use std::sync::{LazyLock, Mutex};

use gst::glib;
use gst::prelude::*;
use gst::subclass::prelude::*;
use navette_core::scan::{drive_mask, seg_probs};

static CAT: LazyLock<gst::DebugCategory> = LazyLock::new(|| {
    gst::DebugCategory::new(
        "navfloormask",
        gst::DebugColorFlags::empty(),
        Some("Navette floor model logits to drivable mask"),
    )
});

const TENSOR_ID: &str = "floor-seg-out-logits";

#[derive(Clone, Copy)]
struct Settings {
    floor_threshold: f32,
    /// Below 0: the 'under' channel is ignored.
    under_threshold: f32,
}

impl Default for Settings {
    fn default() -> Self {
        // robots/reachy_poussah.toml: floor_thr, under_thr
        Self {
            floor_threshold: 0.7,
            under_threshold: 0.5,
        }
    }
}

pub struct NavFloorMask {
    sinkpad: gst::Pad,
    srcpad: gst::Pad,
    settings: Mutex<Settings>,
    /// The output frame's layout (GRAY8, the input's size).
    info: Mutex<Option<gst_video::VideoInfo>>,
}

impl NavFloorMask {
    fn sink_chain(&self, buffer: gst::Buffer) -> Result<gst::FlowSuccess, gst::FlowError> {
        let info = self
            .info
            .lock()
            .unwrap()
            .clone()
            .ok_or(gst::FlowError::NotNegotiated)?;
        let (w, h) = (info.width() as usize, info.height() as usize);
        let Some(meta) = buffer.meta::<gst_analytics::TensorMeta>() else {
            gst::warning!(
                CAT,
                imp = self,
                "No tensor meta, is onnxinference upstream?"
            );
            return Ok(gst::FlowSuccess::Ok);
        };
        let id = glib::Quark::from_str(TENSOR_ID);
        let Some(tensor) = meta.as_slice().iter().find(|t| t.id() == id) else {
            gst::element_imp_error!(self, gst::StreamError::Decode, ["No tensor {}", TENSOR_ID]);
            return Err(gst::FlowError::Error);
        };
        // [1, C, H, W]: C = 2 (floor) or 3 (floor, under), at the frame's size.
        if !matches!(tensor.dims(), [1, 2 | 3, th, tw] if (*th, *tw) == (h, w)) {
            gst::element_imp_error!(
                self,
                gst::StreamError::Decode,
                [
                    "Logits {:?}, expected [1, 2 or 3, {}, {}]",
                    tensor.dims(),
                    h,
                    w
                ]
            );
            return Err(gst::FlowError::Error);
        }
        let map = tensor
            .data()
            .map_readable()
            .map_err(|_| gst::FlowError::Error)?;
        let (prefix, logits, suffix) = unsafe { map.as_slice().align_to::<f32>() };
        if !prefix.is_empty() || !suffix.is_empty() {
            gst::element_imp_error!(self, gst::StreamError::Decode, ["Logits are not f32"]);
            return Err(gst::FlowError::Error);
        }
        let s = *self.settings.lock().unwrap();
        let (p_floor, p_under) = seg_probs(logits, h * w);
        let under = (s.under_threshold >= 0.0).then_some(s.under_threshold);
        let mask = drive_mask(&p_floor, p_under.as_deref(), s.floor_threshold, under);
        drop(map);

        let mut out = gst::Buffer::with_size(info.size()).map_err(|_| gst::FlowError::Error)?;
        {
            let out = out.get_mut().unwrap();
            out.set_pts(buffer.pts());
            out.set_duration(buffer.duration());
            let stride = info.stride()[0] as usize;
            let mut data = out.map_writable().map_err(|_| gst::FlowError::Error)?;
            for (row, pixels) in mask.chunks(w).enumerate() {
                for (px, &drivable) in data[row * stride..row * stride + w].iter_mut().zip(pixels) {
                    *px = if drivable { 255 } else { 0 };
                }
            }
        }
        self.srcpad.push(out)
    }

    fn sink_event(&self, pad: &gst::Pad, event: gst::Event) -> bool {
        match event.view() {
            gst::EventView::Caps(c) => {
                let Ok(input) = gst_video::VideoInfo::from_caps(c.caps()) else {
                    return false;
                };
                let Ok(info) = gst_video::VideoInfo::builder(
                    gst_video::VideoFormat::Gray8,
                    input.width(),
                    input.height(),
                )
                .fps(input.fps())
                .build() else {
                    return false;
                };
                let Ok(caps) = info.to_caps() else {
                    return false;
                };
                *self.info.lock().unwrap() = Some(info);
                self.srcpad.push_event(gst::event::Caps::new(&caps))
            }
            _ => gst::Pad::event_default(pad, Some(&*self.obj()), event),
        }
    }
}

#[glib::object_subclass]
impl ObjectSubclass for NavFloorMask {
    const NAME: &'static str = "GstNavFloorMask";
    type Type = super::NavFloorMask;
    type ParentType = gst::Element;

    fn with_class(klass: &Self::Class) -> Self {
        let sinkpad = gst::Pad::builder_from_template(&klass.pad_template("sink").unwrap())
            .chain_function(|_, parent, buffer| {
                NavFloorMask::catch_panic_pad_function(
                    parent,
                    || Err(gst::FlowError::Error),
                    |m| m.sink_chain(buffer),
                )
            })
            .event_function(|pad, parent, event| {
                NavFloorMask::catch_panic_pad_function(
                    parent,
                    || false,
                    |m| m.sink_event(pad, event),
                )
            })
            .build();
        let srcpad = gst::Pad::builder_from_template(&klass.pad_template("src").unwrap()).build();
        Self {
            sinkpad,
            srcpad,
            settings: Mutex::default(),
            info: Mutex::default(),
        }
    }
}

impl ObjectImpl for NavFloorMask {
    fn properties() -> &'static [glib::ParamSpec] {
        static PROPERTIES: LazyLock<Vec<glib::ParamSpec>> = LazyLock::new(|| {
            vec![
                glib::ParamSpecFloat::builder("floor-threshold")
                    .blurb("Floor probability cutoff")
                    .minimum(0.0)
                    .maximum(1.0)
                    .default_value(0.7)
                    .mutable_playing()
                    .build(),
                glib::ParamSpecFloat::builder("under-threshold")
                    .blurb("'Under' cutoff (3-channel model): floor with something low above it is not drivable; < 0: ignored")
                    .minimum(-1.0)
                    .maximum(1.0)
                    .default_value(0.5)
                    .mutable_playing()
                    .build(),
            ]
        });
        PROPERTIES.as_ref()
    }

    fn set_property(&self, _id: usize, value: &glib::Value, pspec: &glib::ParamSpec) {
        let mut s = self.settings.lock().unwrap();
        match pspec.name() {
            "floor-threshold" => s.floor_threshold = value.get().expect("type checked upstream"),
            "under-threshold" => s.under_threshold = value.get().expect("type checked upstream"),
            _ => unimplemented!(),
        }
    }

    fn property(&self, _id: usize, pspec: &glib::ParamSpec) -> glib::Value {
        let s = self.settings.lock().unwrap();
        match pspec.name() {
            "floor-threshold" => s.floor_threshold.to_value(),
            "under-threshold" => s.under_threshold.to_value(),
            _ => unimplemented!(),
        }
    }

    fn constructed(&self) {
        self.parent_constructed();
        let obj = self.obj();
        obj.add_pad(&self.sinkpad).unwrap();
        obj.add_pad(&self.srcpad).unwrap();
    }
}

impl GstObjectImpl for NavFloorMask {}

impl ElementImpl for NavFloorMask {
    fn metadata() -> Option<&'static gst::subclass::ElementMetadata> {
        static META: LazyLock<gst::subclass::ElementMetadata> = LazyLock::new(|| {
            gst::subclass::ElementMetadata::new(
                "Navette floor mask",
                "Tensordecoder/Video",
                "Floor model logits to the drivable mask, a GRAY8 frame (Navette's drive_mask)",
                "Pollen Robotics",
            )
        });
        Some(&*META)
    }

    fn pad_templates() -> &'static [gst::PadTemplate] {
        static TEMPLATES: LazyLock<Vec<gst::PadTemplate>> = LazyLock::new(|| {
            let gray8 = gst_video::VideoCapsBuilder::new()
                .format(gst_video::VideoFormat::Gray8)
                .build();
            vec![
                gst::PadTemplate::new(
                    "sink",
                    gst::PadDirection::Sink,
                    gst::PadPresence::Always,
                    &gst::Caps::new_empty_simple("video/x-raw"),
                )
                .unwrap(),
                gst::PadTemplate::new(
                    "src",
                    gst::PadDirection::Src,
                    gst::PadPresence::Always,
                    &gray8,
                )
                .unwrap(),
            ]
        });
        TEMPLATES.as_ref()
    }
}
