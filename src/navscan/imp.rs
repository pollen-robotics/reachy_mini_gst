// SPDX-License-Identifier: Apache-2.0

//! Navette's floor mask -> per-bearing scan (a virtual laser scan), on the
//! floor model's logits that `onnxinference` attaches (id
//! `floor-seg-out-logits`, see scripts/floor_gst_model.py).
//!
//! navette-core does the work, as Navette's runtime calls it: `seg_probs` and
//! `drive_mask` turn the logits into the drivable mask, `FreeSpace::scan`
//! projects it with the camera's viewing rays (`rays-file`, from
//! scripts/navette_rays.py) at the camera's 'up' and height. Each frame gives
//! one NAVETTE_SCAN_CAPS buffer, stamped like the frame.
//!
//! Shortcut: 'up' and the camera height are properties (Navette's navigation
//! pose: 15 deg down, 0.27 m); an IMU pad replaces them when the navigator
//! runs on the robot.

use std::sync::{LazyLock, Mutex};

use gst::glib;
use gst::prelude::*;
use gst::subclass::prelude::*;
use navette_core::geometry::{Vec3, up_from_pitch};
use navette_core::scan::{FreeSpace, Scan, ScanParams, drive_mask, seg_probs};

use crate::{NAVETTE_SCAN_CAPS, to_bytes};

static CAT: LazyLock<gst::DebugCategory> = LazyLock::new(|| {
    gst::DebugCategory::new(
        "navscan",
        gst::DebugColorFlags::empty(),
        Some("Navette floor mask to scan"),
    )
});

const TENSOR_ID: &str = "floor-seg-out-logits";

#[derive(Clone)]
struct Settings {
    rays_file: Option<String>,
    floor_threshold: f32,
    /// Below 0: the 'under' channel is ignored.
    under_threshold: f32,
    params: ScanParams,
    pitch_down: f64,
    camera_height: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            rays_file: None,
            // robots/reachy_poussah.toml: floor_thr, under_thr
            floor_threshold: 0.7,
            under_threshold: 0.5,
            params: ScanParams::default(),
            pitch_down: 15.0,
            camera_height: 0.27,
        }
    }
}

/// Built at the first frame: the mask shape comes from the tensor.
struct State {
    free_space: FreeSpace,
    shape: (usize, usize),
}

pub struct NavScan {
    sinkpad: gst::Pad,
    srcpad: gst::Pad,
    settings: Mutex<Settings>,
    state: Mutex<Option<State>>,
}

/// The rays file: rays then rays_low, one 3-vector per mask pixel each, f64 LE.
fn load_rays(path: &str, px: usize) -> Result<(Vec<Vec3>, Vec<Vec3>), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    if bytes.len() != px * 2 * 3 * 8 {
        return Err(format!(
            "{path}: {} bytes, expected {} (two rays per pixel of a {px} px mask)",
            bytes.len(),
            px * 2 * 3 * 8
        ));
    }
    let values = crate::from_bytes(&bytes);
    let rays: Vec<Vec3> = values.as_chunks::<3>().0.to_vec();
    let (rays, rays_low) = rays.split_at(px);
    Ok((rays.to_vec(), rays_low.to_vec()))
}

/// One row of NAVETTE_SCAN_FIELDS per sector.
fn scan_bytes(scan: &Scan) -> Vec<u8> {
    let flag = |b: bool| if b { 1.0 } else { 0.0 };
    let values: Vec<f64> = (0..scan.len())
        .flat_map(|k| {
            [
                scan.bearing_deg[k],
                flag(scan.seen[k]),
                scan.obstacle[k],
                flag(scan.near[k]),
                scan.floor[k],
                scan.closest[k],
            ]
        })
        .collect();
    to_bytes(&values)
}

impl NavScan {
    fn sink_chain(
        &self,
        _pad: &gst::Pad,
        buffer: gst::Buffer,
    ) -> Result<gst::FlowSuccess, gst::FlowError> {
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
        // [1, C, H, W]: C = 2 (floor) or 3 (floor, under)
        let dims = tensor.dims().to_vec();
        let [_, _, h, w] = dims[..] else {
            gst::element_imp_error!(self, gst::StreamError::Decode, ["Logits dims {:?}", dims]);
            return Err(gst::FlowError::Error);
        };
        let settings = self.settings.lock().unwrap().clone();
        let mut state = self.state.lock().unwrap();
        if state.as_ref().is_none_or(|s| s.shape != (h, w)) {
            let built = settings
                .rays_file
                .as_deref()
                .ok_or_else(|| "rays-file is not set".to_string())
                .and_then(|path| load_rays(path, h * w))
                .and_then(|(rays, low)| {
                    FreeSpace::new(rays, low, (h, w), settings.params).map_err(|e| e.0)
                });
            let free_space = built.map_err(|e| {
                gst::element_imp_error!(self, gst::LibraryError::Settings, ["{}", e]);
                gst::FlowError::Error
            })?;
            *state = Some(State {
                free_space,
                shape: (h, w),
            });
        }
        let state = state.as_mut().unwrap();

        let map = tensor
            .data()
            .map_readable()
            .map_err(|_| gst::FlowError::Error)?;
        let (prefix, logits, suffix) = unsafe { map.as_slice().align_to::<f32>() };
        if !prefix.is_empty() || !suffix.is_empty() || logits.len() < 2 * h * w {
            gst::element_imp_error!(
                self,
                gst::StreamError::Decode,
                ["Logits are not f32 C x {}x{}", h, w]
            );
            return Err(gst::FlowError::Error);
        }
        let (p_floor, p_under) = seg_probs(logits, h * w);
        let under_threshold = (settings.under_threshold >= 0.0).then_some(settings.under_threshold);
        let mask = drive_mask(
            &p_floor,
            p_under.as_deref(),
            settings.floor_threshold,
            under_threshold,
        );
        let up = up_from_pitch(settings.pitch_down);
        let scan = state
            .free_space
            .scan(&mask, &up, settings.camera_height)
            .map_err(|e| {
                gst::element_imp_error!(self, gst::StreamError::Decode, ["{}", e.0]);
                gst::FlowError::Error
            })?;
        drop(map);

        let mut out = gst::Buffer::from_mut_slice(scan_bytes(&scan));
        {
            let out = out.get_mut().unwrap();
            out.set_pts(buffer.pts());
            out.set_duration(buffer.duration());
        }
        let ahead = (0..scan.len())
            .filter(|&k| scan.bearing_deg[k].abs() <= 10.0)
            .map(|k| scan.obstacle[k])
            .fold(f64::INFINITY, f64::min);
        gst::debug!(
            CAT,
            imp = self,
            "Scan at {:?}: nearest obstacle within 10 deg of ahead {ahead:.2} m",
            buffer.pts()
        );
        self.srcpad.push(out)
    }

    fn sink_event(&self, pad: &gst::Pad, event: gst::Event) -> bool {
        match event.view() {
            // Ours: the sector count, FreeSpace's round(360 / sector_deg).
            gst::EventView::Caps(_) => {
                let sector_deg = self.settings.lock().unwrap().params.sector_deg;
                let caps = gst::Caps::builder(NAVETTE_SCAN_CAPS)
                    .field("sectors", (360.0 / sector_deg).round_ties_even() as i32)
                    .build();
                self.srcpad.push_event(gst::event::Caps::new(&caps))
            }
            _ => gst::Pad::event_default(pad, Some(&*self.obj()), event),
        }
    }
}

#[glib::object_subclass]
impl ObjectSubclass for NavScan {
    const NAME: &'static str = "GstNavScan";
    type Type = super::NavScan;
    type ParentType = gst::Element;

    fn with_class(klass: &Self::Class) -> Self {
        let sinkpad = gst::Pad::builder_from_template(&klass.pad_template("sink").unwrap())
            .chain_function(|pad, parent, buffer| {
                NavScan::catch_panic_pad_function(
                    parent,
                    || Err(gst::FlowError::Error),
                    |s| s.sink_chain(pad, buffer),
                )
            })
            .event_function(|pad, parent, event| {
                NavScan::catch_panic_pad_function(parent, || false, |s| s.sink_event(pad, event))
            })
            .build();
        let srcpad = gst::Pad::builder_from_template(&klass.pad_template("src").unwrap()).build();
        Self {
            sinkpad,
            srcpad,
            settings: Mutex::default(),
            state: Mutex::default(),
        }
    }
}

impl ObjectImpl for NavScan {
    fn properties() -> &'static [glib::ParamSpec] {
        static PROPERTIES: LazyLock<Vec<glib::ParamSpec>> = LazyLock::new(|| {
            let d = ScanParams::default();
            vec![
                glib::ParamSpecString::builder("rays-file")
                    .blurb("Viewing rays of every mask pixel, then through its lower edge (scripts/navette_rays.py)")
                    .mutable_ready()
                    .build(),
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
                glib::ParamSpecDouble::builder("sector-deg")
                    .blurb("Scan sector width (deg)")
                    .minimum(0.01)
                    .maximum(360.0)
                    .default_value(d.sector_deg)
                    .mutable_ready()
                    .build(),
                glib::ParamSpecDouble::builder("max-range")
                    .blurb("Obstacles at or beyond this range (m) are dropped")
                    .minimum(0.01)
                    .default_value(d.max_range)
                    .mutable_ready()
                    .build(),
                glib::ParamSpecUInt::builder("min-blob-px")
                    .blurb("Obstacle blobs smaller than this (mask pixels) are noise")
                    .default_value(d.min_blob_px as u32)
                    .mutable_ready()
                    .build(),
                glib::ParamSpecDouble::builder("pitch-down")
                    .blurb("Camera pitch down from horizontal (deg), for 'up'")
                    .minimum(-90.0)
                    .maximum(90.0)
                    .default_value(15.0)
                    .mutable_playing()
                    .build(),
                glib::ParamSpecDouble::builder("camera-height")
                    .blurb("Camera height above the floor (m)")
                    .minimum(0.0)
                    .default_value(0.27)
                    .mutable_playing()
                    .build(),
            ]
        });
        PROPERTIES.as_ref()
    }

    fn set_property(&self, _id: usize, value: &glib::Value, pspec: &glib::ParamSpec) {
        let mut s = self.settings.lock().unwrap();
        match pspec.name() {
            "rays-file" => s.rays_file = value.get().expect("type checked upstream"),
            "floor-threshold" => s.floor_threshold = value.get().expect("type checked upstream"),
            "under-threshold" => s.under_threshold = value.get().expect("type checked upstream"),
            "sector-deg" => s.params.sector_deg = value.get().expect("type checked upstream"),
            "max-range" => s.params.max_range = value.get().expect("type checked upstream"),
            "min-blob-px" => {
                s.params.min_blob_px = value.get::<u32>().expect("type checked upstream") as usize
            }
            "pitch-down" => s.pitch_down = value.get().expect("type checked upstream"),
            "camera-height" => s.camera_height = value.get().expect("type checked upstream"),
            _ => unimplemented!(),
        }
    }

    fn property(&self, _id: usize, pspec: &glib::ParamSpec) -> glib::Value {
        let s = self.settings.lock().unwrap();
        match pspec.name() {
            "rays-file" => s.rays_file.to_value(),
            "floor-threshold" => s.floor_threshold.to_value(),
            "under-threshold" => s.under_threshold.to_value(),
            "sector-deg" => s.params.sector_deg.to_value(),
            "max-range" => s.params.max_range.to_value(),
            "min-blob-px" => (s.params.min_blob_px as u32).to_value(),
            "pitch-down" => s.pitch_down.to_value(),
            "camera-height" => s.camera_height.to_value(),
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

impl GstObjectImpl for NavScan {}

impl ElementImpl for NavScan {
    fn metadata() -> Option<&'static gst::subclass::ElementMetadata> {
        static META: LazyLock<gst::subclass::ElementMetadata> = LazyLock::new(|| {
            gst::subclass::ElementMetadata::new(
                "Navette scan",
                "Filter/Analyzer/Video",
                "Floor model logits to a per-bearing scan (Navette's FreeSpace)",
                "Pollen Robotics",
            )
        });
        Some(&*META)
    }

    fn pad_templates() -> &'static [gst::PadTemplate] {
        static TEMPLATES: LazyLock<Vec<gst::PadTemplate>> = LazyLock::new(|| {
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
                    &gst::Caps::new_empty_simple(NAVETTE_SCAN_CAPS),
                )
                .unwrap(),
            ]
        });
        TEMPLATES.as_ref()
    }

    fn change_state(
        &self,
        transition: gst::StateChange,
    ) -> Result<gst::StateChangeSuccess, gst::StateChangeError> {
        if transition == gst::StateChange::ReadyToNull {
            *self.state.lock().unwrap() = None;
        }
        self.parent_change_state(transition)
    }
}
