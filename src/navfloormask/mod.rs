// SPDX-License-Identifier: Apache-2.0

use gst::glib;
use gst::prelude::*;

mod imp;

glib::wrapper! {
    pub struct NavFloorMask(ObjectSubclass<imp::NavFloorMask>) @extends gst::Element, gst::Object;
}

pub fn register(plugin: &gst::Plugin) -> Result<(), glib::BoolError> {
    gst::Element::register(
        Some(plugin),
        "navfloormask",
        gst::Rank::NONE,
        NavFloorMask::static_type(),
    )
}
