// SPDX-License-Identifier: Apache-2.0

use gst::glib;
use gst::prelude::*;

mod imp;

glib::wrapper! {
    pub struct Wobble(ObjectSubclass<imp::Wobble>) @extends gst::Element, gst::Object;
}

pub fn register(plugin: &gst::Plugin) -> Result<(), glib::BoolError> {
    gst::Element::register(
        Some(plugin),
        "reachywobble",
        gst::Rank::NONE,
        Wobble::static_type(),
    )
}
