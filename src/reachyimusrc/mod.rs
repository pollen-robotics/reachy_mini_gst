// SPDX-License-Identifier: Apache-2.0

use gst::glib;
use gst::prelude::*;

mod imp;

glib::wrapper! {
    pub struct ImuSrc(ObjectSubclass<imp::ImuSrc>) @extends gst_base::PushSrc, gst_base::BaseSrc, gst::Element, gst::Object;
}

pub fn register(plugin: &gst::Plugin) -> Result<(), glib::BoolError> {
    gst::Element::register(
        Some(plugin),
        "reachyimusrc",
        gst::Rank::NONE,
        ImuSrc::static_type(),
    )
}
