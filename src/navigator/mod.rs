// SPDX-License-Identifier: Apache-2.0

use gst::glib;
use gst::prelude::*;

mod imp;

/// Navette's behaviours (navette_core::navigator::Behaviour).
#[derive(Debug, Default, Eq, PartialEq, Hash, Clone, Copy, glib::Enum)]
#[repr(u32)]
#[enum_type(name = "GstNavBehaviour")]
pub enum Behaviour {
    #[default]
    #[enum_value(name = "Frontier exploration", nick = "explore")]
    Explore,
    #[enum_value(
        name = "A constant straight request (forward-v), through the collision monitor",
        nick = "forward"
    )]
    Forward,
    #[enum_value(
        name = "The operator's request (set-request), through the collision monitor",
        nick = "teleop"
    )]
    Teleop,
}

glib::wrapper! {
    pub struct Navigator(ObjectSubclass<imp::Navigator>) @extends gst::Element, gst::Object;
}

pub fn register(plugin: &gst::Plugin) -> Result<(), glib::BoolError> {
    gst::Element::register(
        Some(plugin),
        "navigator",
        gst::Rank::NONE,
        Navigator::static_type(),
    )
}
