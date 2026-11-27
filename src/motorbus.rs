// SPDX-License-Identifier: Apache-2.0

//! One motor bus per serial port, shared through a GstContext.
//!
//! The bus is half-duplex: reachyminisrc reading positions and
//! reachyminisink writing goals must go through one connection. Whichever
//! reaches READY first opens the port and posts the context; the pipeline
//! hands it to the other on its need-context, as for a GL or VA display.

use std::sync::{Arc, Mutex};

use gst::glib;
use gst::prelude::*;
use reachy_mini_motor_controller::ReachyMiniMotorController as Controller;

pub const CONTEXT_TYPE: &str = "reachy-mini.motor-bus";

pub struct Bus {
    pub port: String,
    pub controller: Mutex<Controller>,
}

#[derive(Clone, glib::Boxed)]
#[boxed_type(name = "GstReachyMiniMotorBus")]
pub struct MotorBus(pub Arc<Bus>);

/// For set_context: the bus a context carries, if it is ours.
pub fn from_context(context: &gst::ContextRef) -> Option<MotorBus> {
    if context.context_type() != CONTEXT_TYPE {
        return None;
    }
    context.structure().get::<MotorBus>("bus").ok()
}

/// The bus on `port`: the one already set on the element (`slot`), one the
/// pipeline has, or a new connection, which is then posted for the others.
pub fn acquire(
    element: &gst::Element,
    slot: &Mutex<Option<MotorBus>>,
    port: &str,
) -> Result<Arc<Bus>, gst::ErrorMessage> {
    let current = || {
        slot.lock()
            .unwrap()
            .as_ref()
            .filter(|bus| bus.0.port == port)
            .map(|bus| bus.0.clone())
    };
    if let Some(bus) = current() {
        return Ok(bus);
    }
    // The bin answers synchronously, through set_context.
    let _ = element.post_message(
        gst::message::NeedContext::builder(CONTEXT_TYPE)
            .src(element)
            .build(),
    );
    if let Some(bus) = current() {
        gst::info!(
            gst::CAT_CONTEXT,
            obj = element,
            "Sharing the motor bus on {}",
            port
        );
        return Ok(bus);
    }

    let mut controller = Controller::new(port).map_err(|e| {
        gst::error_msg!(
            gst::ResourceError::OpenReadWrite,
            ["Can't open {}: {}", port, e]
        )
    })?;
    // XL330s are rated 6 V and fed ~7.5 V: cap them before any goal.
    controller.cap_motor_voltage().map_err(|e| {
        gst::error_msg!(
            gst::ResourceError::OpenReadWrite,
            ["Can't cap the motor voltage on {}: {}", port, e]
        )
    })?;
    let bus = Arc::new(Bus {
        port: port.to_owned(),
        controller: Mutex::new(controller),
    });
    *slot.lock().unwrap() = Some(MotorBus(bus.clone()));
    let mut context = gst::Context::new(CONTEXT_TYPE, false);
    context
        .get_mut()
        .unwrap()
        .structure_mut()
        .set("bus", MotorBus(bus.clone()));
    gst::info!(
        gst::CAT_CONTEXT,
        obj = element,
        "Opened the motor bus on {}",
        port
    );
    let _ = element.post_message(
        gst::message::HaveContext::builder(context)
            .src(element)
            .build(),
    );
    Ok(bus)
}
