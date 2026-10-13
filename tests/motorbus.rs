// SPDX-License-Identifier: Apache-2.0

//! The motor bus is shared through the pipeline's context. serialport opens
//! ports exclusively, so a second connection to the same port fails: two
//! elements on one pty only start together if they share the first one's.

use std::ffi::{CStr, c_char};

use gst::prelude::*;

unsafe extern "C" {
    fn posix_openpt(flags: i32) -> i32;
    fn grantpt(fd: i32) -> i32;
    fn unlockpt(fd: i32) -> i32;
    fn ptsname(fd: i32) -> *const c_char;
}

/// A pty standing in for the motor bus: nothing answers, nothing needs to.
fn pty() -> String {
    const O_RDWR: i32 = 0o2;
    const O_NOCTTY: i32 = 0o400;
    unsafe {
        let fd = posix_openpt(O_RDWR | O_NOCTTY);
        assert!(fd >= 0 && grantpt(fd) == 0 && unlockpt(fd) == 0);
        CStr::from_ptr(ptsname(fd)).to_str().unwrap().to_owned()
    }
}

fn init() {
    use std::sync::Once;
    static INIT: Once = Once::new();

    INIT.call_once(|| {
        gst::init().unwrap();
        gstreachymini::plugin_register_static().expect("reachymini test");
    });
}

#[test]
fn elements_on_one_port_share_the_bus() {
    init();
    let port = pty();
    let pipeline = gst::parse::launch(&format!(
        "reachyminisrc serial-port={port} ! fakesink reachyminisrc serial-port={port} ! fakesink"
    ))
    .unwrap();
    assert!(pipeline.set_state(gst::State::Paused).is_ok());
    assert!(pipeline.context("reachy-mini.motor-bus").is_some());

    // Live, with at least one read of latency, no maximum.
    let mut q = gst::query::Latency::new();
    let src = pipeline
        .downcast_ref::<gst::Bin>()
        .unwrap()
        .by_name("reachyminisrc0")
        .unwrap();
    assert!(src.static_pad("src").unwrap().query(&mut q));
    assert_eq!(
        q.result(),
        (true, gst::ClockTime::from_mseconds(2), gst::ClockTime::NONE)
    );

    // Control: another pipeline can't open the port the first one holds.
    let other =
        gst::parse::launch(&format!("reachyminisrc serial-port={port} ! fakesink")).unwrap();
    assert!(other.set_state(gst::State::Paused).is_err());

    other.set_state(gst::State::Null).unwrap();
    pipeline.set_state(gst::State::Null).unwrap();
}
