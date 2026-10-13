// SPDX-License-Identifier: Apache-2.0

//! The daemon's AnalyticalKinematics setup, shared by reachyik and reachyfk.

use nalgebra::{Matrix4, Vector3};
use reachy_mini_rust_kinematics::Kinematics;
use serde::Deserialize;

#[derive(Deserialize)]
#[allow(non_snake_case)]
struct Motor {
    branch_position: [f64; 3],
    T_motor_world: [[f64; 4]; 4],
    solution: f64,
}

#[derive(Deserialize)]
struct KinematicsData {
    motor_arm_length: f64,
    rod_length: f64,
    head_z_offset: f64,
    motors: Vec<Motor>,
}

/// Same setup as AnalyticalKinematics.__init__, from a copy of reachy_mini's
/// `assets/kinematics_data.json`.
pub fn load() -> (Kinematics, f64) {
    let d: KinematicsData =
        serde_json::from_str(include_str!("../data/kinematics_data.json")).unwrap();
    let mut kin = Kinematics::new(d.motor_arm_length, d.rod_length);
    for m in d.motors {
        let t_motor_world = Matrix4::from_fn(|r, c| m.T_motor_world[r][c]);
        kin.add_branch(
            Vector3::from(m.branch_position),
            t_motor_world.try_inverse().unwrap(),
            if m.solution != 0.0 { 1.0 } else { -1.0 },
        );
    }
    (kin, d.head_z_offset)
}
