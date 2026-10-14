// SPDX-License-Identifier: Apache-2.0

//! Pose maths shared by the motion elements.
//!
//! Line-for-line ports of reachy_mini's `utils/rotation.py` (Rotation) and
//! `utils/interpolation.py`, so the elements match the Python daemon to
//! float precision. Poses are 4x4 homogeneous matrices, row-major.

use gst::glib;
use nalgebra::{Matrix3, Vector3};

pub type Pose = [f64; 16];

pub const IDENTITY: Pose = [
    1.0, 0.0, 0.0, 0.0, //
    0.0, 1.0, 0.0, 0.0, //
    0.0, 0.0, 1.0, 0.0, //
    0.0, 0.0, 0.0, 1.0,
];

// The daemon's rest poses (reachy_mini.py). INIT_HEAD_POSE is IDENTITY.
#[rustfmt::skip]
pub const SLEEP_HEAD_POSE: Pose = [
    0.911, 0.004, 0.413, -0.021,
    -0.004, 1.0, -0.001, 0.001,
    -0.413, -0.001, 0.911, -0.044,
    0.0, 0.0, 0.0, 1.0,
];
pub const SLEEP_ANTENNAS: [f64; 2] = [-3.05, 3.05];
// About 10 degrees off vertical, where the antennas don't shake.
pub const INIT_ANTENNAS: [f64; 2] = [-0.1745, 0.1745];

pub fn rotation(p: &[f64]) -> Matrix3<f64> {
    Matrix3::from_fn(|r, c| p[r * 4 + c])
}

pub fn compose(rot: &Matrix3<f64>, pos: [f64; 3]) -> Pose {
    let mut out = IDENTITY;
    for r in 0..3 {
        for c in 0..3 {
            out[r * 4 + c] = rot[(r, c)];
        }
        out[r * 4 + 3] = pos[r];
    }
    out
}

/// Rotation.from_matrix: nearest rotation (SVD), None if det <= 0.
pub fn from_matrix(m: Matrix3<f64>) -> Option<Matrix3<f64>> {
    if m.determinant() <= 0.0 {
        return None;
    }
    let svd = m.svd(true, true);
    let (mut u, v_t) = (svd.u?, svd.v_t?);
    let mut r = u * v_t;
    if r.determinant() < 0.0 {
        // nalgebra doesn't sort singular values: flip the smallest one's column.
        let smallest = svd.singular_values.imin();
        u.column_mut(smallest).neg_mut();
        r = u * v_t;
    }
    Some(r)
}

/// Rotation.from_rotvec (Rodrigues).
fn from_rotvec(v: Vector3<f64>) -> Matrix3<f64> {
    let theta = v.norm();
    if theta < 1e-12 {
        let k = v.cross_matrix();
        return Matrix3::identity() + k + 0.5 * (k * k);
    }
    let k = (v / theta).cross_matrix();
    Matrix3::identity() + theta.sin() * k + (1.0 - theta.cos()) * (k * k)
}

/// Rotation.as_rotvec (Shepperd's quaternion extraction).
fn as_rotvec(m: &Matrix3<f64>) -> Vector3<f64> {
    let trace = m[(0, 0)] + m[(1, 1)] + m[(2, 2)];
    let (w, xyz) = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        let xyz = Vector3::new(
            m[(2, 1)] - m[(1, 2)],
            m[(0, 2)] - m[(2, 0)],
            m[(1, 0)] - m[(0, 1)],
        ) / s;
        (0.25 * s, xyz)
    } else if m[(0, 0)] > m[(1, 1)] && m[(0, 0)] > m[(2, 2)] {
        let s = (1.0 + m[(0, 0)] - m[(1, 1)] - m[(2, 2)]).sqrt() * 2.0;
        let xyz = Vector3::new(
            0.25 * s,
            (m[(0, 1)] + m[(1, 0)]) / s,
            (m[(0, 2)] + m[(2, 0)]) / s,
        );
        ((m[(2, 1)] - m[(1, 2)]) / s, xyz)
    } else if m[(1, 1)] > m[(2, 2)] {
        let s = (1.0 + m[(1, 1)] - m[(0, 0)] - m[(2, 2)]).sqrt() * 2.0;
        let xyz = Vector3::new(
            (m[(0, 1)] + m[(1, 0)]) / s,
            0.25 * s,
            (m[(1, 2)] + m[(2, 1)]) / s,
        );
        ((m[(0, 2)] - m[(2, 0)]) / s, xyz)
    } else {
        let s = (1.0 + m[(2, 2)] - m[(0, 0)] - m[(1, 1)]).sqrt() * 2.0;
        let xyz = Vector3::new(
            (m[(0, 2)] + m[(2, 0)]) / s,
            (m[(1, 2)] + m[(2, 1)]) / s,
            0.25 * s,
        );
        ((m[(1, 0)] - m[(0, 1)]) / s, xyz)
    };
    let (w, xyz) = if w < 0.0 { (-w, -xyz) } else { (w, xyz) };
    let norm = xyz.norm();
    if norm < 1e-12 {
        2.0 * xyz
    } else {
        xyz * (2.0 * norm.atan2(w) / norm)
    }
}

/// Rotation.as_euler("xyz"): extrinsic [roll, pitch, yaw], pitch in
/// [-pi/2, pi/2], yaw pinned to 0 in gimbal lock as scipy does.
pub fn as_euler_xyz(m: &Matrix3<f64>) -> [f64; 3] {
    let sin_beta = (-m[(2, 0)]).clamp(-1.0, 1.0);
    let beta = sin_beta.asin();
    let cos_beta = (1.0 - sin_beta * sin_beta).max(0.0).sqrt();
    if cos_beta > 1e-7 {
        [m[(2, 1)].atan2(m[(2, 2)]), beta, m[(1, 0)].atan2(m[(0, 0)])]
    } else if sin_beta > 0.0 {
        [m[(0, 1)].atan2(m[(1, 1)]), beta, 0.0]
    } else {
        [(-m[(0, 1)]).atan2(m[(1, 1)]), beta, 0.0]
    }
}

fn yaw(m: &Matrix3<f64>) -> f64 {
    as_euler_xyz(m)[2]
}

fn rot_x(a: f64) -> Matrix3<f64> {
    let (s, c) = a.sin_cos();
    Matrix3::new(1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c)
}

fn rot_y(a: f64) -> Matrix3<f64> {
    let (s, c) = a.sin_cos();
    Matrix3::new(c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c)
}

fn rot_z(a: f64) -> Matrix3<f64> {
    let (s, c) = a.sin_cos();
    Matrix3::new(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0)
}

/// Rotation.from_euler("xyz", [roll, pitch, yaw]) in radians: extrinsic,
/// so Rz(yaw) Ry(pitch) Rx(roll).
pub fn from_euler_xyz(roll: f64, pitch: f64, yaw: f64) -> Matrix3<f64> {
    let mut m = Matrix3::identity();
    m = rot_x(roll) * m;
    m = rot_y(pitch) * m;
    rot_z(yaw) * m
}

/// utils.create_head_pose with metres and degrees (its defaults).
pub fn create_head_pose(x: f64, y: f64, z: f64, roll: f64, pitch: f64, yaw: f64) -> Pose {
    let m = from_euler_xyz(roll.to_radians(), pitch.to_radians(), yaw.to_radians());
    compose(&m, [x, y, z])
}

/// vision.look_at.look_at_world_pose: a pose at the origin whose +X axis
/// points at `target`.
pub fn look_at_world_pose(target: Vector3<f64>) -> Pose {
    let norm = target.norm();
    if norm < 1e-12 {
        return IDENTITY;
    }
    let direction = target / norm;
    let straight = Vector3::x();
    let axis = straight.cross(&direction);
    let axis_norm = axis.norm();
    let rot = if axis_norm < 1e-8 {
        if straight.dot(&direction) > 0.0 {
            Matrix3::identity()
        } else {
            // Opposite: half a turn about an axis perpendicular to +X.
            let perp = straight.cross(&Vector3::z()).normalize();
            from_rotvec(std::f64::consts::PI * perp)
        }
    } else {
        let angle = straight.dot(&direction).clamp(-1.0, 1.0).acos();
        from_rotvec(angle * axis / axis_norm)
    };
    compose(&rot, [0.0; 3])
}

/// utils.interpolation.linear_pose_interpolation. None on a degenerate rotation.
pub fn linear_pose_interpolation(
    start: &[f64],
    target: &[f64],
    t: f64,
    yaw_as_scalar: bool,
) -> Option<Pose> {
    let rot_start = from_matrix(rotation(start))?;
    let rot_end = from_matrix(rotation(target))?;

    let rot_interp = if yaw_as_scalar {
        // Yaw as a signed scalar keeps the path through the front, then slerp
        // only the pitch/roll residual.
        let (yaw_start, yaw_end) = (yaw(&rot_start), yaw(&rot_end));
        let yaw_interp = yaw_start + (yaw_end - yaw_start) * t;
        let res_start = rot_z(-yaw_start) * rot_start;
        let res_end = rot_z(-yaw_end) * rot_end;
        let rotvec_rel = as_rotvec(&(res_start.transpose() * res_end));
        let res_interp = res_start * from_rotvec(rotvec_rel * t);
        rot_z(yaw_interp) * res_interp
    } else {
        let rotvec_rel = as_rotvec(&(rot_start.transpose() * rot_end));
        rot_start * from_rotvec(rotvec_rel * t)
    };

    let pos = |i: usize| start[i] + (target[i] - start[i]) * t;
    Some(compose(&rot_interp, [pos(3), pos(7), pos(11)]))
}

/// utils.interpolation.compose_world_offset: translations add, and the
/// offset's rotation turns the pose about its own origin in world axes.
pub fn compose_world_offset(abs: &[f64], offset: &[f64]) -> Pose {
    let rot = rotation(offset) * rotation(abs);
    compose(
        &rot,
        [abs[3] + offset[3], abs[7] + offset[7], abs[11] + offset[11]],
    )
}

/// distance_between_poses' third value: translation in mm + angle in degrees.
pub fn magic_distance(a: &[f64], b: &[f64]) -> f64 {
    let translation =
        ((a[3] - b[3]).powi(2) + (a[7] - b[7]).powi(2) + (a[11] - b[11]).powi(2)).sqrt();
    let r = rotation(a) * rotation(b).transpose();
    let cos = ((r.trace() - 1.0) / 2.0).clamp(-1.0, 1.0);
    translation * 1000.0 + cos.acos().to_degrees()
}

/// Interpolation curves of utils.interpolation.time_trajectory, t in [0, 1].
#[derive(Debug, Eq, PartialEq, Hash, Clone, Copy, glib::Enum)]
#[repr(u32)]
#[enum_type(name = "GstReachyInterpolation")]
pub enum Interpolation {
    #[enum_value(name = "Linear", nick = "linear")]
    Linear,
    #[enum_value(name = "Minimum jerk", nick = "minjerk")]
    MinJerk,
    #[enum_value(name = "Ease in and out", nick = "ease-in-out")]
    EaseInOut,
    #[enum_value(name = "Cartoon (overshoots)", nick = "cartoon")]
    Cartoon,
}

impl Interpolation {
    pub fn time_trajectory(self, t: f64) -> f64 {
        match self {
            Self::Linear => t,
            Self::MinJerk => 10.0 * t.powi(3) - 15.0 * t.powi(4) + 6.0 * t.powi(5),
            Self::EaseInOut if t < 0.5 => 2.0 * t * t,
            Self::EaseInOut => 1.0 - (-2.0 * t + 2.0).powi(2) / 2.0,
            Self::Cartoon => {
                let c2 = 1.70158 * 1.525;
                if t < 0.5 {
                    ((2.0 * t).powi(2) * ((c2 + 1.0) * 2.0 * t - c2)) / 2.0
                } else {
                    ((2.0 * t - 2.0).powi(2) * ((c2 + 1.0) * (2.0 * t - 2.0) + c2) + 2.0) / 2.0
                }
            }
        }
    }
}
