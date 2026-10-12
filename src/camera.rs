// SPDX-License-Identifier: Apache-2.0

//! Reachy Mini camera model, ported from reachy_mini's `media/camera_constants.py`
//! (ReachyMiniLiteCamSpecs, which the Wireless inherits) and `media/camera_utils.py`.

/// Full-sensor calibration: fx, fy, cx, cy at CALIBRATION_SIZE.
const FX: f64 = 2001.8076426486707;
const FY: f64 = 2003.0778885944105;
const CX: f64 = 1905.876059826701;
const CY: f64 = 1328.3239717935594;
const CALIBRATION_SIZE: (f64, f64) = (3840.0, 2592.0);

/// OpenCV rational + thin prism model: k1, k2, p1, p2, k3, k4, k5, k6, s1..s4.
#[rustfmt::skip]
pub const DISTORTION: [f64; 12] = [
    -1.4652320301298614, 0.6542714131667414, 0.012147809271745049, -0.002677286460143648,
    0.3035939941825349, -1.4300809080461876, 0.570024082887235, 0.3567299243352951,
    0.003057363348400015, 0.0003357614008682464, -0.009897126394310923, -0.002050919484589521,
];

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Intrinsics {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
}

/// camera_utils.intrinsics_for_size for the Reachy Mini calibration: always
/// rescaled, since its principal point lies beyond any streamed frame.
pub fn intrinsics_for_size(crop_scale: f64, width: f64, height: f64) -> Intrinsics {
    // scale_intrinsics
    let (orig_w, orig_h) = CALIBRATION_SIZE;
    Intrinsics {
        fx: FX * (width / orig_w) * crop_scale,
        fy: FY * (height / orig_h) * crop_scale,
        cx: (CX / orig_w) * width,
        cy: (CY / orig_h) * height,
    }
}

/// camera_utils.undistort_points: one pixel to normalized undistorted
/// coordinates, OpenCV's damped fixed-point iteration.
pub fn undistort_point(u: f64, v: f64, k: &Intrinsics, dist: &[f64]) -> (f64, f64) {
    const MAX_ITERATIONS: usize = 20;
    const EPSILON: f64 = 0.01;

    let x0 = (u - k.cx) / k.fx;
    let y0 = (v - k.cy) / k.fy;
    let mut d = [0.0; 14];
    let n = dist.len().min(14);
    d[..n].copy_from_slice(&dist[..n]);

    let (mut x, mut y) = (x0, y0);
    let mut alpha = 1.0;
    let mut prev_error = f64::INFINITY;
    for _ in 0..MAX_ITERATIONS {
        let r2 = x * x + y * y;
        let numerator = 1.0 + ((d[7] * r2 + d[6]) * r2 + d[5]) * r2;
        let denominator = 1.0 + ((d[4] * r2 + d[1]) * r2 + d[0]) * r2;
        let icdist = if denominator == 0.0 {
            1.0
        } else {
            numerator / denominator
        };
        if icdist < 0.0 {
            // The model is invalid at this radius: pinhole fallback.
            return (x0, y0);
        }
        let delta_x = 2.0 * d[2] * x * y + d[3] * (r2 + 2.0 * x * x) + d[8] * r2 + d[9] * r2 * r2;
        let delta_y = d[2] * (r2 + 2.0 * y * y) + 2.0 * d[3] * x * y + d[10] * r2 + d[11] * r2 * r2;

        let new_x = (1.0 - alpha) * x + alpha * (x0 - delta_x) * icdist;
        let new_y = (1.0 - alpha) * y + alpha * (y0 - delta_y) * icdist;

        // Reprojection error of the candidate, in pixels.
        let nr2 = new_x * new_x + new_y * new_y;
        let nr4 = nr2 * nr2;
        let nr6 = nr4 * nr2;
        let cdist = 1.0 + d[0] * nr2 + d[1] * nr4 + d[4] * nr6;
        let icdist2_den = 1.0 + d[5] * nr2 + d[6] * nr4 + d[7] * nr6;
        let icdist2 = if icdist2_den != 0.0 {
            1.0 / icdist2_den
        } else {
            1.0
        };
        let a1 = 2.0 * new_x * new_y;
        let a2 = nr2 + 2.0 * new_x * new_x;
        let a3 = nr2 + 2.0 * new_y * new_y;
        let xd = new_x * cdist * icdist2 + d[2] * a1 + d[3] * a2 + d[8] * nr2 + d[9] * nr4;
        let yd = new_y * cdist * icdist2 + d[2] * a3 + d[3] * a1 + d[10] * nr2 + d[11] * nr4;
        let error = ((xd * k.fx + k.cx - u).powi(2) + (yd * k.fy + k.cy - v).powi(2)).sqrt();

        if error < EPSILON {
            return (new_x, new_y);
        }
        if error > prev_error {
            alpha *= 0.5;
        } else {
            x = new_x;
            y = new_y;
        }
        prev_error = error;
    }
    (x, y)
}
