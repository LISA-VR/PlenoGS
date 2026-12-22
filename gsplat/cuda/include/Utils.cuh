#pragma once

#include "Common.h"

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

namespace gsplat {

namespace cg = cooperative_groups;

///////////////////////////////
// Coordinate Transformations
///////////////////////////////

// Transforms a 3D position from world coordinates to camera coordinates.
// [R | t] is the world-to-camera transformation.
inline __device__ void posW2C(
    const mat3 R,
    const vec3 t,
    const vec3 pW, // Input position in world coordinates
    vec3 &pC       // Output position in camera coordinates
) {
    pC = R * pW + t;
}

// Computes the vector-Jacobian product (VJP) for posW2C.
// This function computes gradients of the transformation with respect to
// inputs.
inline __device__ void posW2C_VJP(
    // Forward inputs
    const mat3 R,
    const vec3 t,
    const vec3 pW, // Input position in world coordinates
    // Gradient output
    const vec3 v_pC, // Gradient of the output position in camera coordinates
    // Gradient inputs (to be accumulated)
    mat3 &v_R, // Gradient w.r.t. R
    vec3 &v_t, // Gradient w.r.t. t
    vec3 &v_pW // Gradient w.r.t. pW
) {
    // Using the rule for differentiating a linear transformation:
    // For D = W * X, G = dL/dD
    // dL/dW = G * X^T, dL/dX = W^T * G
    v_R += glm::outerProduct(v_pC, pW);
    v_t += v_pC;
    v_pW += glm::transpose(R) * v_pC;
}

// Transforms a covariance matrix from world coordinates to camera coordinates.
inline __device__ void covarW2C(
    const mat3 R,
    const mat3 covarW, // Input covariance matrix in world coordinates
    mat3 &covarC       // Output covariance matrix in camera coordinates
) {
    covarC = R * covarW * glm::transpose(R);
}

// Computes the vector-Jacobian product (VJP) for covarW2C.
// This function computes gradients of the transformation with respect to
// inputs.
inline __device__ void covarW2C_VJP(
    // Forward inputs
    const mat3 R,
    const mat3 covarW, // Input covariance matrix in world coordinates
    // Gradient output
    const mat3 v_covarC, // Gradient of the output covariance matrix in camera
                         // coordinates
    // Gradient inputs (to be accumulated)
    mat3 &v_R,     // Gradient w.r.t. rotation matrix
    mat3 &v_covarW // Gradient w.r.t. world covariance matrix
) {
    // Using the rule for differentiating quadratic forms:
    // For D = W * X * W^T, G = dL/dD
    // dL/dX = W^T * G * W
    // dL/dW = G * W * X^T + G^T * W * X
    v_R += v_covarC * R * glm::transpose(covarW) +
           glm::transpose(v_covarC) * R * covarW;
    v_covarW += glm::transpose(R) * v_covarC * R;
}

///////////////////////////////
// Reduce
///////////////////////////////

template <uint32_t DIM, class WarpT>
inline __device__ void warpSum(float *val, WarpT &warp) {
#pragma unroll
    for (uint32_t i = 0; i < DIM; i++) {
        val[i] = cg::reduce(warp, val[i], cg::plus<float>());
    }
}

template <class WarpT> inline __device__ void warpSum(float &val, WarpT &warp) {
    val = cg::reduce(warp, val, cg::plus<float>());
}

template <class WarpT> inline __device__ void warpSum(vec4 &val, WarpT &warp) {
    val.x = cg::reduce(warp, val.x, cg::plus<float>());
    val.y = cg::reduce(warp, val.y, cg::plus<float>());
    val.z = cg::reduce(warp, val.z, cg::plus<float>());
    val.w = cg::reduce(warp, val.w, cg::plus<float>());
}

template <class WarpT> inline __device__ void warpSum(vec3 &val, WarpT &warp) {
    val.x = cg::reduce(warp, val.x, cg::plus<float>());
    val.y = cg::reduce(warp, val.y, cg::plus<float>());
    val.z = cg::reduce(warp, val.z, cg::plus<float>());
}

template <class WarpT> inline __device__ void warpSum(vec2 &val, WarpT &warp) {
    val.x = cg::reduce(warp, val.x, cg::plus<float>());
    val.y = cg::reduce(warp, val.y, cg::plus<float>());
}

template <class WarpT> inline __device__ void warpSum(mat4 &val, WarpT &warp) {
    warpSum(val[0], warp);
    warpSum(val[1], warp);
    warpSum(val[2], warp);
    warpSum(val[3], warp);
}

template <class WarpT> inline __device__ void warpSum(mat3 &val, WarpT &warp) {
    warpSum(val[0], warp);
    warpSum(val[1], warp);
    warpSum(val[2], warp);
}

template <class WarpT> inline __device__ void warpSum(mat2 &val, WarpT &warp) {
    warpSum(val[0], warp);
    warpSum(val[1], warp);
}

template <class WarpT> inline __device__ void warpMax(float &val, WarpT &warp) {
    val = cg::reduce(warp, val, cg::greater<float>());
}

///////////////////////////////
// Quaternion
///////////////////////////////

inline __device__ mat3 quat_to_rotmat(const vec4 quat) {
    float w = quat[0], x = quat[1], y = quat[2], z = quat[3];
    // normalize
    float inv_norm = rsqrt(x * x + y * y + z * z + w * w);
    x *= inv_norm;
    y *= inv_norm;
    z *= inv_norm;
    w *= inv_norm;
    float x2 = x * x, y2 = y * y, z2 = z * z;
    float xy = x * y, xz = x * z, yz = y * z;
    float wx = w * x, wy = w * y, wz = w * z;
    return mat3(
        (1.f - 2.f * (y2 + z2)),
        (2.f * (xy + wz)),
        (2.f * (xz - wy)), // 1st col
        (2.f * (xy - wz)),
        (1.f - 2.f * (x2 + z2)),
        (2.f * (yz + wx)), // 2nd col
        (2.f * (xz + wy)),
        (2.f * (yz - wx)),
        (1.f - 2.f * (x2 + y2)) // 3rd col
    );
}

inline __device__ void
quat_to_rotmat_vjp(const vec4 quat, const mat3 v_R, vec4 &v_quat) {
    float w = quat[0], x = quat[1], y = quat[2], z = quat[3];
    // normalize
    float inv_norm = rsqrt(x * x + y * y + z * z + w * w);
    x *= inv_norm;
    y *= inv_norm;
    z *= inv_norm;
    w *= inv_norm;
    vec4 v_quat_n = vec4(
        2.f * (x * (v_R[1][2] - v_R[2][1]) + y * (v_R[2][0] - v_R[0][2]) +
               z * (v_R[0][1] - v_R[1][0])),
        2.f *
            (-2.f * x * (v_R[1][1] + v_R[2][2]) + y * (v_R[0][1] + v_R[1][0]) +
             z * (v_R[0][2] + v_R[2][0]) + w * (v_R[1][2] - v_R[2][1])),
        2.f * (x * (v_R[0][1] + v_R[1][0]) - 2.f * y * (v_R[0][0] + v_R[2][2]) +
               z * (v_R[1][2] + v_R[2][1]) + w * (v_R[2][0] - v_R[0][2])),
        2.f * (x * (v_R[0][2] + v_R[2][0]) + y * (v_R[1][2] + v_R[2][1]) -
               2.f * z * (v_R[0][0] + v_R[1][1]) + w * (v_R[0][1] - v_R[1][0]))
    );

    vec4 quat_n = vec4(w, x, y, z);
    v_quat += (v_quat_n - glm::dot(v_quat_n, quat_n) * quat_n) * inv_norm;
}

inline __device__ void quat_scale_to_covar_preci(
    const vec4 quat,
    const vec3 scale,
    // optional outputs
    mat3 *covar,
    mat3 *preci
) {
    mat3 R = quat_to_rotmat(quat);
    if (covar != nullptr) {
        // C = R * S * S * Rt
        mat3 S =
            mat3(scale[0], 0.f, 0.f, 0.f, scale[1], 0.f, 0.f, 0.f, scale[2]);
        mat3 M = R * S;
        *covar = M * glm::transpose(M);
    }
    if (preci != nullptr) {
        // P = R * S^-1 * S^-1 * Rt
        mat3 S = mat3(
            1.0f / scale[0],
            0.f,
            0.f,
            0.f,
            1.0f / scale[1],
            0.f,
            0.f,
            0.f,
            1.0f / scale[2]
        );
        mat3 M = R * S;
        *preci = M * glm::transpose(M);
    }
}

inline __device__ void quat_scale_to_covar_vjp(
    // fwd inputs
    const vec4 quat,
    const vec3 scale,
    // precompute
    const mat3 R,
    // grad outputs
    const mat3 v_covar,
    // grad inputs
    vec4 &v_quat,
    vec3 &v_scale
) {
    float w = quat[0], x = quat[1], y = quat[2], z = quat[3];
    float sx = scale[0], sy = scale[1], sz = scale[2];

    // M = R * S
    mat3 S = mat3(sx, 0.f, 0.f, 0.f, sy, 0.f, 0.f, 0.f, sz);
    mat3 M = R * S;

    // https://math.stackexchange.com/a/3850121
    // for D = W * X, G = df/dD
    // df/dW = G * XT, df/dX = WT * G
    // so
    // for D = M * Mt,
    // df/dM = df/dM + df/dMt = G * M + (Mt * G)t = G * M + Gt * M
    mat3 v_M = (v_covar + glm::transpose(v_covar)) * M;
    mat3 v_R = v_M * S;

    // grad for (quat, scale) from covar
    quat_to_rotmat_vjp(quat, v_R, v_quat);

    v_scale[0] +=
        R[0][0] * v_M[0][0] + R[0][1] * v_M[0][1] + R[0][2] * v_M[0][2];
    v_scale[1] +=
        R[1][0] * v_M[1][0] + R[1][1] * v_M[1][1] + R[1][2] * v_M[1][2];
    v_scale[2] +=
        R[2][0] * v_M[2][0] + R[2][1] * v_M[2][1] + R[2][2] * v_M[2][2];
}

inline __device__ void quat_scale_to_preci_vjp(
    // fwd inputs
    const vec4 quat,
    const vec3 scale,
    // precompute
    const mat3 R,
    // grad outputs
    const mat3 v_preci,
    // grad inputs
    vec4 &v_quat,
    vec3 &v_scale
) {
    float w = quat[0], x = quat[1], y = quat[2], z = quat[3];
    float sx = 1.0f / scale[0], sy = 1.0f / scale[1], sz = 1.0f / scale[2];

    // M = R * S
    mat3 S = mat3(sx, 0.f, 0.f, 0.f, sy, 0.f, 0.f, 0.f, sz);
    mat3 M = R * S;

    // https://math.stackexchange.com/a/3850121
    // for D = W * X, G = df/dD
    // df/dW = G * XT, df/dX = WT * G
    // so
    // for D = M * Mt,
    // df/dM = df/dM + df/dMt = G * M + (Mt * G)t = G * M + Gt * M
    mat3 v_M = (v_preci + glm::transpose(v_preci)) * M;
    mat3 v_R = v_M * S;

    // grad for (quat, scale) from preci
    quat_to_rotmat_vjp(quat, v_R, v_quat);

    v_scale[0] +=
        -sx * sx *
        (R[0][0] * v_M[0][0] + R[0][1] * v_M[0][1] + R[0][2] * v_M[0][2]);
    v_scale[1] +=
        -sy * sy *
        (R[1][0] * v_M[1][0] + R[1][1] * v_M[1][1] + R[1][2] * v_M[1][2]);
    v_scale[2] +=
        -sz * sz *
        (R[2][0] * v_M[2][0] + R[2][1] * v_M[2][1] + R[2][2] * v_M[2][2]);
}

inline __device__ void quat_scale_to_covar_preci_half(
    const vec4 quat,
    const vec3 scale,
    // optional outputs
    mat3 *covar_half,
    mat3 *preci_half
) {
    mat3 R = quat_to_rotmat(quat);
    if (covar_half != nullptr) {
        // C = R * S
        mat3 S =
            mat3(scale[0], 0.f, 0.f, 0.f, scale[1], 0.f, 0.f, 0.f, scale[2]);
        *covar_half = R * S;
    }
    if (preci_half != nullptr) {
        // P = R * S^-1
        mat3 S = mat3(
            1.0f / scale[0],
            0.f,
            0.f,
            0.f,
            1.0f / scale[1],
            0.f,
            0.f,
            0.f,
            1.0f / scale[2]
        );
        *preci_half = R * S;
    }
}

inline __device__ void quat_scale_to_preci_half_vjp(
    // fwd inputs
    const vec4 quat,
    const vec3 scale,
    // precompute
    const mat3 R,
    // grad outputs
    const mat3 v_M, // M is perci_half
    // grad inputs
    vec4 &v_quat,
    vec3 &v_scale
) {
    float w = quat[0], x = quat[1], y = quat[2], z = quat[3];
    float sx = 1.0f / scale[0], sy = 1.0f / scale[1], sz = 1.0f / scale[2];

    // M = R * S
    mat3 S = mat3(sx, 0.f, 0.f, 0.f, sy, 0.f, 0.f, 0.f, sz);
    mat3 v_R = v_M * S;

    // grad for (quat, scale) from preci
    quat_to_rotmat_vjp(quat, v_R, v_quat);

    v_scale[0] +=
        -sx * sx *
        (R[0][0] * v_M[0][0] + R[0][1] * v_M[0][1] + R[0][2] * v_M[0][2]);
    v_scale[1] +=
        -sy * sy *
        (R[1][0] * v_M[1][0] + R[1][1] * v_M[1][1] + R[1][2] * v_M[1][2]);
    v_scale[2] +=
        -sz * sz *
        (R[2][0] * v_M[2][0] + R[2][1] * v_M[2][1] + R[2][2] * v_M[2][2]);
}

///////////////////////////////
// Misc
///////////////////////////////

inline __device__ void
inverse_vjp(const mat2 Minv, const mat2 v_Minv, mat2 &v_M) {
    // P = M^-1
    // df/dM = -P * df/dP * P
    v_M += -Minv * v_Minv * Minv;
}

inline __device__ float
add_blur(const float eps2d, mat2 &covar, float &compensation) {
    float det_orig = covar[0][0] * covar[1][1] - covar[0][1] * covar[1][0];
    covar[0][0] += eps2d;
    covar[1][1] += eps2d;
    float det_blur = covar[0][0] * covar[1][1] - covar[0][1] * covar[1][0];
    compensation = sqrt(max(0.f, det_orig / det_blur));
    return det_blur;
}

inline __device__ void add_blur_vjp(
    const float eps2d,
    const mat2 conic_blur,
    const float compensation,
    const float v_compensation,
    mat2 &v_covar
) {
    // comp = sqrt(det(covar) / det(covar_blur))

    // d [det(M)] / d M = adj(M)
    // d [det(M + aI)] / d M  = adj(M + aI) = adj(M) + a * I
    // d [det(M) / det(M + aI)] / d M
    // = (det(M + aI) * adj(M) - det(M) * adj(M + aI)) / (det(M + aI))^2
    // = adj(M) / det(M + aI) - adj(M + aI) / det(M + aI) * comp^2
    // = (adj(M) - adj(M + aI) * comp^2) / det(M + aI)
    // given that adj(M + aI) = adj(M) + a * I
    // = (adj(M + aI) - aI - adj(M + aI) * comp^2) / det(M + aI)
    // given that adj(M) / det(M) = inv(M)
    // = (1 - comp^2) * inv(M + aI) - aI / det(M + aI)
    // given det(inv(M)) = 1 / det(M)
    // = (1 - comp^2) * inv(M + aI) - aI * det(inv(M + aI))
    // = (1 - comp^2) * conic_blur - aI * det(conic_blur)

    float det_conic_blur = conic_blur[0][0] * conic_blur[1][1] -
                           conic_blur[0][1] * conic_blur[1][0];
    float v_sqr_comp = v_compensation * 0.5 / (compensation + 1e-6);
    float one_minus_sqr_comp = 1 - compensation * compensation;
    v_covar[0][0] += v_sqr_comp * (one_minus_sqr_comp * conic_blur[0][0] -
                                   eps2d * det_conic_blur);
    v_covar[0][1] += v_sqr_comp * (one_minus_sqr_comp * conic_blur[0][1]);
    v_covar[1][0] += v_sqr_comp * (one_minus_sqr_comp * conic_blur[1][0]);
    v_covar[1][1] += v_sqr_comp * (one_minus_sqr_comp * conic_blur[1][1] -
                                   eps2d * det_conic_blur);
}

///////////////////////////////
// Projection Related
///////////////////////////////

inline __device__ void ortho_proj(
    // inputs
    const vec3 mean3d,
    const mat3 cov3d,
    const float fx,
    const float fy,
    const float cx,
    const float cy,
    const uint32_t width,
    const uint32_t height,
    // outputs
    mat2 &cov2d,
    vec2 &mean2d
) {
    float x = mean3d[0], y = mean3d[1], z = mean3d[2];

    // mat3x2 is 3 columns x 2 rows.
    mat3x2 J = mat3x2(
        fx,
        0.f, // 1st column
        0.f,
        fy, // 2nd column
        0.f,
        0.f // 3rd column
    );
    cov2d = J * cov3d * glm::transpose(J);
    mean2d = vec2({fx * x + cx, fy * y + cy});
}

inline __device__ void ortho_proj_vjp(
    // fwd inputs
    const vec3 mean3d,
    const mat3 cov3d,
    const float fx,
    const float fy,
    const float cx,
    const float cy,
    const uint32_t width,
    const uint32_t height,
    // grad outputs
    const mat2 v_cov2d,
    const vec2 v_mean2d,
    // grad inputs
    vec3 &v_mean3d,
    mat3 &v_cov3d
) {
    float x = mean3d[0], y = mean3d[1], z = mean3d[2];

    // mat3x2 is 3 columns x 2 rows.
    mat3x2 J = mat3x2(
        fx,
        0.f, // 1st column
        0.f,
        fy, // 2nd column
        0.f,
        0.f // 3rd column
    );

    // cov = J * V * Jt; G = df/dcov = v_cov
    // -> df/dV = Jt * G * J
    // -> df/dJ = G * J * Vt + Gt * J * V
    v_cov3d += glm::transpose(J) * v_cov2d * J;

    // df/dx = fx * df/dpixx
    // df/dy = fy * df/dpixy
    // df/dz = 0
    v_mean3d += vec3(fx * v_mean2d[0], fy * v_mean2d[1], 0.f);
}

inline __device__ void persp_proj(
    // inputs
    const vec3 mean3d,
    const mat3 cov3d,
    const float fx,
    const float fy,
    const float cx,
    const float cy,
    const uint32_t width,
    const uint32_t height,
    // outputs
    mat2 &cov2d,
    vec2 &mean2d
) {
    float x = mean3d[0], y = mean3d[1], z = mean3d[2];

    float tan_fovx = 0.5f * width / fx;
    float tan_fovy = 0.5f * height / fy;
    float lim_x_pos = (width - cx) / fx + 0.3f * tan_fovx;
    float lim_x_neg = cx / fx + 0.3f * tan_fovx;
    float lim_y_pos = (height - cy) / fy + 0.3f * tan_fovy;
    float lim_y_neg = cy / fy + 0.3f * tan_fovy;

    float rz = 1.f / z;
    float rz2 = rz * rz;
    float tx = z * min(lim_x_pos, max(-lim_x_neg, x * rz));
    float ty = z * min(lim_y_pos, max(-lim_y_neg, y * rz));

    // mat3x2 is 3 columns x 2 rows.
    mat3x2 J = mat3x2(
        fx * rz,
        0.f, // 1st column
        0.f,
        fy * rz, // 2nd column
        -fx * tx * rz2,
        -fy * ty * rz2 // 3rd column
    );
    cov2d = J * cov3d * glm::transpose(J);
    mean2d = vec2({fx * x * rz + cx, fy * y * rz + cy});
}

inline __device__ void persp_proj_vjp(
    // fwd inputs
    const vec3 mean3d,
    const mat3 cov3d,
    const float fx,
    const float fy,
    const float cx,
    const float cy,
    const uint32_t width,
    const uint32_t height,
    // grad outputs
    const mat2 v_cov2d,
    const vec2 v_mean2d,
    // grad inputs
    vec3 &v_mean3d,
    mat3 &v_cov3d
) {
    float x = mean3d[0], y = mean3d[1], z = mean3d[2];

    float tan_fovx = 0.5f * width / fx;
    float tan_fovy = 0.5f * height / fy;
    float lim_x_pos = (width - cx) / fx + 0.3f * tan_fovx;
    float lim_x_neg = cx / fx + 0.3f * tan_fovx;
    float lim_y_pos = (height - cy) / fy + 0.3f * tan_fovy;
    float lim_y_neg = cy / fy + 0.3f * tan_fovy;

    float rz = 1.f / z;
    float rz2 = rz * rz;
    float tx = z * min(lim_x_pos, max(-lim_x_neg, x * rz));
    float ty = z * min(lim_y_pos, max(-lim_y_neg, y * rz));

    // mat3x2 is 3 columns x 2 rows.
    mat3x2 J = mat3x2(
        fx * rz,
        0.f, // 1st column
        0.f,
        fy * rz, // 2nd column
        -fx * tx * rz2,
        -fy * ty * rz2 // 3rd column
    );

    // cov = J * V * Jt; G = df/dcov = v_cov
    // -> df/dV = Jt * G * J
    // -> df/dJ = G * J * Vt + Gt * J * V
    v_cov3d += glm::transpose(J) * v_cov2d * J;

    // df/dx = fx * rz * df/dpixx
    // df/dy = fy * rz * df/dpixy
    // df/dz = - fx * mean.x * rz2 * df/dpixx - fy * mean.y * rz2 * df/dpixy
    v_mean3d += vec3(
        fx * rz * v_mean2d[0],
        fy * rz * v_mean2d[1],
        -(fx * x * v_mean2d[0] + fy * y * v_mean2d[1]) * rz2
    );

    // df/dx = -fx * rz2 * df/dJ_02
    // df/dy = -fy * rz2 * df/dJ_12
    // df/dz = -fx * rz2 * df/dJ_00 - fy * rz2 * df/dJ_11
    //         + 2 * fx * tx * rz3 * df/dJ_02 + 2 * fy * ty * rz3
    float rz3 = rz2 * rz;
    mat3x2 v_J = v_cov2d * J * glm::transpose(cov3d) +
                 glm::transpose(v_cov2d) * J * cov3d;

    // fov clipping
    if (x * rz <= lim_x_pos && x * rz >= -lim_x_neg) {
        v_mean3d.x += -fx * rz2 * v_J[2][0];
    } else {
        v_mean3d.z += -fx * rz3 * v_J[2][0] * tx;
    }
    if (y * rz <= lim_y_pos && y * rz >= -lim_y_neg) {
        v_mean3d.y += -fy * rz2 * v_J[2][1];
    } else {
        v_mean3d.z += -fy * rz3 * v_J[2][1] * ty;
    }
    v_mean3d.z += -fx * rz2 * v_J[0][0] - fy * rz2 * v_J[1][1] +
                  2.f * fx * tx * rz3 * v_J[2][0] +
                  2.f * fy * ty * rz3 * v_J[2][1];
}

inline __device__ void fisheye_proj(
    // inputs
    const vec3 mean3d,
    const mat3 cov3d,
    const float fx,
    const float fy,
    const float cx,
    const float cy,
    const uint32_t width,
    const uint32_t height,
    // outputs
    mat2 &cov2d,
    vec2 &mean2d
) {
    float x = mean3d[0], y = mean3d[1], z = mean3d[2];

    float eps = 0.0000001f;
    float xy_len = glm::length(glm::vec2({x, y})) + eps;
    float theta = glm::atan(xy_len, z + eps);
    mean2d = vec2({x * fx * theta / xy_len + cx, y * fy * theta / xy_len + cy});

    float x2 = x * x + eps;
    float y2 = y * y;
    float xy = x * y;
    float x2y2 = x2 + y2;
    float x2y2z2_inv = 1.f / (x2y2 + z * z);

    float b = glm::atan(xy_len, z) / xy_len / x2y2;
    float a = z * x2y2z2_inv / (x2y2);
    mat3x2 J = mat3x2(
        fx * (x2 * a + y2 * b),
        fy * xy * (a - b),
        fx * xy * (a - b),
        fy * (y2 * a + x2 * b),
        -fx * x * x2y2z2_inv,
        -fy * y * x2y2z2_inv
    );
    cov2d = J * cov3d * glm::transpose(J);
}

inline __device__ void fisheye_proj_vjp(
    // fwd inputs
    const vec3 mean3d,
    const mat3 cov3d,
    const float fx,
    const float fy,
    const float cx,
    const float cy,
    const uint32_t width,
    const uint32_t height,
    // grad outputs
    const mat2 v_cov2d,
    const vec2 v_mean2d,
    // grad inputs
    vec3 &v_mean3d,
    mat3 &v_cov3d
) {
    float x = mean3d[0], y = mean3d[1], z = mean3d[2];

    const float eps = 0.0000001f;
    float x2 = x * x + eps;
    float y2 = y * y;
    float xy = x * y;
    float x2y2 = x2 + y2;
    float len_xy = length(glm::vec2({x, y})) + eps;
    const float x2y2z2 = x2y2 + z * z;
    float x2y2z2_inv = 1.f / x2y2z2;
    float b = glm::atan(len_xy, z) / len_xy / x2y2;
    float a = z * x2y2z2_inv / (x2y2);
    v_mean3d += vec3(
        fx * (x2 * a + y2 * b) * v_mean2d[0] + fy * xy * (a - b) * v_mean2d[1],
        fx * xy * (a - b) * v_mean2d[0] + fy * (y2 * a + x2 * b) * v_mean2d[1],
        -fx * x * x2y2z2_inv * v_mean2d[0] - fy * y * x2y2z2_inv * v_mean2d[1]
    );

    const float theta = glm::atan(len_xy, z);
    const float J_b = theta / len_xy / x2y2;
    const float J_a = z * x2y2z2_inv / (x2y2);
    // mat3x2 is 3 columns x 2 rows.
    mat3x2 J = mat3x2(
        fx * (x2 * J_a + y2 * J_b),
        fy * xy * (J_a - J_b), // 1st column
        fx * xy * (J_a - J_b),
        fy * (y2 * J_a + x2 * J_b), // 2nd column
        -fx * x * x2y2z2_inv,
        -fy * y * x2y2z2_inv // 3rd column
    );
    v_cov3d += glm::transpose(J) * v_cov2d * J;

    mat3x2 v_J = v_cov2d * J * glm::transpose(cov3d) +
                 glm::transpose(v_cov2d) * J * cov3d;
    float l4 = x2y2z2 * x2y2z2;

    float E = -l4 * x2y2 * theta + x2y2z2 * x2y2 * len_xy * z;
    float F = 3 * l4 * theta - 3 * x2y2z2 * len_xy * z - 2 * x2y2 * len_xy * z;

    float A = x * (3 * E + x2 * F);
    float B = y * (E + x2 * F);
    float C = x * (E + y2 * F);
    float D = y * (3 * E + y2 * F);

    float S1 = x2 - y2 - z * z;
    float S2 = y2 - x2 - z * z;
    float inv1 = x2y2z2_inv * x2y2z2_inv;
    float inv2 = inv1 / (x2y2 * x2y2 * len_xy);

    float dJ_dx00 = fx * A * inv2;
    float dJ_dx01 = fx * B * inv2;
    float dJ_dx02 = fx * S1 * inv1;
    float dJ_dx10 = fy * B * inv2;
    float dJ_dx11 = fy * C * inv2;
    float dJ_dx12 = 2.f * fy * xy * inv1;

    float dJ_dy00 = dJ_dx01;
    float dJ_dy01 = fx * C * inv2;
    float dJ_dy02 = 2.f * fx * xy * inv1;
    float dJ_dy10 = dJ_dx11;
    float dJ_dy11 = fy * D * inv2;
    float dJ_dy12 = fy * S2 * inv1;

    float dJ_dz00 = dJ_dx02;
    float dJ_dz01 = dJ_dy02;
    float dJ_dz02 = 2.f * fx * x * z * inv1;
    float dJ_dz10 = dJ_dx12;
    float dJ_dz11 = dJ_dy12;
    float dJ_dz12 = 2.f * fy * y * z * inv1;

    float dL_dtx_raw = dJ_dx00 * v_J[0][0] + dJ_dx01 * v_J[1][0] +
                       dJ_dx02 * v_J[2][0] + dJ_dx10 * v_J[0][1] +
                       dJ_dx11 * v_J[1][1] + dJ_dx12 * v_J[2][1];
    float dL_dty_raw = dJ_dy00 * v_J[0][0] + dJ_dy01 * v_J[1][0] +
                       dJ_dy02 * v_J[2][0] + dJ_dy10 * v_J[0][1] +
                       dJ_dy11 * v_J[1][1] + dJ_dy12 * v_J[2][1];
    float dL_dtz_raw = dJ_dz00 * v_J[0][0] + dJ_dz01 * v_J[1][0] +
                       dJ_dz02 * v_J[2][0] + dJ_dz10 * v_J[0][1] +
                       dJ_dz11 * v_J[1][1] + dJ_dz12 * v_J[2][1];
    v_mean3d.x += dL_dtx_raw;
    v_mean3d.y += dL_dty_raw;
    v_mean3d.z += dL_dtz_raw;
}

// Device function to generate microlens centers
// Returns the number of centers generated
inline __device__ int generate_microlens_centers(
    float D,
    float center_x,
    float center_y,
    int image_width,
    int image_height,
    float2* centers,      // Output: array to store (cx, cy) centers
    int3* hex_coords      // Output: array to store (q, r, s) coordinates
) {
    const float cx0 = center_x;
    const float cy0 = center_y;
    
    // Vertical spacing between rows
    const float v = sqrtf(3.0f) / 2.0f * D;
    
    const int W = image_width;
    const int H = image_height;
    
    // Compute conservative q/r bounds
    const int r_min = static_cast<int>(floorf((-cy0) / v)) - 2;  // -2 and +2 for margin
    const int r_max = static_cast<int>(ceilf((H - cy0) / v)) + 2;
    const int q_min = static_cast<int>(floorf((-cx0 - 0.5f * D) / D)) - 2;
    const int q_max = static_cast<int>(ceilf((W - cx0 + 0.5f * D) / D)) + 2;
    
    // Margins for edge microlenses
    const float margin_x = D;
    const float margin_y = v;
    
    int count = 0;
    
    for (int r = r_min; r <= r_max; ++r) {
        for (int q = q_min; q <= q_max; ++q) {
            int s = -q - r;
            
            // Row offset using bit operation
            float row_offset = 0.5f * (r & 1);
            float cx = cx0 + D * (q + row_offset);
            float cy = cy0 + v * r;
            // float cx = D * (q + row_offset);
            // float cy = v * r;
            
            // Check if within bounds with margin
            if ((-margin_x <= cx && cx <= W + margin_x) && 
                (-margin_y <= cy && cy <= H + margin_y)) {
                centers[count].x = cx;
                centers[count].y = cy;
                hex_coords[count].x = q;
                hex_coords[count].y = r;
                hex_coords[count].z = s;
                count++;
            }
        }
    }
    
    return count;
}

// inline __device__ void plenoptic_proj2(
//     // inputs
//     const vec3 mean3d,
//     const mat3 cov3d,
//     const vec3 main_lens_P,
//     const uint32_t width,
//     const uint32_t height,
//     const float cx_lens, // microlens center x in pixels
//     const float cy_lens, // microlens center y in pixels
//     const float D, // microlens diameter in pixels
//     const float pix, // pixel size (mm)
//     const float F, // focal length of main lens (mm)
//     const float M, // distance between the main lens’ focal plane and the MLA (mm)
//     const float s, // distance between the MLA and the sensor (mm)
//     const float ox, // optical center x of main lens (mm)
//     const float oy, // optical center y of main lens (mm),
//     // outputs
//     mat2 &cov2d,
//     vec2 &mean2d
// ){
//     // this function is the same as plenoptic_proj but already receive the main lens projection

//     // input
//     const float x1 = main_lens_P.x - (width / 2.0f);           // real microlens center x in mm
//     const float y1 = main_lens_P.y - (height / 2.0f);         // real microlens center y in mm
//     const float z1 = main_lens_P.z;

//     // translation from main lens coordinates to microlens coordinates
//     float x2 = -x1  - (cx_lens - (width / 2.0f)) * pix;
//     float y2 = -y1  - (cy_lens - (height / 2.0f)) * pix;
//     float z2 = -z1 - F - M;

//     // projection through microlens
//     float x3 = s*x2 + z2*(cx_lens* pix); 
//     float y3 = s*y2 + z2*(cy_lens* pix);
//     float z3 = z2;

//     // homogenisation
//     float x4 = x3 / z3 ;
//     float y4 = y3 / z3 ;

//     // from mm to pix
//     float x_final = x4 / pix;
//     float y_final = y4 / pix;

//     mean2d = vec2({x_final, y_final});

//     // jacobian
//     const float X = mean3d[0];
//     const float Y = mean3d[1];
//     const float Z = mean3d[2];

//     const float cx_mm = (cx_lens - (width / 2.0f)) * pix;           // real microlens center x in mm
//     const float cy_mm = (cy_lens - (height / 2.0f)) * pix;         // real microlens center y in mm
//     const float dxdX = (s*F)/(z2*(Z-F)*pix) ;
//     const float dxdY = 0.0f;
//     const float dydY = (s*F)/(z2*(Z-F)*pix);
//     const float dydX = 0.0f;

    
//     const float FmZ = F - Z;
//     const float ZmF = Z - F;
//     const float zmf2 = ZmF * ZmF;
//     const float FmZ2 = FmZ*FmZ;
//     const float zPrime = (F*F)/(ZmF*ZmF);


//     const float dxdZ = (-s/(z2*z2*pix)) * ((F*X*z2)/(FmZ2) + (F*X*zPrime/FmZ) + cx_mm*zPrime*(2-z2));
//     const float dydZ = (-s/(z2*z2*pix)) * ((F*Y*z2)/(FmZ2) + (F*Y*zPrime/FmZ) + cy_mm*zPrime*(2-z2));

//     // Construct the 2x3 Jacobian matrix
//     mat3x2 J = mat3x2(
//         dxdX,
//         dydX, // 1st column (derivatives w.r.t. X)
//         dxdY,
//         dydY, // 2nd column (derivatives w.r.t. Y)
//         dxdZ,
//         dydZ  // 3rd column (derivatives w.r.t. Z)
//     );

//     // Project 3D covariance to 2D
//     cov2d = J * cov3d * glm::transpose(J);
// }

inline __device__ void plenoptic_proj(
    // inputs
    const vec3 mean3d,
    const mat3 cov3d,
    const uint32_t width,
    const uint32_t height,
    const float cx_lens, // microlens center x in pixels
    const float cy_lens, // microlens center y in pixels
    const float _D, // microlens diameter in pixels
    const float pix, // pixel size (mm)
    const float F, // focal length of main lens (mm)
    const float M, // distance between the main lens’ focal plane and the MLA (mm)
    const float s, // distance between the MLA and the sensor (mm)
    const float ox, // optical center x of main lens (mm)
    const float oy, // optical center y of main lens (mm)
    // outputs
    mat2 &cov2d,
    vec2 &mean2d
){
    // plenoptic projection step by step


    // input
    const float X = mean3d[0];
    const float Y = mean3d[1];
    const float Z = mean3d[2];

    // transform cx, cy (pixels) -> mm (for products with F,M,s,Z)
    const float cx_mm = (cx_lens - (width / 2.0f)) * pix;           // real microlens center x in mm
    const float cy_mm = (cy_lens - (height / 2.0f)) * pix;         // real microlens center y in mm

    // projection through main lens
    const float FmZ = F - Z;
    
    float x1 = (F*X) / FmZ;
    float y1 = (F*Y) / FmZ;
    float z1 = (F*Z)/ FmZ;

    // if (blockIdx.x == 0 && threadIdx.x <= 5) {
    //     printf("Gaussian %i: After main lens projection: x=%f, y=%f, z=%f\n", threadIdx.x, x1, y1, z1);
    // }

    // translation from main lens coordinates to microlens coordinates
    float x2 = -x1  -cx_mm + ox;
    float y2 = -y1  -cy_mm + oy;
    float z2 = -z1 - F - M; 

    // if (blockIdx.x == 0 && threadIdx.x <= 5) {
    //     printf("Gaussian %i: After translation to microlens coords: x=%f, y=%f, z=%f\n", threadIdx.x, x2, y2, z2);
    // }

    // projection through microlens
    float x3 = s*x2 + z2*(cx_lens* pix);  // by using cx_lens (which axes centers are at 0,0 pix at top left corner) it directly replace the coordinates center at the top left corner of the image, so no need to add (width/2, height/2)
    float y3 = s*y2 + z2*(cy_lens* pix); // by using cy_lens (which axes centers are at 0,0 pix at top left corner) it directly replace the coordinates center at the top left corner of the image, so no need to add (width/2, height/2)
    float z3 = z2;

    // if (blockIdx.x == 0 && threadIdx.x <= 5) {
    //     printf("Gaussian %i: After microlens projection: x=%f, y=%f, z=%f\n", threadIdx.x, x3, y3, z3);
    // }

    // homogenisation
    float x4 = x3 / z3 ;
    float y4 = y3 / z3 ;

    // from mm to pix

    float x_final = x4 / pix;
    float y_final = y4 / pix;

    // if (blockIdx.x == 0 && threadIdx.x <= 5) {
    //     printf("Gaussian %i : Final projected pixel coords: x=%f, y=%f\n", threadIdx.x, x_final, y_final);
    // }

    mean2d = vec2({x_final, y_final});

    // jacobian

    // const float dxdX = (s*F)/(z2*(Z-F)*pix) ;
    // const float dxdY = 0.0f;
    
    // const float dydY = (s*F)/(z2*(Z-F)*pix);
    // const float dydX = 0.0f;

    // const float ZmF = Z - F;
    // const float FmZ2 = FmZ*FmZ;
    // const float zPrime = (F*F)/(ZmF*ZmF);
 
    // const float dxdZ = (-s/(z2*z2*pix)) * ((F*X*z2)/(FmZ2) + (F*X*zPrime/FmZ) + cx_mm*zPrime*(2-z2));
    // const float dydZ = (-s/(z2*z2*pix)) * ((F*Y*z2)/(FmZ2) + (F*Y*zPrime/FmZ) + cy_mm*zPrime*(2-z2));   

    float D = F - Z;
    float A = s / pix;

    float invD = 1.0f / D;
    float invD2 = invD * invD;
    float invZ2 = 1.0f / (z2 * z2);

    // Common factor
    float common_XY = -A * F * invD / z2;

    // d/dX
    float dxdX = common_XY;
    float dydX = 0.0f;

    // d/dY
    float dxdY = 0.0f;
    float dydY = common_XY;

    // d/dZ
    float num_xZ = -z2 * F * X + x2 * F * F;
    float num_yZ = -z2 * F * Y + y2 * F * F;

    const float dxdZ = A * num_xZ * invD2 * invZ2;
    const float dydZ = A * num_yZ * invD2 * invZ2;

    // Construct the 2x3 Jacobian matrix
    mat3x2 J = mat3x2(
        dxdX,
        dydX, // 1st column (derivatives w.r.t. X)
        dxdY,
        dydY, // 2nd column (derivatives w.r.t. Y)
        dxdZ,
        dydZ  // 3rd column (derivatives w.r.t. Z)
    );

    // Project 3D covariance to 2D
    cov2d = J * cov3d * glm::transpose(J);
}

// inline __device__ void plenoptic_proj3(
//     // inputs
//     const vec3 mean3d,
//     const mat3 cov3d,
//     const uint32_t width,
//     const uint32_t height,
//     const float cx_lens, // microlens center x in pixels
//     const float cy_lens, // microlens center y in pixels
//     const float D, // microlens diameter in pixels
//     const float pix, // pixel size (mm)
//     const float F, // focal length of main lens (mm)
//     const float M, // distance between the main lens focal plane and the MLA (mm)
//     const float s, // distance between the MLA and the sensor (mm)
//     const float ox, // optical center x of main lens (mm)
//     const float oy, // optical center y of main lens (mm)
//     // outputs
//     mat2 &cov2d,
//     vec2 &mean2d
// ){
//     // Plenoptic projection following the reference Python implementation
//     // Key fix: include the pitch factor for plenoptic 2.0 cameras
    
//     const float X = mean3d[0];
//     const float Y = mean3d[1];
//     const float Z = mean3d[2];

//     // Pitch factor: accounts for sensor being behind the MLA plane
//     const float pitch_factor = (F + M) / (F + M + s);

//     // Step 1: Project through main lens using homogeneous coordinates
//     // K_M * [X, Y, Z, 1]^T where K_M = [[F,0,0,0],[0,F,0,0],[0,0,F,0],[0,0,-1,F]]
//     // Result after homogenization: (FX/(F-Z), FY/(F-Z), FZ/(F-Z))
//     const float FmZ = F - Z;
//     const float inv_FmZ = 1.0f / FmZ;
    
//     float x1 = F * X * inv_FmZ;  // Position after main lens (mm)
//     float y1 = F * Y * inv_FmZ;
//     float z1 = F * Z * inv_FmZ;

//     // Step 2: Translate to microlens coordinate system
//     // T_m includes the pitch factor and optical center offset
//     const float cx_mm = cx_lens * pix;  // microlens center in mm from image origin
//     const float cy_mm = cy_lens * pix;
    
//     float x2 = -x1 + (-cx_mm + ox) * pitch_factor;
//     float y2 = -y1 + (-cy_mm + oy) * pitch_factor;
//     float z2 = -z1 - F - M;

//     // Step 3: Project through microlens using K_m
//     // K_m = [[s/pix, 0, (cx - ox/pix)*factor + ox/pix],
//     //        [0, s/pix, (cy - oy/pix)*factor + oy/pix],
//     //        [0, 0, 1]]
//     const float s_over_pix = s / pix;
//     const float ox_pix = ox / pix;
//     const float oy_pix = oy / pix;
//     const float Kx = (cx_lens - ox_pix) * pitch_factor + ox_pix;
//     const float Ky = (cy_lens - oy_pix) * pitch_factor + oy_pix;
    
//     float x3 = s_over_pix * x2 + Kx * z2;
//     float y3 = s_over_pix * y2 + Ky * z2;
//     float z3 = z2;

//     // Homogenization to get final 2D position in pixels
//     const float inv_z3 = 1.0f / z3;
//     float x_final = x3 * inv_z3;
//     float y_final = y3 * inv_z3;

//     mean2d = vec2({x_final, y_final});

//     // Jacobian computation for covariance projection
//     // Using the chain rule through all transformations
    
//     // Derivatives of z2 w.r.t. X, Y, Z
//     // z2 = -F*Z/(F-Z) - F - M
//     // dz2/dZ = -F*F / (F-Z)^2
//     const float FmZ2 = FmZ * FmZ;
//     const float dz2_dZ = -F * F / FmZ2;
    
//     // Derivatives of x2, y2 w.r.t. X, Y, Z
//     // x2 = -F*X/(F-Z) + const, so dx2/dX = -F/(F-Z), dx2/dZ = -F*X*(-1)*(F-Z)^(-2)*(-1) = -F*X/(F-Z)^2
//     const float dx2_dX = -F * inv_FmZ;
//     const float dy2_dY = -F * inv_FmZ;
//     const float dx2_dZ = -F * X / FmZ2;
//     const float dy2_dZ = -F * Y / FmZ2;
    
//     // Final Jacobian: d(x_final, y_final) / d(X, Y, Z)
//     // x_final = (s_over_pix * x2 + Kx * z2) / z2 = s_over_pix * x2 / z2 + Kx
//     // dx_final/dX = s_over_pix * dx2_dX / z2
//     // dx_final/dZ = s_over_pix * (dx2_dZ * z2 - x2 * dz2_dZ) / z2^2
    
//     const float inv_z2 = 1.0f / z2;
//     const float inv_z2_sq = inv_z2 * inv_z2;
    
//     const float dxdX = s_over_pix * dx2_dX * inv_z2;
//     const float dxdY = 0.0f;
//     const float dxdZ = s_over_pix * (dx2_dZ * z2 - x2 * dz2_dZ) * inv_z2_sq;
    
//     const float dydX = 0.0f;
//     const float dydY = s_over_pix * dy2_dY * inv_z2;
//     const float dydZ = s_over_pix * (dy2_dZ * z2 - y2 * dz2_dZ) * inv_z2_sq;

//     // Construct the 2x3 Jacobian matrix
//     mat3x2 J = mat3x2(
//         dxdX,
//         dydX, // 1st column (derivatives w.r.t. X)
//         dxdY,
//         dydY, // 2nd column (derivatives w.r.t. Y)
//         dxdZ,
//         dydZ  // 3rd column (derivatives w.r.t. Z)
//     );

//     // Project 3D covariance to 2D
//     cov2d = J * cov3d * glm::transpose(J);
// }


inline __device__ void plenoptic_proj_main_lens(
    // inputs
    const vec3 mean3d,
    const mat3 cov3d,
    const uint32_t width,
    const uint32_t height,
    const float pix,       // pixel size (mm)
    const float F,         // focal length of main lens (mm)
    const float ox,        // optical center x of main lens (mm)
    const float oy,        // optical center y of main lens (mm)
    // outputs
    vec3 &P
) {
    const float X = mean3d[0];
    const float Y = mean3d[1];
    const float Z = mean3d[2];

    float x = ((F*X) / (F - Z)) - ox;
    float y = ((F*Y) / (F - Z)) - oy;
    float z1 = (F*Z)/ (F - Z);
    x /= pix;
    y /= pix;
    P = vec3(-x + width/2, -y+ height/2, z1);
}
inline __device__ void get_closest_microlens_centers(
    // inputs
    float D, // microlens diameter in pixels (size = circumradius = distance from center to vertex)
    float center_x, // microlens array center x in pixels
    float center_y, // microlens array center y in pixels
    const uint32_t width, 
    const uint32_t height,
    const vec3 P, // projected 2D point in pixels (through main lens only)
    int lens_ray, // radius in hexagonal rings (0 = just center, 1 = center only, 2 = center + 6, etc.)
    int lens_per_gaussian, // total number of lenses
    float mla_grid_orientation, // 0 for pointy-top, 1 for flat-top
    int lid, // lens index (for multi-lens per thread)
    // outputs
    vec2 &closest_center // closest microlens centers in pixels
){
    // D is the hex "size" (circumradius: center to vertex distance)
    // For pointy-top hex: width = sqrt(3) * size, height = 2 * size
    // For flat-top hex: width = 2 * size, height = sqrt(3) * size
    float size = D/sqrtf(3.0f); // convert from diameter to circumradius (size)
    
    // Step 1: Transform from pixel coordinates to local coordinates
    // (center_x, center_y) is the origin of the hex grid
    float x = P.x - center_x;
    float y = -P.y + center_y;  // flip y-axis (pixel y grows down, math y grows up)
    
    // Step 2: Convert to axial hex coordinates (q, r)
    // Different formulas for pointy-top vs flat-top orientation
    float q_frac, r_frac;
    
    if (mla_grid_orientation == 0.0f) {
        // POINTY-TOP orientation
        // Formula: q = (sqrt(3)/3 * x - 1/3 * y) / size
        //          r = (2/3 * y) / size
        q_frac = (sqrtf(3.0f) / 3.0f * x - 1.0f / 3.0f * y) / size;
        r_frac = (2.0f / 3.0f * y) / size;
    } else {
        // FLAT-TOP orientation
        // Formula: q = (2/3 * x) / size
        //          r = (-1/3 * x + sqrt(3)/3 * y) / size
        q_frac = (2.0f / 3.0f * x) / size;
        r_frac = (-1.0f / 3.0f * x + sqrtf(3.0f) / 3.0f * y) / size;
    }
    
    // Step 3: Round to nearest hex using cube coordinate rounding
    // In cube coords: q + r + s = 0, so s = -q - r
    float s_frac = -q_frac - r_frac;
    
    int q_round = static_cast<int>(roundf(q_frac));
    int r_round = static_cast<int>(roundf(r_frac));
    int s_round = static_cast<int>(roundf(s_frac));
    
    // Fix rounding errors: the coordinate that changed the most gets corrected
    float q_diff = fabsf(q_round - q_frac);
    float r_diff = fabsf(r_round - r_frac);
    float s_diff = fabsf(s_round - s_frac);
    
    if (q_diff > r_diff && q_diff > s_diff) {
        q_round = -r_round - s_round;
    } else if (r_diff > s_diff) {
        r_round = -q_round - s_round;
    }
    // else: s_round would be corrected, but we don't use it
    
    // Step 4: Generate all centers in the hexagonal pattern
    int idx = 0;
    
  
    // compute which lens to output based on lid
    int target_idx = lid;
    for (int dq = -(lens_ray - 1); dq <= (lens_ray - 1); ++dq) {
        for (int dr = -(lens_ray - 1); dr <= (lens_ray - 1); ++dr) {
            int ds = -dq - dr;
            
            // Check if within the hexagonal radius (Manhattan distance in cube coords / 2)
            int dist = (abs(dq) + abs(dr) + abs(ds)) / 2;
            if (dist >= lens_ray) {
                continue;
            } 

            if (idx == target_idx) {
                int q = q_round + dq;
                int r = r_round + dr;
                
                // Step 5: Convert from axial hex coordinates back to local coordinates
                float x_local, y_local;
                
                if (mla_grid_orientation == 0.0f) {
                    // POINTY-TOP formula: x = size * sqrt(3) * (q + r/2)
                    //                     y = size * 3/2 * r
                    x_local = size * sqrtf(3.0f) * (static_cast<float>(q) + static_cast<float>(r) / 2.0f);
                    y_local = size * 1.5f * static_cast<float>(r);
                } else {
                    // FLAT-TOP formula: x = size * 3/2 * q
                    //                   y = size * sqrt(3) * (r + q/2)
                    x_local = size * 1.5f * static_cast<float>(q);
                    y_local = size * sqrtf(3.0f) * (static_cast<float>(r) + static_cast<float>(q) / 2.0f);
                }
                
                // Step 6: Transform back to pixel coordinates
                closest_center.x = x_local + center_x;
                closest_center.y = -y_local + center_y;  // flip y-axis back
                return; // exit after finding the target lens
            }
            idx++;
        }
    }
}

inline __device__ void plenoptic_proj_vjp(
    // fwd inputs
    const vec3 mean3d,
    const mat3 cov3d,
    const uint32_t width,
    const uint32_t height,
    const float cx_lens,
    const float cy_lens,
    const float D,
    const float pix,
    const float F,
    const float M,
    const float s,
    const float ox,
    const float oy,

    // grad outputs (from rasterizer)
    const mat2 v_cov2d,
    const vec2 v_mean2d,

    // grad inputs (to accumulate)
    vec3 &v_mean3d,
    mat3 &v_cov3d
) {
    // --------------------------------------------------
    // 1. Recompute forward intermediates
    // --------------------------------------------------
    const float X = mean3d.x;
    const float Y = mean3d.y;
    const float Z = mean3d.z;

    const float cx_mm = (cx_lens - (width * 0.5f)) * pix;
    const float cy_mm = (cy_lens - (height * 0.5f)) * pix;

    const float FmZ = F - Z;
    const float ZmF = Z - F;
    const float FmZ2 = FmZ * FmZ;
    const float ZmF2 = ZmF * ZmF;
    
    // z1 = F*Z / (F-Z)
    const float z1 = (F * Z) / FmZ;
    
    // z2 = -z1 - F - M
    const float z2 = -z1 - F - M;
    const float z2_sq = z2 * z2;
    const float z2_cu = z2_sq * z2;
    
    // x1 = F*X / (F-Z), y1 = F*Y / (F-Z)
    const float x1 = (F * X) / FmZ;
    const float y1 = (F * Y) / FmZ;
    
    // x2 = -x1 - cx_mm, y2 = -y1 - cy_mm
    const float x2 = -x1 - cx_mm + ox;
    const float y2 = -y1 - cy_mm + oy;

    const float inv_pix = 1.0f / pix;
    const float zPrime = (F * F) / ZmF2;  // dz1/dZ

    // --------------------------------------------------
    // 2. Recompute Jacobian J (CORRECT VERSION)
    // --------------------------------------------------

    const float A = s / pix;
    const float invD = 1.0f / FmZ;          // 1/(F-Z)
    const float invD2 = invD * invD;

    const float invz2 = 1.0f / z2;
    const float invz2_sq = invz2 * invz2;

    // d/dX, d/dY
    const float common = -A * F * invD * invz2;

    const float dxdX = common;
    const float dydY = common;
    const float dxdY = 0.0f;
    const float dydX = 0.0f;

    // d/dZ
    const float num_xZ = -z2 * F * X + x2 * F * F;
    const float num_yZ = -z2 * F * Y + y2 * F * F;

    const float dxdZ = A * num_xZ * invD2 * invz2_sq;
    const float dydZ = A * num_yZ * invD2 * invz2_sq;

    mat3x2 J = mat3x2(
        dxdX, dydX,
        dxdY, dydY,
        dxdZ, dydZ
    );

    // --------------------------------------------------
    // 3. PART A: Gradient through mean2d directly
    //    v_mean3d += J^T * v_mean2d
    // --------------------------------------------------
    v_mean3d.x += dxdX * v_mean2d.x + dydX * v_mean2d.y;
    v_mean3d.y += dxdY * v_mean2d.x + dydY * v_mean2d.y;
    v_mean3d.z += dxdZ * v_mean2d.x + dydZ * v_mean2d.y;

    // --------------------------------------------------
    // 4. PART B: Gradient through cov2d (direct path)
    //    cov2d = J * cov3d * J^T
    //    v_cov3d += J^T * v_cov2d * J
    // --------------------------------------------------
    v_cov3d += glm::transpose(J) * v_cov2d * J;

    // --------------------------------------------------
    // 5. PART C: Gradient through J (indirect path)
    //    J depends on mean3d, so we need dJ/d(X,Y,Z)
    // --------------------------------------------------
    
    // v_J = dL/dJ = v_cov2d * J * cov3d^T + v_cov2d^T * J * cov3d
    mat3x2 v_J = v_cov2d * J * glm::transpose(cov3d) + 
                 glm::transpose(v_cov2d) * J * cov3d;

    // Now compute second derivatives: d(dxdX)/dZ, d(dxdZ)/dX, d(dxdZ)/dZ, etc.
    
    // Helper values for second derivatives
    const float ZmF3 = ZmF2 * ZmF;
    const float FmZ3 = FmZ2 * FmZ;
    const float z2_4 = z2_sq * z2_sq;
    
    // dzPrime/dZ = d/dZ(F^2/(Z-F)^2) = -2*F^2/(Z-F)^3
    const float dzPrime_dZ = -2.0f * F * F / ZmF3;
    
    // dz2/dZ
    const float dz2_dZ = - (F * F) * invD2;

    // --------------------------------------------------
    // Derivatives of dxdX w.r.t. X, Y, Z
    // dxdX = s*F / (z2 * (Z-F) * pix)
    // --------------------------------------------------
    // d(dxdX)/dX = 0 (no X dependence)
    // d(dxdX)/dY = 0 (no Y dependence)
    // d(dxdX)/dZ:
    //   = s*F/pix * d/dZ[1/(z2 * ZmF)]
    //   = s*F/pix * [(-1)/(z2*ZmF)^2] * (dz2_dZ * ZmF + z2 * 1)
    //   = -common / (z2 * ZmF) * (dz2_dZ * ZmF + z2)
    // d(dxdX)/dZ
    const float d_dxdX_dZ =
        -A * F *
        (
            - ( -z2 + FmZ * dz2_dZ )
            / (FmZ * FmZ * z2 * z2)
        );
    const float d_dydY_dZ = d_dxdX_dZ;  // same formula

    // --------------------------------------------------
    // Derivatives of dxdZ w.r.t. X, Y, Z
    // This is more complex - let me break it down
    // dxdZ = (-s/(z2^2 * pix)) * [A + B + C]
    // where A = F*X*z2/FmZ^2
    //       B = F*X*zPrime/FmZ  
    //       C = cx_mm*zPrime*(2-z2)
    // --------------------------------------------------²
    
    // d(dxdZ)/dX:
    // const float A = F * X * z2 / FmZ2;
    // const float B = F * X * zPrime / FmZ;
    // const float C = cx_mm * zPrime * (2.0f - z2);
    
    // dA/dX = F*z2/FmZ^2
    // dB/dX = F*zPrime/FmZ
    // dC/dX = 0
    // dN/dX
    const float dN_dX =
        -z2 * F
        + F * F * (-F * invD);

    // d(dxdZ)/dX
    const float d_dxdZ_dX =
        A * dN_dX * invD2 * invz2_sq;
    
    // Similarly for dydZ w.r.t. Y
        const float dM_dY =
        -z2 * F
        + F * F * (-F * invD);

    const float d_dydZ_dY =
        A * dM_dY * invD2 * invz2_sq;

    // dN/dZ
    const float dx2_dZ = -F * X * invD2;
    const float dN_dZ =
        -dz2_dZ * F * X
        + dx2_dZ * F * F;

    // denominator
    const float denom = FmZ * FmZ * z2 * z2;

    // derivative of denom
    const float ddenom_dZ =
        2.0f * FmZ * (-1.0f) * z2 * z2 +
        FmZ * FmZ * 2.0f * z2 * dz2_dZ;

    // final second derivative
    const float d_dxdZ_dZ =
        A * (dN_dZ * denom - num_xZ * ddenom_dZ)
        / (denom * denom);
    // same for dydZ w.r.t. Z
    const float dy2_dZ = -F * Y * invD2;
    const float dM_dZ =
        -dz2_dZ * F * Y
        + dy2_dZ * F * F;

    const float d_dydZ_dZ =
        A * (dM_dZ * denom - num_yZ * ddenom_dZ)
        / (denom * denom);

    // --------------------------------------------------
    // Accumulate gradients from v_J
    // v_J is 3x2 (3 columns, 2 rows)
    // v_J[col][row] where col=0,1,2 for X,Y,Z derivatives
    // --------------------------------------------------
    
    // v_mean3d.x += v_J[0][0] * d(J[0][0])/dX + v_J[0][1] * d(J[0][1])/dX + ...
    // But J[0][0] = dxdX, J[0][1] = dydX = 0
    // So only non-zero contributions are from dxdZ and dydZ
    
    // Contribution to v_mean3d.x (from X derivatives of J)
    v_mean3d.x += v_J[2][0] * d_dxdZ_dX;  // d(dxdZ)/dX
    
    // Contribution to v_mean3d.y (from Y derivatives of J)
    v_mean3d.y += v_J[2][1] * d_dydZ_dY;  // d(dydZ)/dY
    
    // Contribution to v_mean3d.z (from Z derivatives of J)
    v_mean3d.z += v_J[0][0] * d_dxdX_dZ;   // d(dxdX)/dZ
    v_mean3d.z += v_J[1][1] * d_dydY_dZ;   // d(dydY)/dZ
    v_mean3d.z += v_J[2][0] * d_dxdZ_dZ;   // d(dxdZ)/dZ
    v_mean3d.z += v_J[2][1] * d_dydZ_dZ;   // d(dydZ)/dZ
} 


inline __device__ vec3 safe_normalize(vec3 v) {
    const float l = v.x * v.x + v.y * v.y + v.z * v.z;
    return l > 0.0f ? (v * rsqrtf(l)) : v;
}

inline __device__ vec3 safe_normalize_bw(const vec3 &v, const vec3 &d_out) {
    const float l = v.x * v.x + v.y * v.y + v.z * v.z;
    if (l > 0.0f) {
        const float il = rsqrtf(l);
        const float il3 = (il * il * il);
        return il * d_out - il3 * glm::dot(d_out, v) * v;
    }
    return d_out;
}

} // namespace gsplat