#include <ATen/Dispatch.h>
#include <ATen/core/Tensor.h>
#include <ATen/cuda/Atomic.cuh>
#include <c10/cuda/CUDAStream.h>
#include <cooperative_groups.h>

#include "Common.h"
#include "Projection.h"
#include "Utils.cuh"

namespace gsplat {

namespace cg = cooperative_groups;

template <typename scalar_t>
__global__ void projection_ewa_3dgs_fused_fwd_kernel(
    const uint32_t B,
    const uint32_t C,
    const uint32_t N,
    const uint32_t L,
    const scalar_t *__restrict__ means,    // [B, N, 3]
    const scalar_t *__restrict__ covars,   // [B, N, 6] optional
    const scalar_t *__restrict__ quats,    // [B, N, 4] optional
    const scalar_t *__restrict__ scales,   // [B, N, 3] optional
    const scalar_t *__restrict__ opacities, // [B, N] optional
    const scalar_t *__restrict__ viewmats, // [B, C, 4, 4]
    const scalar_t *__restrict__ Ks,       // [B, C, 3, 3]
    const uint32_t image_width,
    const uint32_t image_height,
    const float eps2d,
    const float near_plane,
    const float far_plane,
    const float radius_clip,
    const CameraModelType camera_model,
    const scalar_t *__restrict__ cam_params, // [C, PARAMS_PER_CAMERA] optional (in case of plenoptic)
    // outputs
    int32_t *__restrict__ radii,         // [B, C, N, 2] or [B, C, N, L, 2] if plenoptic
    scalar_t *__restrict__ means2d,      // [B, C, N, 2] or [B, C, N, L, 2] if plenoptic
    scalar_t *__restrict__ depths,       // [B, C, N] or [B, C, N, L] if plenoptic
    scalar_t *__restrict__ conics,       // [B, C, N, 3] or [B, C, N, L, 3] if plenoptic
    scalar_t *__restrict__ compensations, // [B, C, N] optional or [B, C, N, L] if plenoptic
    scalar_t *__restrict__ microlens_centers // [B, C, N, 2] or [B, C, N, L, 2] if plenoptic
) {
    // parallelize over B * C * N * L
    uint32_t idx = cg::this_grid().thread_rank();
    if (idx >= B * C * N * L) {
        return;
    }
    // Decompose linear index into (bid, cid, gid, lid)
    const uint32_t bid = idx / (C * N * L);           // batch id
    const uint32_t cid = (idx / (N * L)) % C;         // camera id
    const uint32_t gid = (idx / L) % N;               // gaussian id
    const uint32_t lid = idx % L;                      // lens id

    // shift pointers to the current camera and gaussian
    means += bid * N * 3 + gid * 3;
    viewmats += bid * C * 16 + cid * 16;
    Ks += bid * C * 9 + cid * 9;

    // glm is column-major but input is row-major
    mat3 R = mat3(
        viewmats[0],
        viewmats[4],
        viewmats[8], // 1st column
        viewmats[1],
        viewmats[5],
        viewmats[9], // 2nd column
        viewmats[2],
        viewmats[6],
        viewmats[10] // 3rd column
    );
    vec3 t = vec3(viewmats[3], viewmats[7], viewmats[11]);

    // print camera position for debugging
    // if (bid == 0 && cid == 0 && gid == 0) {
    //     vec3 cam_pos = -glm::transpose(R) * t;
    //     printf("Camera position: (%f, %f, %f)\n", cam_pos.x, cam_pos.y, cam_pos.z);
    // }

    // transform Gaussian center to camera space
    vec3 mean_c;
    posW2C(R, t, glm::make_vec3(means), mean_c);
    if (mean_c.z < near_plane || mean_c.z > far_plane) {
        radii[idx * 2] = 0;
        radii[idx * 2 + 1] = 0;
        return;
    }

    // transform Gaussian covariance to camera space
    mat3 covar;
    if (covars != nullptr) {
        covars += bid * N * 6 + gid * 6;
        covar = mat3(
            covars[0],
            covars[1],
            covars[2], // 1st column
            covars[1],
            covars[3],
            covars[4], // 2nd column
            covars[2],
            covars[4],
            covars[5] // 3rd column
        );
    } else {
        // compute from quaternions and scales
        quats += bid * N * 4 + gid * 4;
        scales += bid * N * 3 + gid * 3;
        quat_scale_to_covar_preci(
            glm::make_vec4(quats), glm::make_vec3(scales), &covar, nullptr
        );
    }
    mat3 covar_c;
    covarW2C(R, covar, covar_c);

    // for testing, place the mean at the 3D space center
    // if(bid == 0 && cid == 0 && gid == 0){
    //     printf("Original mean3d=(%f, %f, %f)\n", mean_c.x, mean_c.y, mean_c.z);
    //     mean_c = vec3(0.0f, 0.0f, 0.5f);
    //     covar_c = mat3(0.01f);
    //     printf("Modified mean3d=(%f, %f, %f)\n", mean_c.x, mean_c.y, mean_c.z);
    // }
    


    // perspective projection
    mat2 covar2d;
    vec2 mean2d;

    switch (camera_model) {
    case CameraModelType::PINHOLE: // perspective projection
        persp_proj(
            mean_c,
            covar_c,
            Ks[0],
            Ks[4],
            Ks[2],
            Ks[5],
            image_width,
            image_height,
            covar2d,
            mean2d
        );
        // print mean2d and covar2d for debugging
            // if (bid == 0 && cid == 0 && gid == 0) {
            //     printf("mean2d: (%f, %f), covar2d: [[%f, %f], [%f, %f]]\n",
            //         mean2d.x, mean2d.y,
            //         covar2d[0][0], covar2d[0][1],
            //         covar2d[1][0], covar2d[1][1]
            //     );
            //     // multiply the size of the covariance by 100 for better visualization
            //     covar2d[0][0] *= 100.0f;
            //     covar2d[1][1] *= 100.0f; 

            // }
        break;
    case CameraModelType::ORTHO: // orthographic projection
        ortho_proj(
            mean_c,
            covar_c,
            Ks[0],
            Ks[4],
            Ks[2],
            Ks[5],
            image_width,
            image_height,
            covar2d,
            mean2d
        );
        break;
    case CameraModelType::FISHEYE: // fisheye projection
        fisheye_proj(
            mean_c,
            covar_c,
            Ks[0],
            Ks[4],
            Ks[2],
            Ks[5],
            image_width,
            image_height,
            covar2d,
            mean2d
        );
        break;
    case CameraModelType::PLENOPTIC: // plenoptic projection

        // load all parameters for plenoptic projection
        float mla_center_x = cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 0] : 0.0f;
        float mla_center_y = cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 1] : 0.0f;
        //float mla_rotation = cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 2] : 0.0f;
        float microlens_diameter = cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 3] : 0.0f;
        float pix = cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 4] : 0.0f;
        float F = cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 5] : 0.0f;
        float M = cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 6] : 0.0f;
        float s = cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 7] : 0.0f;
        float ox = cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 8] : 0.0f;
        float oy = cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 9] : 0.0f;

        float camera_width = cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 11] : 0.0f;
        float camera_height = cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 12] : 0.0f;

        // Read LENS_RAY and LENS_PER_GAUSSIAN from cam_params
        int lens_ray = cam_params != nullptr ? static_cast<int>(cam_params[cid * PARAMETERS_PER_CAMERA + 13]) : LENS_RAY;
        int lens_per_gaussian = cam_params != nullptr ? static_cast<int>(cam_params[cid * PARAMETERS_PER_CAMERA + 14]) : LENS_PER_GAUSSIAN;
        int MLA_grid_orientation = cam_params != nullptr ? static_cast<int>(cam_params[cid * PARAMETERS_PER_CAMERA + 15]) : 1; // default to horizontal (0: horizontal, 1: vertical)
        const float pitch = cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 16] : 0.0f; // default to no pitch


        // on projete la moyenne à travers la lentille principale
        vec3 P;
        plenoptic_proj_main_lens(
            mean_c,
            covar_c,
            // cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 11] : 0.0f, // camera width
            // cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 12] : 0.0f, // camera height
            image_width,
            image_height,
            pix,
            F,
            ox,
            oy,
            P
        );

        // print debug info
        // if (bid == 0 && cid == 0 && gid <= 5) {
        //     printf("gaussian %i : mean3d=(%f, %f, %f)\n", gid, mean_c.x, mean_c.y, mean_c.z);
        //     printf("gaussian %i Plenoptic proj main lens: mean2d=(%f, %f)\n", gid, P.x, P.y);
        // }

        vec2 center;  

        get_closest_microlens_centers(
            microlens_diameter,
            mla_center_x,
            mla_center_y,
            camera_width,
            camera_height,
            P,
            lens_ray,
            lens_per_gaussian,
            MLA_grid_orientation,
            lid,
            center
        );



        // print debug info
        // if (bid == 0 && cid == 0 && gid <= 5) {
        //     for (int i = 0; i < lens_per_gaussian; i++) {
        //         printf("Gaussian %i : Microlens center %d: (%f, %f)\n",gid, i, centers[i].x, centers[i].y);
        //     }
        // }

        // print projected mean with corresponding microlens center

        // if (bid == 0 && cid == 0 && gid <= 5) {
        //     for (int i = 0; i < lens_per_gaussian; i++) {
        //         printf("Gaussian %i projected at (%f, %f), microlens center %d at (%f, %f)\n",
        //             gid, P.x, P.y,
        //             i, centers[i].x, centers[i].y
        //         );
        //     }
        // }
        
        float cx_lens = center.x;
        float cy_lens = center.y;

        // Compute output index: use [N, L] order (gid * L + lid) instead of [L, N] order
        // This matches what Python expects and avoids transpose mismatches in gradient flow
        const uint32_t plen_out_idx = bid * C * N * L + cid * N * L + gid * L + lid;

        
        plenoptic_proj(
            mean_c,
            covar_c,
            // P,
            // cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 11] : 0.0f, // camera width
            // cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 12] : 0.0f, // camera height
            image_width,
            image_height,
            cx_lens,
            cy_lens,
            microlens_diameter,
            pix,
            F,
            M,
            s,
            ox,
            oy,
            covar2d,
            mean2d
        );

        

        // // print mean2d and covar2d for debugging
        // if (bid == 0 && cid == 0 && gid <= 5) {
        //     printf("Gaussian %i, microlens %d at (%f, %f): mean2d=(%f, %f), covar2d=[[%f, %f], [%f, %f]]\n",
        //         gid, lid, cx_lens, cy_lens,
        //         mean2d.x, mean2d.y,
        //         covar2d[0][0], covar2d[0][1],
        //         covar2d[1][0], covar2d[1][1]
        //     );
        // }
        
        // do the rest of the computation for this microlens and write to outputs
        // compute the inverse of the 2d covariance
        float compensation;
        float det = add_blur(eps2d, covar2d, compensation);
        if (det <= 0.f) {
            radii[plen_out_idx * 2] = 0;
            radii[plen_out_idx * 2 + 1] = 0;
            return;  
        }

        mat2 covar2d_inv = glm::inverse(covar2d);

        float extend = 3.33f;
        if (opacities != nullptr) {
            float opacity = opacities[bid * N + gid];
            if (compensations != nullptr) {
                // we assume compensation term will be applied later on.
                opacity *= compensation;
            }
            if (opacity < ALPHA_THRESHOLD) {
                radii[plen_out_idx * 2] = 0;
                radii[plen_out_idx * 2 + 1] = 0;
                return;  
            }
            // Compute opacity-aware bounding box.
            // https://arxiv.org/pdf/2402.00525 Section B.2
            extend = min(extend, sqrt(2.0f * __logf(opacity / ALPHA_THRESHOLD)));
        }

        // compute tight rectangular bounding box (non differentiable)
        // https://arxiv.org/pdf/2402.00525
        float radius_x = ceilf(extend * sqrtf(covar2d[0][0]));
        float radius_y = ceilf(extend * sqrtf(covar2d[1][1]));
        if (radius_x <= radius_clip && radius_y <= radius_clip) {
            radii[plen_out_idx * 2] = 0;
            radii[plen_out_idx * 2 + 1] = 0;
            return;  
        }
        

        // mask out gaussians outside the image region
        if (mean2d.x + radius_x <= 0 || mean2d.x - radius_x >= camera_width ||
            mean2d.y + radius_y <= 0 || mean2d.y - radius_y >= camera_height) {
            radii[plen_out_idx * 2] = 0;
            radii[plen_out_idx * 2 + 1] = 0;
            return;  
        }
        

        // float alpha = 1.0f;
        // float dist2 = (mean2d.x - cx_lens) * (mean2d.x - cx_lens) +
        //               (mean2d.y - cy_lens) * (mean2d.y - cy_lens);
        // float microlens_radius = cam_params[cid * PARAMETERS_PER_CAMERA + 3] * 0.5f;
        // if (dist2 > (microlens_radius * microlens_radius * alpha)) {
        //     radii[(gid + lid * N) * 2] = 0;
        //     radii[(gid + lid * N) * 2 + 1] = 0;
        //     return;  
        // }

        // remove gaussian to large (producing artifacts)
        // if (radius_x > microlens_radius*alpha || radius_y > microlens_radius*alpha) {
        //     radii[(gid + lid * N) * 2] = 0;
        //     radii[(gid + lid * N) * 2 + 1] = 0;
        //     return;  
        // }

        // if (bid == 0 && cid == 0 && gid == 0 && lid == 0){
        //     printf("parameters : mla_center=(%f, %f), microlens_diameter=%f, pix=%f, F=%f, M=%f, s=%f, ox=%f, oy=%f\n",
        //         mla_center_x, mla_center_y, microlens_diameter, pix, F, M, s, ox, oy);
        // }

        // if (bid == 0 && cid == 0 && gid <= 1) {
        //     printf("Centers Before compensation: Gaussian %i, microlens %d at (%f, %f): \n",
        //         gid, lid, cx_lens, cy_lens);
        // }
        
        if (pitch > 0.5f){
            // cx = (cx-tx)(F+M)/(F+M-s*F) + tx
            // cy = (cy-ty)(F+M)/(F+M-s*F) + ty
            // cx and cy are in pixels and (0,0) is the corner of the image
            // tx and ty are in meters and (0,0) is the center of the main lens
            // we must change cx and cy first and then change it back to righ pixels coordinates
            const float cx_mm = (cx_lens - camera_width/2.0f)*pix;
            const float cy_mm = (cy_lens - camera_height/2.0f)*pix;
            cx_lens = (cx_mm - ox) * (F + M + s) / (F + M) + ox;
            cy_lens = (cy_mm - oy) * (F + M + s) / (F + M) + oy;

            cx_lens = (cx_lens / pix) + camera_width/2.0f;
            cy_lens = (cy_lens / pix) + camera_height/2.0f;
        }

        // if (bid == 0 && cid == 0 && gid <= 1) {
        //     printf("Centers After compensation: Gaussian %i, microlens %d at (%f, %f): \n",
        //         gid, lid, cx_lens, cy_lens);
        // }

        

   

        // write to outputs (using [N, L] order)
        radii[plen_out_idx * 2] = (int32_t)radius_x;
        radii[plen_out_idx * 2 + 1] = (int32_t)radius_y;
        means2d[plen_out_idx * 2] = mean2d.x;
        means2d[plen_out_idx * 2 + 1] = mean2d.y;
        depths[plen_out_idx] = mean_c.z;
        conics[plen_out_idx * 3] = covar2d_inv[0][0];
        conics[plen_out_idx * 3 + 1] = covar2d_inv[0][1];
        conics[plen_out_idx * 3 + 2] = covar2d_inv[1][1];
        if (compensations != nullptr) {
            compensations[plen_out_idx] = compensation;
        }

        // store microlens center
        microlens_centers[plen_out_idx * 2] = cx_lens;
        microlens_centers[plen_out_idx * 2 + 1] = cy_lens;
        
        return;
    }

    

    float compensation;
    float det = add_blur(eps2d, covar2d, compensation);
    if (det <= 0.f) {
        radii[idx * 2] = 0;
        radii[idx * 2 + 1] = 0;
        return;
    }

    // compute the inverse of the 2d covariance
    mat2 covar2d_inv = glm::inverse(covar2d);

    float extend = 3.33f;
    if (opacities != nullptr) {
        float opacity = opacities[bid * N + gid];
        if (compensations != nullptr) {
            // we assume compensation term will be applied later on.
            opacity *= compensation;
        }
        if (opacity < ALPHA_THRESHOLD) {
            radii[idx * 2] = 0;
            radii[idx * 2 + 1] = 0;
            return;
        }
        // Compute opacity-aware bounding box.
        // https://arxiv.org/pdf/2402.00525 Section B.2
        extend = min(extend, sqrt(2.0f * __logf(opacity / ALPHA_THRESHOLD)));
    }

    // compute tight rectangular bounding box (non differentiable)
    // https://arxiv.org/pdf/2402.00525
    float radius_x = ceilf(extend * sqrtf(covar2d[0][0]));
    float radius_y = ceilf(extend * sqrtf(covar2d[1][1]));

    if (radius_x <= radius_clip && radius_y <= radius_clip) {
        radii[idx * 2] = 0;
        radii[idx * 2 + 1] = 0;
        return;
    }

    // mask out gaussians outside the image region
    if (mean2d.x + radius_x <= 0 || mean2d.x - radius_x >= image_width ||
        mean2d.y + radius_y <= 0 || mean2d.y - radius_y >= image_height) {
        radii[idx * 2] = 0;
        radii[idx * 2 + 1] = 0;
        return;
    }

    // write to outputs
    radii[idx * 2] = (int32_t)radius_x;
    radii[idx * 2 + 1] = (int32_t)radius_y;
    means2d[idx * 2] = mean2d.x;
    means2d[idx * 2 + 1] = mean2d.y;
    depths[idx] = mean_c.z;
    conics[idx * 3] = covar2d_inv[0][0];
    conics[idx * 3 + 1] = covar2d_inv[0][1];
    conics[idx * 3 + 2] = covar2d_inv[1][1];
    if (compensations != nullptr) {
        compensations[idx] = compensation;
    }
}

void launch_projection_ewa_3dgs_fused_fwd_kernel(
    // inputs
    const at::Tensor means,                // [..., N, 3]
    const at::optional<at::Tensor> covars, // [..., N, 6] optional
    const at::optional<at::Tensor> quats,  // [..., N, 4] optional
    const at::optional<at::Tensor> scales, // [..., N, 3] optional
    const at::optional<at::Tensor> opacities, // [..., N] optional
    const at::Tensor viewmats,             // [..., C, 4, 4]
    const at::Tensor Ks,                   // [..., C, 3, 3]
    const uint32_t image_width,
    const uint32_t image_height,
    const float eps2d,
    const float near_plane,
    const float far_plane,
    const float radius_clip,
    const CameraModelType camera_model,
    const at::optional<at::Tensor> cam_params,
    // outputs
    at::Tensor radii,                      // [..., C, N, 2]
    at::Tensor means2d,                    // [..., C, N, 2]
    at::Tensor depths,                     // [..., C, N]
    at::Tensor conics,                     // [..., C, N, 3]
    at::optional<at::Tensor> compensations, // [..., C, N] optional
    at::Tensor microlens_centers           // [..., C, N, 2]
    

) {

    int L = 1;
    if (camera_model == CameraModelType::PLENOPTIC && cam_params.has_value()){
        float lens_per_gaussian_float = cam_params.value().select(-2, 0).select(-1, 14).item<float>();
        L = static_cast<int>(lens_per_gaussian_float);
    }

    uint32_t N = means.size(-2);    // number of gaussians
    uint32_t C = viewmats.size(-3); // number of cameras
    uint32_t B = means.numel() / (N * 3);    // number of batches

    // printf("Launching projection_ewa_3dgs_fused_fwd_kernel with B=%d, C=%d, N=%d, L=%d\n", B, C, N, L);

    int64_t n_elements = B * C * N * L;
    dim3 threads(256);
    dim3 grid((n_elements + threads.x - 1) / threads.x);
    int64_t shmem_size = 0; // No shared memory used in this kernel

    if (n_elements == 0) {
        // skip the kernel launch if there are no elements
        return;
    }

    
    

    AT_DISPATCH_FLOATING_TYPES(
        means.scalar_type(),
        "projection_ewa_3dgs_fused_fwd_kernel",
        [&]() {
            projection_ewa_3dgs_fused_fwd_kernel<scalar_t>
                <<<grid,
                   threads,
                   shmem_size,
                   at::cuda::getCurrentCUDAStream()>>>(
                    B,
                    C,
                    N,
                    L,
                    means.data_ptr<scalar_t>(),
                    covars.has_value() ? covars.value().data_ptr<scalar_t>()
                                       : nullptr,
                    quats.has_value() ? quats.value().data_ptr<scalar_t>()
                                      : nullptr,
                    scales.has_value() ? scales.value().data_ptr<scalar_t>()
                                       : nullptr,
                    opacities.has_value() ? opacities.value().data_ptr<scalar_t>()
                                         : nullptr,
                    viewmats.data_ptr<scalar_t>(),
                    Ks.data_ptr<scalar_t>(),
                    image_width,
                    image_height,
                    eps2d,
                    near_plane,
                    far_plane,
                    radius_clip,
                    camera_model,
                    cam_params.has_value()
                        ? cam_params.value().data_ptr<scalar_t>()
                        : nullptr,
                    radii.data_ptr<int32_t>(),
                    means2d.data_ptr<scalar_t>(),
                    depths.data_ptr<scalar_t>(),
                    conics.data_ptr<scalar_t>(),
                    compensations.has_value()
                        ? compensations.value().data_ptr<scalar_t>()
                        : nullptr,
                    microlens_centers.data_ptr<scalar_t>()
                );
        }
    );
}

template <typename scalar_t>
__global__ void projection_ewa_3dgs_fused_bwd_kernel(
    // fwd inputs
    const uint32_t B,
    const uint32_t C,
    const uint32_t N,
    const uint32_t L,
    const scalar_t *__restrict__ means,    // [B, N, 3]
    const scalar_t *__restrict__ covars,   // [B, N, 6] optional
    const scalar_t *__restrict__ quats,    // [B, N, 4] optional
    const scalar_t *__restrict__ scales,   // [B, N, 3] optional
    const scalar_t *__restrict__ viewmats, // [B, C, 4, 4]
    const scalar_t *__restrict__ Ks,       // [B, C, 3, 3]
    const uint32_t image_width,
    const uint32_t image_height,
    const float eps2d,
    const CameraModelType camera_model,
    const scalar_t *__restrict__ cam_params, // [C, PARAMS_PER_CAMERA] optional (in case of plenoptic)
    // fwd outputs
    const int32_t *__restrict__ radii,          // [B, C, N, 2]
    const scalar_t *__restrict__ conics,        // [B, C, N, 3]
    const scalar_t *__restrict__ compensations, // [B, C, N] optional
    // grad outputs
    const scalar_t *__restrict__ v_means2d,       // [B, C, N, 2]
    const scalar_t *__restrict__ v_depths,        // [B, C, N]
    const scalar_t *__restrict__ v_conics,        // [B, C, N, 3]
    const scalar_t *__restrict__ v_compensations, // [B, C, N] optional
    // grad inputs
    scalar_t *__restrict__ v_means,   // [B, N, 3]
    scalar_t *__restrict__ v_covars,  // [B, N, 6] optional
    scalar_t *__restrict__ v_quats,   // [B, N, 4] optional
    scalar_t *__restrict__ v_scales,  // [B, N, 3] optional
    scalar_t *__restrict__ v_viewmats // [B, C, 4, 4] optional
) {
    // parallelize over B * C * N * L.
    uint32_t idx = cg::this_grid().thread_rank();
    if (idx >= B * C * N * L) {
        return;
    }
    // Decompose linear index into (bid, cid, gid, lid)
    const uint32_t bid = idx / (C * N * L);           // batch id
    const uint32_t cid = (idx / (N * L)) % C;         // camera id
    const uint32_t gid = (idx / L) % N;               // gaussian id
    const uint32_t lid = idx % L;                      // layer id (microlens)

    // Compute the output index - for plenoptic, matches the forward kernel indexing
    // Forward kernel for plenoptic now writes in [N, L] order: (gid * L + lid)
    // For other camera models: uses idx directly (L=1, so gid * L + lid = gid = idx within slice)
    const uint32_t out_idx = (camera_model == CameraModelType::PLENOPTIC) 
        ? (bid * C * N * L + cid * N * L + gid * L + lid)
        : idx;

    // Check radii using the correct output index
    if (radii[out_idx * 2] <= 0 || radii[out_idx * 2 + 1] <= 0) {
        return;
    }

    // shift pointers to the current camera and gaussian
    means += bid * N * 3 + gid * 3;
    viewmats += bid * C * 16 + cid * 16;
    Ks += bid * C * 9 + cid * 9;

    conics += out_idx * 3;

    v_means2d += out_idx * 2;
    v_depths += out_idx;
    v_conics += out_idx * 3;

    // vjp: compute the inverse of the 2d covariance
    mat2 covar2d_inv = mat2(conics[0], conics[1], conics[1], conics[2]);
    mat2 v_covar2d_inv =
        mat2(v_conics[0], v_conics[1] * .5f, v_conics[1] * .5f, v_conics[2]);
    mat2 v_covar2d(0.f);
    inverse_vjp(covar2d_inv, v_covar2d_inv, v_covar2d);

    if (v_compensations != nullptr) {
        // vjp: compensation term
        const float compensation = compensations[out_idx];
        const float v_compensation = v_compensations[out_idx];
        add_blur_vjp(
            eps2d, covar2d_inv, compensation, v_compensation, v_covar2d
        );
    }

    // transform Gaussian to camera space
    mat3 R = mat3(
        viewmats[0],
        viewmats[4],
        viewmats[8], // 1st column
        viewmats[1],
        viewmats[5],
        viewmats[9], // 2nd column
        viewmats[2],
        viewmats[6],
        viewmats[10] // 3rd column
    );
    vec3 t = vec3(viewmats[3], viewmats[7], viewmats[11]);

    mat3 covar;
    vec4 quat;
    vec3 scale;
    if (covars != nullptr) {
        covars += bid * N * 6 + gid * 6;
        covar = mat3(
            covars[0],
            covars[1],
            covars[2], // 1st column
            covars[1],
            covars[3],
            covars[4], // 2nd column
            covars[2],
            covars[4],
            covars[5] // 3rd column
        );
    } else {
        // compute from quaternions and scales
        quat = glm::make_vec4(quats + bid * N * 4 + gid * 4);
        scale = glm::make_vec3(scales + bid * N * 3 + gid * 3);
        quat_scale_to_covar_preci(quat, scale, &covar, nullptr);
    }
    vec3 mean_c;
    posW2C(R, t, glm::make_vec3(means), mean_c);
    mat3 covar_c;
    covarW2C(R, covar, covar_c);

    // vjp: perspective projection
    float fx = Ks[0], cx = Ks[2], fy = Ks[4], cy = Ks[5];
    mat3 v_covar_c(0.f);
    vec3 v_mean_c(0.f);

    switch (camera_model) {
    case CameraModelType::PINHOLE: // perspective projection
        persp_proj_vjp(
            mean_c,
            covar_c,
            fx,
            fy,
            cx,
            cy,
            image_width,
            image_height,
            v_covar2d,
            glm::make_vec2(v_means2d),
            v_mean_c,
            v_covar_c
        );
        break;
    case CameraModelType::ORTHO: // orthographic projection
        ortho_proj_vjp(
            mean_c,
            covar_c,
            fx,
            fy,
            cx,
            cy,
            image_width,
            image_height,
            v_covar2d,
            glm::make_vec2(v_means2d),
            v_mean_c,
            v_covar_c
        );
        break;
    case CameraModelType::FISHEYE: // fisheye projection
        fisheye_proj_vjp(
            mean_c,
            covar_c,
            fx,
            fy,
            cx,
            cy,
            image_width,
            image_height,
            v_covar2d,
            glm::make_vec2(v_means2d),
            v_mean_c,
            v_covar_c
        );
        break;
    case CameraModelType::PLENOPTIC: // plenoptic projection
        {
            // on projete la moyenne à travers la lentille principale
            vec3 P;
            plenoptic_proj_main_lens(
                mean_c,
                covar_c,
                // cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 11] : 0.0f, // camera width
                // cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 12] : 0.0f, // camera height
                image_width,
                image_height,
                cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 4] : 0.0f, // pix 
                cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 5] : 0.0f, // F
                cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 8] : 0.0f, // ox
                cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 9] : 0.0f, // oy
                P
            );

            int lens_ray = cam_params != nullptr ? static_cast<int>(cam_params[cid * PARAMETERS_PER_CAMERA + 13]) : LENS_RAY;
            int lens_per_gaussian = cam_params != nullptr ? static_cast<int>(cam_params[cid * PARAMETERS_PER_CAMERA + 14]) : LENS_PER_GAUSSIAN;
            int MLA_grid_orientation = cam_params != nullptr ? static_cast<int>(cam_params[cid * PARAMETERS_PER_CAMERA + 15]) : 0; // default to horizontal (0: horizontal, 1: vertical)
            
            vec2 centers;  
            
            get_closest_microlens_centers(
                cam_params[cid * PARAMETERS_PER_CAMERA + 3], // Diameter
                cam_params[cid * PARAMETERS_PER_CAMERA + 0], // cx
                cam_params[cid * PARAMETERS_PER_CAMERA + 1], // cy
                cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 11] : 0.0f, // camera width
                cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 12] : 0.0f, // camera height
                P,
                lens_ray,
                lens_per_gaussian,
                MLA_grid_orientation,
                lid,
                centers
            );

            float cx_lens = centers.x;
            float cy_lens = centers.y;

            plenoptic_proj_vjp(
                mean_c,
                covar_c,
                // P,
                // cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 11] : 0.0f, // camera width
                // cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 12] : 0.0f, // camera height
                image_width,
                image_height,
                cx_lens,
                cy_lens,    
                cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 3] : 0.0f, // Diameter
                cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 4] : 0.0f, // pix
                cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 5] : 0.0f, // F
                cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 6] : 0.0f, // M
                cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 7] : 0.0f, // s
                cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 8] : 0.0f, // ox
                cam_params != nullptr ? cam_params[cid * PARAMETERS_PER_CAMERA + 9] : 0.0f, // oy
                v_covar2d,
                glm::make_vec2(v_means2d),
                v_mean_c,
                v_covar_c
            );
        }
        break;
    }

    // add contribution from v_depths
    v_mean_c.z += v_depths[0];

    // vjp: transform Gaussian covariance to camera space
    vec3 v_mean(0.f);
    mat3 v_covar(0.f);
    mat3 v_R(0.f);
    vec3 v_t(0.f);
    posW2C_VJP(R, t, glm::make_vec3(means), v_mean_c, v_R, v_t, v_mean);
    covarW2C_VJP(R, covar, v_covar_c, v_R, v_covar);

    // #if __CUDA_ARCH__ >= 700
    // write out results with warp-level reduction
    auto warp = cg::tiled_partition<32>(cg::this_thread_block());
    auto warp_group_g = cg::labeled_partition(warp, gid);
    if (v_means != nullptr) {
        warpSum(v_mean, warp_group_g);
        if (warp_group_g.thread_rank() == 0) {
            v_means += bid * N * 3 + gid * 3;
#pragma unroll
            for (uint32_t i = 0; i < 3; i++) {
                gpuAtomicAdd(v_means + i, v_mean[i]);
            }
        }
    }
    if (v_covars != nullptr) {
        // Output gradients w.r.t. the covariance matrix
        warpSum(v_covar, warp_group_g);
        if (warp_group_g.thread_rank() == 0) {
            v_covars += bid * N * 6 + gid * 6;
            gpuAtomicAdd(v_covars, v_covar[0][0]);
            gpuAtomicAdd(v_covars + 1, v_covar[0][1] + v_covar[1][0]);
            gpuAtomicAdd(v_covars + 2, v_covar[0][2] + v_covar[2][0]);
            gpuAtomicAdd(v_covars + 3, v_covar[1][1]);
            gpuAtomicAdd(v_covars + 4, v_covar[1][2] + v_covar[2][1]);
            gpuAtomicAdd(v_covars + 5, v_covar[2][2]);
        }
    } else {
        // Directly output gradients w.r.t. the quaternion and scale
        mat3 rotmat = quat_to_rotmat(quat);
        vec4 v_quat(0.f);
        vec3 v_scale(0.f);
        quat_scale_to_covar_vjp(quat, scale, rotmat, v_covar, v_quat, v_scale);
        warpSum(v_quat, warp_group_g);
        warpSum(v_scale, warp_group_g);
        if (warp_group_g.thread_rank() == 0) {
            v_quats += bid * N * 4 + gid * 4;
            v_scales += bid * N * 3 + gid * 3;
            gpuAtomicAdd(v_quats, v_quat[0]);
            gpuAtomicAdd(v_quats + 1, v_quat[1]);
            gpuAtomicAdd(v_quats + 2, v_quat[2]);
            gpuAtomicAdd(v_quats + 3, v_quat[3]);
            gpuAtomicAdd(v_scales, v_scale[0]);
            gpuAtomicAdd(v_scales + 1, v_scale[1]);
            gpuAtomicAdd(v_scales + 2, v_scale[2]);
        }
    }
    if (v_viewmats != nullptr) {
        auto warp_group_c = cg::labeled_partition(warp, cid);
        warpSum(v_R, warp_group_c);
        warpSum(v_t, warp_group_c);
        if (warp_group_c.thread_rank() == 0) {
            v_viewmats += bid * C * 16 + cid * 16;
#pragma unroll
            for (uint32_t i = 0; i < 3; i++) { // rows
#pragma unroll
                for (uint32_t j = 0; j < 3; j++) { // cols
                    gpuAtomicAdd(v_viewmats + i * 4 + j, v_R[j][i]);
                }
                gpuAtomicAdd(v_viewmats + i * 4 + 3, v_t[i]);
            }
        }
    }
}

void launch_projection_ewa_3dgs_fused_bwd_kernel(
    // inputs
    // fwd inputs
    const at::Tensor means,                // [..., N, 3]
    const at::optional<at::Tensor> covars, // [..., N, 6] optional
    const at::optional<at::Tensor> quats,  // [..., N, 4] optional
    const at::optional<at::Tensor> scales, // [..., N, 3] optional
    const at::Tensor viewmats,             // [..., C, 4, 4]
    const at::Tensor Ks,                   // [..., C, 3, 3]
    const uint32_t image_width,
    const uint32_t image_height,
    const float eps2d,
    const CameraModelType camera_model,
    const at::optional<at::Tensor> cam_params,
    // fwd outputs
    const at::Tensor radii,                       // [..., C, N, 2]
    const at::Tensor conics,                      // [..., C, N, 3]
    const at::optional<at::Tensor> compensations, // [..., C, N] optional
    // grad outputs
    const at::Tensor v_means2d,                     // [..., C, N, 2]
    const at::Tensor v_depths,                      // [..., C, N]
    const at::Tensor v_conics,                      // [..., C, N, 3]
    const at::optional<at::Tensor> v_compensations, // [..., C, N] optional
    const bool viewmats_requires_grad,
    // outputs
    at::Tensor v_means,   // [..., N, 3]
    at::Tensor v_covars,  // [..., N, 3, 3]
    at::Tensor v_quats,   // [..., N, 4]
    at::Tensor v_scales,  // [..., N, 3]
    at::Tensor v_viewmats // [..., C, 4, 4]
) {
    int L = 1;
    if (camera_model == CameraModelType::PLENOPTIC && cam_params.has_value()){
        float lens_per_gaussian_float = cam_params.value().select(-2, 0).select(-1, 14).item<float>();
        L = static_cast<int>(lens_per_gaussian_float);
    }

    uint32_t N = means.size(-2);    // number of gaussians
    uint32_t C = viewmats.size(-3); // number of cameras
    uint32_t B = means.numel() / (N * 3); // number of batches

    int64_t n_elements = B * C * N * L;
    dim3 threads(256);
    dim3 grid((n_elements + threads.x - 1) / threads.x);
    int64_t shmem_size = 0; // No shared memory used in this kernel

    if (n_elements == 0) {
        // skip the kernel launch if there are no elements
        return;
    }

    AT_DISPATCH_FLOATING_TYPES(
        means.scalar_type(),
        "projection_ewa_3dgs_fused_bwd_kernel",
        [&]() {
            projection_ewa_3dgs_fused_bwd_kernel<scalar_t>
                <<<grid,
                   threads,
                   shmem_size,
                   at::cuda::getCurrentCUDAStream()>>>(
                    B, 
                    C,
                    N,
                    L,
                    means.data_ptr<scalar_t>(),
                    covars.has_value() ? covars.value().data_ptr<scalar_t>()
                                       : nullptr,
                    covars.has_value() ? nullptr
                                       : quats.value().data_ptr<scalar_t>(),
                    covars.has_value() ? nullptr
                                       : scales.value().data_ptr<scalar_t>(),
                    viewmats.data_ptr<scalar_t>(),
                    Ks.data_ptr<scalar_t>(),
                    image_width,
                    image_height,
                    eps2d,
                    camera_model,
                    cam_params.has_value()
                        ? cam_params.value().data_ptr<scalar_t>()
                        : nullptr,
                    radii.data_ptr<int32_t>(),
                    conics.data_ptr<scalar_t>(),
                    compensations.has_value()
                        ? compensations.value().data_ptr<scalar_t>()
                        : nullptr,
                    v_means2d.data_ptr<scalar_t>(),
                    v_depths.data_ptr<scalar_t>(),
                    v_conics.data_ptr<scalar_t>(),
                    v_compensations.has_value()
                        ? v_compensations.value().data_ptr<scalar_t>()
                        : nullptr,
                    v_means.data_ptr<scalar_t>(),
                    covars.has_value() ? v_covars.data_ptr<scalar_t>()
                                       : nullptr,
                    covars.has_value() ? nullptr : v_quats.data_ptr<scalar_t>(),
                    covars.has_value() ? nullptr
                                       : v_scales.data_ptr<scalar_t>(),
                    viewmats_requires_grad ? v_viewmats.data_ptr<scalar_t>()
                                           : nullptr
                );
        }
    );
}

} // namespace gsplat
