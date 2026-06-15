#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "stb_image.h"

namespace preprocess {

inline constexpr float kImagenetMean[3] = {0.485f, 0.456f, 0.406f};
inline constexpr float kImagenetStd[3] = {0.229f, 0.224f, 0.225f};
inline constexpr int kInputSize = 224;

inline float clamp(float value, float lo, float hi) {
    return std::max(lo, std::min(value, hi));
}

inline std::vector<float> bilinear_resize(const uint8_t* src, int src_w, int src_h, int channels,
                                          int dst_w, int dst_h) {
    std::vector<float> dst(static_cast<size_t>(dst_w) * dst_h * channels);

    const float x_ratio = static_cast<float>(src_w - 1) / static_cast<float>(dst_w - 1);
    const float y_ratio = static_cast<float>(src_h - 1) / static_cast<float>(dst_h - 1);

    for (int y = 0; y < dst_h; ++y) {
        const float src_y = y * y_ratio;
        const int y0 = static_cast<int>(std::floor(src_y));
        const int y1 = std::min(y0 + 1, src_h - 1);
        const float y_lerp = src_y - static_cast<float>(y0);

        for (int x = 0; x < dst_w; ++x) {
            const float src_x = x * x_ratio;
            const int x0 = static_cast<int>(std::floor(src_x));
            const int x1 = std::min(x0 + 1, src_w - 1);
            const float x_lerp = src_x - static_cast<float>(x0);

            for (int c = 0; c < channels; ++c) {
                const float p00 = static_cast<float>(src[(y0 * src_w + x0) * channels + c]);
                const float p10 = static_cast<float>(src[(y0 * src_w + x1) * channels + c]);
                const float p01 = static_cast<float>(src[(y1 * src_w + x0) * channels + c]);
                const float p11 = static_cast<float>(src[(y1 * src_w + x1) * channels + c]);

                const float top = p00 + (p10 - p00) * x_lerp;
                const float bottom = p01 + (p11 - p01) * x_lerp;
                const float value = top + (bottom - top) * y_lerp;

                dst[(y * dst_w + x) * channels + c] = value / 255.0f;
            }
        }
    }

    return dst;
}

inline std::vector<float> decode_and_preprocess(const uint8_t* image_bytes, int image_size) {
    int width = 0;
    int height = 0;
    int channels = 0;

    stbi_uc* decoded =
        stbi_load_from_memory(image_bytes, image_size, &width, &height, &channels, 3);
    if (!decoded) {
        throw std::runtime_error(std::string("Failed to decode image: ") + stbi_failure_reason());
    }

    const std::vector<float> resized =
        bilinear_resize(decoded, width, height, 3, kInputSize, kInputSize);
    stbi_image_free(decoded);

    // Convert HWC float [0,1] to CHW normalized tensor.
    std::vector<float> tensor(static_cast<size_t>(3) * kInputSize * kInputSize);
    for (int c = 0; c < 3; ++c) {
        for (int y = 0; y < kInputSize; ++y) {
            for (int x = 0; x < kInputSize; ++x) {
                const float pixel = resized[(y * kInputSize + x) * 3 + c];
                tensor[c * kInputSize * kInputSize + y * kInputSize + x] =
                    (pixel - kImagenetMean[c]) / kImagenetStd[c];
            }
        }
    }

    return tensor;
}

}  // namespace preprocess
