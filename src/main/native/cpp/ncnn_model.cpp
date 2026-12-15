/*
 * Copyright (C) Photon Vision.
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#include "ncnn_model.hpp"

#include "ncnn_model_data.hpp"

// todo: make configurable
#define TOP_K 300

// todo: read from param file?
#define INPUT_NAME "in0"
#define OUTPUT_NAME "out0"

#include <algorithm>

#include "net.h"
#include "opencv2/core.hpp"

struct NcnnModelData
{
    ncnn::Net net;
    int det_target_size{};
};

NcnnModelData* create_ncnn_model(const char* bin_path, const char* param_path,
                                 int inputSize)
{
    auto* model_data = new NcnnModelData();

    if (model_data->net.load_param(param_path) != 0)
    {
        delete model_data;
        return nullptr;
    }

    if (model_data->net.load_model(bin_path) != 0)
    {
        delete model_data;
        return nullptr;
    }

    model_data->det_target_size = inputSize;

    return model_data;
}

static inline void sort_top_k(std::vector<DetectionResult>& dets, const int k)
{
    std::partial_sort(
        dets.begin(), dets.begin() + std::min(static_cast<int>(dets.size()), k),
        dets.end(), [](const DetectionResult& a, const DetectionResult& b)
        {
            return a.prob > b.prob;
        });
}

static inline float calcIOU(const DetectionResult& a,
                            const DetectionResult& b)
{
    const int x1 = std::max(a.bbox.x1, b.bbox.x1);
    const int y1 = std::max(a.bbox.y1, b.bbox.y1);
    const int x2 = std::min(a.bbox.x2, b.bbox.x2);
    const int y2 = std::min(a.bbox.y2, b.bbox.y2);

    // No intersection case
    if (x2 <= x1 || y2 <= y1)
    {
        return 0.0f;
    }

    const auto intersectionArea = static_cast<float>((x2 - x1) * (y2 - y1));
    const auto area1 =
        static_cast<float>((a.bbox.x2 - a.bbox.x1) * (a.bbox.y2 - a.bbox.y1));
    const auto area2 =
        static_cast<float>((b.bbox.x2 - b.bbox.x1) * (b.bbox.y2 - b.bbox.y1));

    return intersectionArea / (area1 + area2 - intersectionArea);
}

static std::vector<DetectionResult> nms(std::vector<DetectionResult>& dets,
                                        float nmsThreshold, int top_k)
{
    std::vector<DetectionResult> result;

    result.reserve(top_k);

    std::vector<bool> suppress(top_k, false);

    for (int i = 0; i < top_k; i++)
    {
        if (suppress[i]) continue;

        const DetectionResult& a = dets[i];
        result.push_back(a);

        for (int j = i + 1; j < top_k; j++)
        {
            const DetectionResult& b = dets[j];
            if (suppress[j] || a.label != b.label) continue;
            if (calcIOU(a, b) > nmsThreshold)
            {
                suppress[j] = true;
            }
        }
    }

    return result;
}

static inline int clamp(float value, int lower, int upper)
{
    return std::max(lower, std::min(static_cast<int>(std::lround(value)), upper));
}

std::vector<DetectionResult> detect_ncnn_model(NcnnModelData* model_data,
                                               const cv::Mat& img,
                                               float nmsThreshold,
                                               float boxThreshold)
{
    std::vector<DetectionResult> result;
    result.reserve(TOP_K);

    ncnn::Extractor ex = model_data->net.create_extractor();

    ex.set_light_mode(true);

    constexpr float norm_vals[3] = {1 / 255.f, 1 / 255.f, 1 / 255.f};

    int model_target_size = model_data->det_target_size;

    if (img.empty() || img.cols != model_target_size ||
        img.rows != model_target_size)
    {
        throw std::runtime_error("Invalid NCNN input tensor");
    }

    ncnn::Mat in = ncnn::Mat::from_pixels(img.data, ncnn::Mat::PIXEL_BGR2RGB,
                                          model_target_size, model_target_size);
    in.substract_mean_normalize(0, norm_vals);

    if (ex.input(INPUT_NAME, in) != 0)
    {
        throw std::runtime_error("Failed to set NCNN input blob");
    }

    ncnn::Mat out;
    if (ex.extract(OUTPUT_NAME, out) != 0)
    {
        throw std::runtime_error("Failed to extract NCNN output blob");
    }

    if (out.empty() || out.h <= 0 || out.w <= 0)
    {
        throw std::runtime_error("Invalid NCNN output tensor");
    }

    const int num_boxes = out.w;
    const int num_classes = out.h - 4;

    const float* cx_vals = out.row(0);
    const float* cy_vals = out.row(1);
    const float* bw_vals = out.row(2);
    const float* bh_vals = out.row(3);

    for (int i = 0; i < num_boxes; i++)
    {
        int label = -1;
        float score = -FLT_MAX;

        for (int k = 0; k < num_classes; k++)
        {
            float s = out.row(4 + k)[i];
            if (s > score)
            {
                label = k;
                score = s;
            }
        }

        if (label == -1 || score < boxThreshold) continue;

        const float cx = cx_vals[i];
        const float cy = cy_vals[i];
        const float bw = bw_vals[i];
        const float bh = bh_vals[i];

        DetectionResult dr;
        dr.bbox.x1 = clamp(cx - bw / 2, 0, model_target_size);
        dr.bbox.y1 = clamp(cy - bh / 2, 0, model_target_size);
        dr.bbox.x2 = clamp(cx + bw / 2, 0, model_target_size);
        dr.bbox.y2 = clamp(cy + bh / 2, 0, model_target_size);

        dr.prob = score;
        dr.label = label;

        result.push_back(dr);
    }

    int top_k = std::min(static_cast<int>(result.size()), TOP_K);

    sort_top_k(result, top_k);

    std::vector<DetectionResult> nms_result = nms(result, nmsThreshold, top_k);

    return nms_result;
}

int destroy_ncnn_model(NcnnModelData* model_data)
{
    model_data->net.clear();

    delete model_data;

    return 0;
}
