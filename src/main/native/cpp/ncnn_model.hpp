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

#ifndef NCNN_JNI_SRC_MAIN_NATIVE_CPP_NCNN_MODEL_HPP_
#define NCNN_JNI_SRC_MAIN_NATIVE_CPP_NCNN_MODEL_HPP_

#include <vector>

#include "ncnn_model_data.hpp"
#include "opencv2/core.hpp"

struct NcnnModelData;

// --- API Functions ---

// Creates and initializes the NCNN model
NcnnModelData* create_ncnn_model(const char* bin_path, const char* param_path,
                                 int inputSize);

// Runs inference on an image and fills the result vector
std::vector<DetectionResult> detect_ncnn_model(NcnnModelData* model_data,
                                               const cv::Mat& img,
                                               float nmsThreshold,
                                               float boxThreshold);

// Cleans up memory
int destroy_ncnn_model(NcnnModelData* model_data);

#endif  // NCNN_JNI_SRC_MAIN_NATIVE_CPP_NCNN_MODEL_HPP_
