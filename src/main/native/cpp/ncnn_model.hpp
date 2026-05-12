#include <vector>

#include "ncnn_model_data.hpp"
#include "opencv2/core/core.hpp"
#include "opencv2/imgproc/imgproc.hpp"

#ifndef NCNN_MODEL_HPP
#define NCNN_MODEL_HPP

struct NcnnModelData;

// --- API Functions ---

// Creates and initializes the NCNN model
NcnnModelData* create_ncnn_model(const char* bin_path, const char* param_path);

// Runs inference on an image and fills the result vector
std::vector<DetectionResult> detect_ncnn_model(NcnnModelData* model_data,
                                               const cv::Mat& img,
                                               float nmsThreshold,
                                               float boxThreshold);

// Cleans up memory
int destroy_ncnn_model(NcnnModelData* model_data);

#endif  // NCNN_MODEL_HPP
