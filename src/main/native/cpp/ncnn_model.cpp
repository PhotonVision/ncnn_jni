
#include "ncnn_model.hpp"

#include "ncnn_model_data.hpp"

// todo: make configurable
#define TARGET_SIZE 320
#define TOP_K 300

// todo: read from param file?
#define INPUT_NAME "in0"
#define OUTPUT_NAME "out0"

#include <stdexcept>

#include "net.h"
#include "opencv2/core/core.hpp"
#include "opencv2/imgproc/imgproc.hpp"

struct NcnnModelData {
  ncnn::Net net;
  int det_target_size;
};

NcnnModelData* create_ncnn_model(const char* bin_path, const char* param_path) {
  NcnnModelData* model_data = new NcnnModelData();

  if (model_data->net.load_param(param_path) != 0) {
    throw std::runtime_error("create_ncnn_model: failed to load param file");
    delete model_data;
    return nullptr;
  }

  if (model_data->net.load_model(bin_path) != 0) {
    throw std::runtime_error("create_ncnn_model: failed to load bin file");
    delete model_data;
    return nullptr;
  }

  model_data->det_target_size = TARGET_SIZE;

  return model_data;
}

static inline void sort_top_k(std::vector<DetectionResult>& dets, int k) {
  std::partial_sort(dets.begin(), dets.begin() + std::min((int)dets.size(), k),
                    dets.end(),
                    [](const DetectionResult& a, const DetectionResult& b) {
                      return a.prob > b.prob;
                    });
}

static inline float calcIOU(const DetectionResult& a,
                            const DetectionResult& b) {
  const int x1 = std::max(a.bbox.x1, b.bbox.x1);
  const int y1 = std::max(a.bbox.y1, b.bbox.y1);
  const int x2 = std::min(a.bbox.x2, b.bbox.x2);
  const int y2 = std::min(a.bbox.y2, b.bbox.y2);

  // No intersection case
  if (x2 <= x1 || y2 <= y1) {
    return 0.0f;
  }

  const float intersectionArea = static_cast<float>((x2 - x1) * (y2 - y1));
  const float area1 =
      static_cast<float>((a.bbox.x2 - a.bbox.x1) * (a.bbox.y2 - a.bbox.y1));
  const float area2 =
      static_cast<float>((b.bbox.x2 - b.bbox.x1) * (b.bbox.y2 - b.bbox.y1));

  return intersectionArea / (area1 + area2 - intersectionArea);
}

static std::vector<DetectionResult> nms(std::vector<DetectionResult>& dets,
                                        float nmsThreshold, int top_k) {
  std::vector<DetectionResult> result;

  result.reserve(dets.size() / 10);

  std::vector<bool> suppress(dets.size(), false);

  for (int i = 0; i < top_k; i++) {
    if (suppress[i]) continue;

    const DetectionResult& a = dets[i];
    result.push_back(a);

    for (int j = i + 1; j < top_k; j++) {
      const DetectionResult& b = dets[j];
      if (suppress[j] || a.label != b.label) continue;
      if (calcIOU(a, b) > nmsThreshold) {
        suppress[j] = true;
      }
    }
  }

  return result;
}

std::vector<DetectionResult> detect_ncnn_model(NcnnModelData* model_data,
                                               const cv::Mat& img,
                                               float nmsThreshold,
                                               float boxThreshold) {
  std::vector<DetectionResult> result;

  ncnn::Extractor ex = model_data->net.create_extractor();

  constexpr float norm_vals[3] = {1 / 255.f, 1 / 255.f, 1 / 255.f};

  ncnn::Mat in = ncnn::Mat::from_pixels(img.data, ncnn::Mat::PIXEL_BGR2RGB,
                                        img.cols, img.rows);
  in.substract_mean_normalize(0, norm_vals);


  if (in.h != model_data->det_target_size || in.w != model_data->det_target_size) {
    throw std::runtime_error("Invalid NCNN input tensor");
  }

  if (ex.input(INPUT_NAME, in) != 0) {
    throw std::runtime_error("Failed to set NCNN input blob");
  }

  ncnn::Mat out;
  if (ex.extract(OUTPUT_NAME, out) != 0) {
    throw std::runtime_error("Failed to extract NCNN output blob");
  }

  if (out.empty() || out.h <= 0 || out.w <= 0) {
    throw std::runtime_error("Invalid NCNN output tensor");
  }

  const int num_boxes = out.w;
  const int num_classes = out.h - 4;

  const float* cx_vals = out.row(0);
  const float* cy_vals = out.row(1);
  const float* bw_vals = out.row(2);
  const float* bh_vals = out.row(3);

  for (int i = 0; i < num_boxes; i++) {
    const float cx = cx_vals[i];
    const float cy = cy_vals[i];
    const float bw = bw_vals[i];
    const float bh = bh_vals[i];

    DetectionResult dr;
    dr.bbox.x1 = cx - bw / 2;
    dr.bbox.y1 = cy - bh / 2;
    dr.bbox.x2 = cx + bw / 2;
    dr.bbox.y2 = cy + bh / 2;

    int label = -1;
    float score = -FLT_MAX;

    for (int k = 0; k < num_classes; k++) {
      float s = out.row(4 + k)[i];
      if (s > score) {
        label = k;
        score = s;
      }
    }

    if (label == -1 || score < boxThreshold) continue;

    dr.prob = score;
    dr.label = label;

    result.push_back(dr);
  }

  int top_k = std::min(static_cast<int>(result.size()), TOP_K);

  sort_top_k(result, top_k);

  std::vector<DetectionResult> nms_result = nms(result, nmsThreshold, top_k);

  return nms_result;
}

int destroy_ncnn_model(NcnnModelData* model_data) {
  model_data->net.clear();

  delete model_data;

  return 0;
}
