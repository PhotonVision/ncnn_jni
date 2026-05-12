#ifndef NCNN_MODEL_DATA_HPP
#define NCNN_MODEL_DATA_HPP

struct BoundingBox {
  int x1;
  int y1;
  int x2;
  int y2;
};

struct DetectionResult {
  BoundingBox bbox;
  int label;
  float prob;
};

#endif  // NCNN_MODEL_DATA_HPP
