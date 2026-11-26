#include "veclite/common.hpp"

#include <cmath>

namespace veclite {

const char* metric_name(Metric m) {
  switch (m) {
    case Metric::L2: return "l2";
    case Metric::Cosine: return "cosine";
    case Metric::IP: return "ip";
  }
  return "?";
}

const char* quant_name(Quant q) {
  switch (q) {
    case Quant::None: return "none";
    case Quant::SQ8: return "sq8";
    case Quant::PQ: return "pq";
  }
  return "?";
}

bool parse_metric(const std::string& s, Metric& out) {
  if (s == "l2" || s == "L2" || s == "euclidean") { out = Metric::L2; return true; }
  if (s == "cosine" || s == "angular") { out = Metric::Cosine; return true; }
  if (s == "ip" || s == "dot" || s == "inner_product") { out = Metric::IP; return true; }
  return false;
}

bool parse_quant(const std::string& s, Quant& out) {
  if (s == "none" || s == "f32" || s == "float") { out = Quant::None; return true; }
  if (s == "sq8" || s == "int8") { out = Quant::SQ8; return true; }
  if (s == "pq") { out = Quant::PQ; return true; }
  return false;
}

float user_distance(Metric m, float internal) {
  if (m == Metric::L2) return std::sqrt(internal > 0.f ? internal : 0.f);
  return internal;
}

void normalize(float* x, size_t dim) {
  double s = 0;
  for (size_t i = 0; i < dim; ++i) s += double(x[i]) * x[i];
  if (s <= 0) return;
  const float inv = float(1.0 / std::sqrt(s));
  for (size_t i = 0; i < dim; ++i) x[i] *= inv;
}

}  // namespace veclite
