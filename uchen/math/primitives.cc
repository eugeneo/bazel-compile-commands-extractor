#include "uchen/math/primitives.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

#include "absl/log/check.h"  // IWYU pragma: keep
#include "absl/log/log.h"    // IWYU pragma: keep

#undef HWY_SHARED_DEFINE
#include "hwy/contrib/algo/transform-inl.h"
#include "hwy/contrib/dot/dot-inl.h"
#include "hwy/contrib/math/math-inl.h"
#include "hwy/highway.h"

namespace uchen::math {

namespace hn = ::hwy::HWY_NAMESPACE;
HWY_BEFORE_NAMESPACE();

namespace HWY_NAMESPACE {

namespace {

template <typename D>
hn::VFromD<D> Max(D d, const float* HWY_RESTRICT inp, size_t split,
                  size_t end) {
  using V = hn::VFromD<D>;
  V max = Set(d, -std::numeric_limits<float>::infinity());
  const float* HWY_RESTRICT r = inp;
  for (; r < inp + split; r += hn::Lanes(d)) {
    max = Max(max, LoadU(d, r));
  }
  float scalar = 0;
  for (; r < inp + end; ++r) {
    scalar = std::max(scalar, *r);
  }
  return Max(Set(d, scalar), SumOfLanes(d, max));
}

template <typename D>
hn::VFromD<D> Exp(D d, const float* HWY_RESTRICT inp, float* HWY_RESTRICT out,
                  hn::VFromD<D> max, size_t split, size_t end) {
  using V = hn::VFromD<D>;
  V accum = Zero(d);
  size_t r;
  for (r = 0; r < split; r += hn::Lanes(d)) {
    V exp = Exp(d, Sub(LoadU(d, inp + r), max));
    accum = Add(accum, exp);
    StoreU(exp, d, out + r);
  }
  float sum = 0;
  float scalar = GetLane(max);
  for (; r < end; ++r) {
    out[r] = std::exp(inp[r] - scalar);
    sum += out[r];
  }
  return Add(Set(d, sum), SumOfLanes(d, accum));
}

template <typename D>
void Div(D d, hn::VFromD<D> divisor, float* HWY_RESTRICT out, size_t split,
         size_t count) {
  size_t r;
  for (r = 0; r < split; r += hn::Lanes(d)) {
    StoreU(Div(LoadU(d, out + r), divisor), d, out + r);
  }
  float sum = GetLane(divisor);
  for (; r < count; ++r) {
    out[r] /= sum;
  }
}

}  // namespace

HWY_ATTR void ColumnsByRow(std::span<const float> a, std::span<const float> b,
                           std::span<float> out) {
  DCHECK_EQ(a.size() % b.size(), 0u);
  DCHECK_EQ(out.size(), a.size() / b.size());
  using D = hn::ScalableTag<float>;
  constexpr D d;
  using V = hn::VFromD<D>;
  std::fill(out.begin(), out.end(), 0.f);
  for (size_t i = 0; i < b.size(); ++i) {
    hn::Transform1(d, out.data(), out.size(), a.subspan(i * out.size()).data(),
                   [multiplier = Set(d, b[i])](D, V inout, V in) {
                     return hn::MulAdd(in, multiplier, inout);
                   });
  }
}

HWY_ATTR void CWSoftmax(std::span<const float> in, std::span<float> out,
                        uint32_t rows) {
  using D = hn::ScalableTag<float>;
  constexpr D d;
  using V = hn::VFromD<D>;
  const size_t end = rows & ~static_cast<size_t>(hn::Lanes(d) - 1);
  const float* inp = in.data();
  float* o = out.data();
  for (size_t c = 0; c < in.size(); c += rows) {
    V max = Max(d, inp, end, rows);
    V accum = Exp(d, inp, o, max, end, rows);
    Div(d, accum, o, end, rows);
    inp += rows;
    o += rows;
  }
}

HWY_ATTR void RWSoftmax(std::span<const float> in, std::span<float> out,
                        uint32_t cols) {
  using D = hn::ScalableTag<float>;
  constexpr D d;
  using V = hn::VFromD<D>;
  const size_t rows = in.size() / cols;
  size_t split = cols & ~static_cast<size_t>(hn::Lanes(d) - 1);
  size_t c = 0;
  for (; c < split; c += hn::Lanes(d)) {
    V max = Set(d, -std::numeric_limits<float>::infinity());
    const float* HWY_RESTRICT base = in.data() + c;
    for (size_t r = 0; r < rows; ++r) {
      max = Max(max, LoadU(d, base));
      base += cols;
    }
    base = in.data() + c;
    float* o = out.data() + c;
    V accum = Zero(d);
    for (size_t r = 0; r < rows; ++r) {
      V exp = Exp(d, Sub(LoadU(d, base), max));
      accum = Add(accum, exp);
      StoreU(exp, d, o);
      base += cols;
      o += cols;
    }
    base = in.data() + c;
    o = out.data() + c;
    for (size_t r = 0; r < rows; ++r) {
      StoreU(Div(LoadU(d, o), accum), d, o);
      base += cols;
      o += cols;
    }
  }
  std::array<float, hn::MaxLanes(d)> maxs;
  maxs.fill(-std::numeric_limits<float>::infinity());
  for (size_t r = 0; r < rows; ++r) {
    const float* HWY_RESTRICT base = in.data() + r * cols + split;
    for (size_t c = 0; c < cols - split; ++c) {
      maxs[c] = std::max(maxs[c], base[c]);
    }
  }
  std::array<float, hn::MaxLanes(d)> sums;
  sums.fill(0);
  for (size_t r = 0; r < rows; ++r) {
    const float* HWY_RESTRICT base = in.data() + r * cols + split;
    float* o = out.data() + r * cols + split;
    for (size_t c = 0; c < cols - split; ++c) {
      o[c] = std::exp(base[c] - maxs[c]);
      sums[c] += o[c];
    }
  }
  for (size_t r = 0; r < rows; ++r) {
    float* o = out.data() + r * cols + split;
    for (size_t c = 0; c < cols - split; ++c) {
      o[c] /= sums[c];
    }
  }
}

HWY_ATTR uint16_t GetLanes() { return hn::Lanes(hn::ScalableTag<float>{}); }

// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace HWY_NAMESPACE
HWY_AFTER_NAMESPACE();

float DotProduct(std::span<const float> a, std::span<const float> b) {
  CHECK_EQ(a.size(), b.size());
  if (a.size() < 4) {  // Too small for HWY
    float sum = 0;
    for (uint32_t i = 0; i < a.size(); ++i) {
      sum += a[i] * b[i];
    }
    return sum;
  }
  const hn::ScalableTag<float> d;
  return hn::Dot::Compute<hn::Dot::Assumptions::kAtLeastOneVector>(
      d, a.data(), b.data(), a.size());
}

void MatrixByVector(std::span<const float> a, std::span<const float> b,
                    std::span<float> out) {
  HWY_STATIC_DISPATCH(ColumnsByRow)(a, b, out);
}

void ColumnWiseSoftmax(std::span<const float> in, std::span<float> out,
                       uint32_t rows) {
  HWY_STATIC_DISPATCH(CWSoftmax)(in, out, rows);
}

void RowWiseSoftmax(std::span<const float> in, std::span<float> out,
                    uint32_t cols) {
  HWY_STATIC_DISPATCH(RWSoftmax)(in, out, cols);
}

uint16_t GetLanesForTest() { return HWY_STATIC_DISPATCH(GetLanes)(); }

}  // namespace uchen::math
