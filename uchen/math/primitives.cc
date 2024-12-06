#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

#include "absl/log/check.h"  // IWYU pragma: keep
#include "absl/log/log.h"    // IWYU pragma: keep
#include "absl/strings/str_cat.h"

#include "hwy/contrib/dot/dot-inl.h"

HWY_BEFORE_NAMESPACE();  // at file scope

namespace uchen::math {

namespace hn = ::hwy::HWY_NAMESPACE;

namespace HWY_NAMESPACE {

namespace {
template <typename D, typename V>
std::string ToString(D d, V v) {
  std::string s;
  for (size_t i = 0; i < hn::Lanes(d); ++i) {
    if (i > 0) {
      s += ", ";
    }
    s += absl::StrCat(hn::ExtractLane(v, i));
  }
  return s;
}

void LoopBody(std::span<const float> a, std::span<const float> b,
              std::span<float> out) {
  using D = hn::ScalableTag<float>;
  constexpr D d;
  const size_t kLanes = hn::Lanes(d);
  using V = hn::VFromD<D>;
  const size_t outs = out.size();
  const size_t v_split = outs & ~static_cast<size_t>(kLanes - 1);
  std::array<V, d.MaxLanes()> ss;
  for (size_t i = 0; i < kLanes; ++i) {
    ss[i] = Set(d, b[i]);
  }
  uint32_t r = 0;
  for (; r < v_split; r += kLanes) {
    V result = hn::LoadU(d, &out[r]);
    std::span<const float> base = a.subspan(r);
    for (size_t i = 0; i < kLanes; ++i) {
      V aa = hn::LoadU(d, base.data());
      result = hn::MulAdd(aa, ss[i], result);
      base = base.subspan(outs);
    }
    hn::StoreU(result, d, &out[r]);
  }
  for (; r < outs; ++r) {
    const float* __restrict__ ap = &a[r];
    for (size_t i = 0; i < kLanes; ++i) {
      out[r] += *ap * b[i];
      ap += outs;
    }
  }
}

}  // namespace

void ColumnsByRow(std::span<const float> a, std::span<const float> b,
                  std::span<float> out) {
  DCHECK_EQ(a.size() % b.size(), 0u);
  DCHECK_EQ(out.size(), a.size() / b.size());
  using D = hn::ScalableTag<float>;
  using V = hn::VFromD<D>;
  constexpr D d;
  const size_t outs = out.size();
  const size_t kLanes = hn::Lanes(d);
  const size_t v_split = outs & ~static_cast<size_t>(kLanes - 1);
  const size_t h_split = b.size() & ~static_cast<size_t>(kLanes - 1);
  /*
    Matrix A is viewed as a vectors - A = {V1, V2, ..., Vn}
    Vector B is just scalars - B = {s1, s2, s3, s4}
    The result is out = sum(Ai * Bi) for i in 1..n

    This allows efficient memory loads and easy vectorization.

    Matrix is split into 4 regions:
    AAAABB
    AAAABB
    AAAABB
    AAAABB
    CCCCDD
    CCCCDD

    Region A has both height and width divisible by a number of SIMD lanes.
    this allows for maximum parallelism.
    Region C has width divisible by a number of SIMD lanes but height is not.
    this means that we can't read the columns efficiently.
    Region B has height divisible by a number of SIMD lanes but width is not.
    This decreases the parallelism but we can still read the columns
    efficiently. Region D has neither height nor width divisible by a number of
    SIMD lanes. It is processed without vectorizing. It's maximum size is (Lanes
    - 1)^2, 9 on AVX.
  */
  uint32_t c = 0;
  for (; c < h_split; c += kLanes) {
    LoopBody(a.subspan(c * outs), b.subspan(c), out);
  }
  for (; c < b.size(); ++c) {
    const float s = b[c];
    V sv = Set(d, s);
    auto base = a.subspan(c * outs, outs);
    for (uint32_t r = 0; r < v_split; r += kLanes) {
      hn::StoreU(hn::MulAdd(hn::LoadU(d, &base[r]), sv, hn::LoadU(d, &out[r])),
                 d, &out[r]);
    }
    for (uint32_t r = v_split; r < outs; ++r) {
      out[r] += base[r] * s;
    }
  }
}

// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace HWY_NAMESPACE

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
  HWY_NAMESPACE::ColumnsByRow(a, b, out);
}

}  // namespace uchen::math

HWY_AFTER_NAMESPACE();
