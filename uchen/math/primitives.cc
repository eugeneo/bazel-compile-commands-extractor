#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

#include "absl/log/check.h"  // IWYU pragma: keep
#include "absl/log/log.h"    // IWYU pragma: keep

#include "hwy/contrib/dot/dot-inl.h"

namespace uchen::math {

namespace hn = ::hwy::HWY_NAMESPACE;

namespace HWY_NAMESPACE {

namespace {

template <typename D>
class Multiplication {
 public:
  using V = hn::VFromD<D>;
  static constexpr size_t kMaxLanes = hn::MaxLanes(D());

  Multiplication(D d, std::span<float> out)
      : d_(d),
        out_(out),
        outs_(out.size()),
        v_split_(out.size() & ~static_cast<size_t>(kLanes - 1)) {}

  void LoopBody(std::span<const float> a, std::span<const float> b,
                size_t h_split) {
    std::array<V, kMaxLanes> ss;
    for (size_t c = 0; c < h_split; c += kLanes) {
      for (size_t i = 0; i < kLanes; ++i) {
        ss[i] = Set(d_, b.subspan(c)[i]);
      }
      uint32_t r = 0;
      for (; r < v_split_; r += kLanes) {
        V result = hn::LoadU(d_, &out_[r]);
        std::span<const float> base = a.subspan(c * outs_).subspan(r);
        for (size_t i = 0; i < kLanes; ++i) {
          V aa = hn::LoadU(d_, base.data());
          result = hn::MulAdd(aa, ss[i], result);
          base = base.subspan(outs_);
        }
        hn::StoreU(result, d_, &out_[r]);
      }
    }
  }

  void Loop2Body(std::span<const float> a, std::span<const float> b,
                 size_t h_split) {
    auto offsets = BuildOffsetsArray();
    for (size_t c = 0; c < h_split; c += kLanes) {
      V bb = hn::LoadU(d_, b.subspan(c).data());
      for (size_t r = v_split_; r < outs_; ++r) {
        V aa = hn::GatherOffset(d_, &a.subspan(c * outs_)[r], offsets);
        aa = hn::Mul(aa, bb);
        out_[r] += hn::GetLane(hn::SumOfLanes(d_, aa));
      }
    }
  }

  void operator()(std::span<const float> a, std::span<const float> b) {
    const size_t h_split = b.size() & ~static_cast<size_t>(kLanes - 1);
    LoopBody(a, b, h_split);
    if (v_split_ < outs_) {
      Loop2Body(a, b, h_split);
    }
  }

 private:
  hn::VFromD<hn::RebindToSigned<D>> BuildOffsetsArray() {
    HWY_ALIGN std::array<int32_t, kMaxLanes> offsets;
    // In theory, 2^23 should be enough for everyone... If this gets hit in
    // reality will need to provide an alternative implementation. But realy,
    // just align the matrix to the SIMD width then.
    CHECK_LE(static_cast<long>(outs_ * kMaxLanes * sizeof(float)),
             static_cast<long>(std::numeric_limits<int32_t>::max()));
    for (size_t i = 0; i < kLanes; ++i) {
      offsets[i] = i * outs_ * sizeof(float);
    }
    return Load(hn::RebindToSigned<D>(), offsets.data());
  }

  D d_;
  const size_t kLanes = hn::Lanes(d_);
  std::span<float> out_;
  const size_t outs_;
  const size_t v_split_;
};

}  // namespace

HWY_ATTR void ColumnsByRow(std::span<const float> a, std::span<const float> b,
                           std::span<float> out) {
  DCHECK_EQ(a.size() % b.size(), 0u);
  DCHECK_EQ(out.size(), a.size() / b.size());
  using D = hn::ScalableTag<float>;
  constexpr D d;
  using V = hn::VFromD<D>;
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
  Multiplication m(d, out);
  m(a, b);
  for (size_t c = h_split; c < b.size(); ++c) {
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

HWY_ATTR uint16_t GetLanes() { return hn::Lanes(hn::ScalableTag<float>{}); }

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
  // HWY_NAMESPACE::ColumnsByRow(a, b, out);
  HWY_STATIC_DISPATCH(ColumnsByRow)(a, b, out);
}

uint16_t GetLanesForTest() { return HWY_STATIC_DISPATCH(GetLanes()); }

}  // namespace uchen::math
