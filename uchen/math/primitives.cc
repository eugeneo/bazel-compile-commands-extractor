#include "uchen/math/primitives.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

#include "absl/log/check.h"  // IWYU pragma: keep
#include "absl/log/log.h"    // IWYU pragma: keep

#include "hwy/contrib/dot/dot-inl.h"
#include "hwy/contrib/math/math-inl.h"

namespace uchen::math {

namespace hn = ::hwy::HWY_NAMESPACE;
HWY_BEFORE_NAMESPACE();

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
