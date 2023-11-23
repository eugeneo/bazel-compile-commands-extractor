#include <concepts>
#include <cstddef>
#include <functional>
#include <span>
#include <type_traits>
#include <utility>

#include <gtest/gtest.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"

#include "gmock/gmock.h"
#include "test/uchen_test_lib.h"
#include "uchen/extras.h"
#include "uchen/multiplication.h"
#include "uchen/tensor.h"

namespace uchen::testing {
namespace {

template <typename M, typename V>
concept Model = requires(M m) {
                  typename M::Output;
                  typename M::Input;
                  {
                    M::eval(std::declval<typename M::Input>(),
                            std::declval<std::span<V>>())
                    } -> std::convertible_to<typename M::Output>;
                  std::is_arithmetic_v<decltype(M::ParameterCount)>;
                };

template <typename S, size_t Dim>
class InputLayer {
 public:
  using Input = Tensor<S, Dim>;
  using Output = Tensor<S, Dim>;
  constexpr static size_t ParameterCount = 0;

  static Tensor<S, Dim> eval(const Tensor<S, Dim>& input,
                             std::span<S> parameters) {
    return std::move(input);
  }
};

template <typename V>
class SpanStore {
 public:
  constexpr SpanStore(std::span<V> data) : data_(data) {}

  constexpr V item(size_t index) const {
    DCHECK(index < data_.size());
    return data_[index];
  }

  auto begin(size_t index) const { return data_.begin() + index; }

  auto end(size_t index) const { return data_.end() + index; }

 private:
  std::span<V> data_;
};

template <typename V, size_t L, size_t ON>
class MultiplicationOp {
 public:
  template <typename I, typename Ps>
  MultiplicationOp(const I& input, const Ps& parameters)
      : input_(input), parameters_(parameters) {}

  V operator()(const Index<ON>& index) const {
    V output = parameters_[L * ON] + index[0];
    for (size_t i = 0; i < L; ++i) {
      output += input_[i] * parameters_[i + index[0] * L];
    }
    return output;
  }

 private:
  constexpr static size_t ParameterCount = (L + 1) * ON;

  Tensor<V, L> input_;
  std::span<V, ParameterCount> parameters_;
};

template <typename V, Model<V> M, size_t OutputNeurons = 1>
  requires(OutputNeurons > 0)
class Linear {
 public:
  using Input = typename M::Input;
  static constexpr size_t ParameterCount =
      (M::Output::Dimensions[0] + 1) * OutputNeurons;
  using Output = Tensor<V, OutputNeurons>;

  template <typename P>
  static Output eval(const Input& input, std::span<P> parameters) {
    std::span<P> span = parameters.template first<M::ParameterCount>();
    Output result;
    for (size_t i = 0; i < OutputNeurons; ++i) {
      result[i] = parameters[OutputNeurons * M::Output::Dimensions[0] + i];
      for (size_t j = 0; j < M::Output::Dimensions[0]; ++j) {
        result[i] += input[j] * span[j + i * M::Output::Dimensions[0]];
      }
    }
    return result;
  }
};

template <typename V, Model<V> M>
class Linear<V, M, 1> {
 public:
  using Input = typename M::Input;
  using Output = V;
  static constexpr size_t ParameterCount =
      M::ParameterCount + M::Output::Dimensions[0] + 1;

  template <typename P>
  static Output eval(const Input& input, std::span<P> parameters) {
    typename M::Output v = M::eval(input, parameters);
    V result = parameters[M::ParameterCount + M::Output::Dimensions[0]];
    for (size_t i = 0; i < M::Output::Dimensions[0]; ++i) {
      result += v[i] * parameters[M::ParameterCount + i];
    }
    return result;
  }
};

template <typename V, Model<V> M>
class Relu {
 public:
  using Input = typename M::Input;
  using Output = typename M::Output;
  static constexpr size_t ParameterCount = M::ParameterCount;

  template <typename P>
  static Output eval(const Input& input, std::span<P> parameters) {
    Output result = M::eval(input, parameters);
    for (auto& n : result) {
      if (n < 0) {
        n = 0;
      }
    }
    return result;
  }
};

TEST(ModelTest, LinearRegressionInference) {
  auto input = MakeTensor<int, 3>({2, 3, 4});
  std::array p = {1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11};
  std::span parameters(p.begin(), p.end());
  using m1 = Linear<int, InputLayer<int, 3>>;
  static_assert(m1::ParameterCount == 4);
  EXPECT_EQ(m1::eval(input, parameters), 4);
  using m2 = Linear<int, InputLayer<int, 3>, 2>;
  auto expected = MakeTensor<int, 2>({15, -25});
  EXPECT_THAT(m2::eval(input, std::span(parameters)), EqualsTensor(expected));
  using m3 = Linear<int, Relu<int, m2>>;
  EXPECT_EQ(m3::ParameterCount, 11);
  EXPECT_THAT(m3::eval(input, std::span(parameters)), 146);
}

TEST(ModelTest, Relu) {
  auto input = MakeTensor<int, 5>({1, -1, 0, -100, 200});
  using M = Relu<int, InputLayer<int, 5>>;
  EXPECT_THAT(M::eval(input, std::span<int>{}),
              EqualsTensor(MakeTensor<int, 5>({1, 0, 0, 0, 200})));
}

}  // namespace
}  // namespace uchen::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}