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
#include "uchen/multiplication.h"
#include "uchen/tensor.h"

namespace uchen::testing {
namespace {

// template <typename T>
// concept is_not_void = !
// std::is_void_v<T>;

// template <typename L>
// concept Layer = requires { typename L::Input; };

// template <typename Input, Layer L>
// class Model {
//  public:
//   using Layer = L;
//   using Output = decltype(Layer::apply(std::declval<Input>()));

//   template <typename T>
//   auto operator()(T&& input) {
//     return Layer::apply(std::forward<T>(input));
//   }
// };

// template <typename Input, Layer InputLayer>
// using WithInput = Model<Input, InputLayer>;

// template <typename T>
//   requires std::is_arithmetic_v<T>
class Parameter {
 public:
  // using ValueType = T;

 private:
  // T value_;
};

template <typename M>
concept Model = requires(M m) {
                  typename M::Output;
                  typename M::Input;
                  {
                    M::eval(std::declval<typename M::Input>(),
                            std::declval<std::span<float, M::ParameterCount>>())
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
                             std::span<float, 0> parameters) {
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

template <Model M>
class Linear {
 public:
  using Input = typename M::Input;
  using Output = typename M::Output;

  template <typename P>
  static auto eval(
      const Input& input,
      std::span<P, M::ParameterCount + M::Output::Dimensions[0] + 1>
          parameters) {
    constexpr size_t model_parameter_count = M::ParameterCount;
    auto v = M::eval(input, parameters.template first<model_parameter_count>());
    return v * internal::View<SpanStore<P>, M::Output::Dimensions[0]>(
                   0, parameters.subspan(M::ParameterCount,
                                         M::Output::Dimensions[0])) +
           parameters[parameters.size() - 1];
  }
};

TEST(ModelTest, LinearRegressionInference) {
  auto input = MakeTensor<float, 3>({1.1, 2.2, 3.3});
  using model = Linear<InputLayer<float, 3>>;
  std::array<float, 4> parameters{1, 2, 3, 4};
  EXPECT_EQ(model::eval(input, std::span(parameters)), 19.4f);
  // Input layer - 3 floats
  // using Inp = WithInput<Tensor<float, 3>, Passthrough<Tensor<float, 3>>>;
  // static_assert(std::is_same_v<Inp::Output, Tensor<float, 3>>);
  // auto r = Inp()(input);
  // EXPECT_THAT(r, ::testing::ElementsAre(1.1, 2.2, 3.3));
  // // Linear
  // Linear<Inp> linear;
  // static_assert(std::is_same_v<Linear<Inp>::Output, float>);
  // // Init parameters

  // linear.SeedParameters(2, 3, 4);

  // Infer
}

}  // namespace
}  // namespace uchen::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}