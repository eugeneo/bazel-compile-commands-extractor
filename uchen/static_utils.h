#ifndef UCHEN_STATIC_UTILS_H_
#define UCHEN_STATIC_UTILS_H_

#include <stddef.h>

#include <tuple>
#include <type_traits>
#include <utility>
#include <valarray>

#include "absl/log/check.h"

namespace uchen {
namespace utils {

template <size_t Ind, typename L, typename... Ls>
  requires(Ind <= sizeof...(Ls) && Ind >= 0)
struct Extract {
  using type = std::tuple_element_t<Ind, std::tuple<L, Ls...>>;
};

template <typename L, typename L2, typename... Ls>
struct Combine {
  using type = typename Combine<typename Combine<L, L2>::type, Ls...>::type;
};

template <typename L, typename L2>
struct Combine<L, L2> {
  using type = typename L2::template with_t<L>;
};

}  // namespace utils

namespace v2 {

using Parameters = std::valarray<float>;
namespace concepts {
template <typename M>

concept InputLayer =
    requires(M /* m */) {
      typename M::input_t;
      typename M::output_t;
      { M::parameter_count } -> std::convertible_to<size_t>;
      {
        M::Fn(std::declval<typename M::input_t>(), std::declval<Parameters>())
        } -> std::convertible_to<typename M::output_t>;
    };
}

template <typename L, typename... Ls>
class Layer {
 public:
  template <typename... Ls2>
  auto operator|(Layer<Ls2...> model) const {
    return Layer<L, Ls..., Ls2...>();
  }
};

template <concepts::InputLayer L, typename... Ls>
class Model {
 public:
  using input_layer_t = L;
  constexpr static size_t kLayers = 1 + sizeof...(Ls);

  auto operator()(typename L::input_t&& input,
                  const Parameters& parameters) const {
    DCHECK_EQ(parameters.size(), all_parameters_count());
    auto result = L::Fn(std::forward<typename L::input_t>(input),
                        parameters[std::slice(0, L::parameter_count, 1)]);
    if constexpr (sizeof...(Ls) > 0) {
      return get<1>(*this)(
          std::move(result),
          parameters[std::slice(L::parameter_count,
                                all_parameters_count() - L::parameter_count,
                                1)]);
    }
    return result;
  }

  template <typename... Ls2>
  auto operator|(Layer<Ls2...> model) const {
    return Model<L, Ls..., Ls2...>();
  }

  constexpr size_t all_parameters_count() const {
    if constexpr (sizeof...(Ls) == 0) {
      return L::parameter_count;
    } else {
      return L::parameter_count + get<1>(*this).all_parameters_count();
    }
  }
};

template <size_t Ind, concepts::InputLayer L0, typename L1, typename... Ls>
  requires(Ind <= (sizeof...(Ls) + 1) && Ind >= 0)
auto get(uchen::v2::Model<L0, L1, Ls...> model) {
  if constexpr (Ind == 0) {
    return model;
  } else if constexpr (sizeof...(Ls) == 0) {
    return get<Ind - 1>(Model<typename L1::template stack_t<L0>>());
  } else {
    return get<Ind - 1>(Model<typename L1::template stack_t<L0>, Ls...>());
  }
}

template <size_t Ind, concepts::InputLayer L0>
  requires(Ind == 0)
auto get(uchen::v2::Model<L0> model) {
  return model;
};

}  // namespace v2

}  // namespace uchen

#endif  // UCHEN_STATIC_UTILS_H_