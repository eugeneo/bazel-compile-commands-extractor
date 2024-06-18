#ifndef UCHEN_STATIC_UTILS_H_
#define UCHEN_STATIC_UTILS_H_

#include <stddef.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <tuple>
#include <type_traits>
#include <utility>
#include <valarray>
#include <variant>
#include <vector>

#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/strings/str_format.h"

#include "uchen/layer_traits.h"
#include "uchen/memory.h"
#include "uchen/parameters.h"
#include "uchen/utils.h"
#include "uchen/vector.h"

namespace uchen {

template <typename Model, typename Input>
struct Context {
 private:
  template <size_t I>
  struct LayerFn {
    using type = absl::AnyInvocable<
        typename Model::template Traits<I>::scratch_space_t*()>;
  };

  template <size_t... Ls>
  static auto Init(std::index_sequence<Ls...> indexes) {
    return std::tuple<typename LayerFn<Ls>::type...>();
  }

 public:
  decltype(Init(std::make_index_sequence<Model::kLayers>())) LayerMemory;
};

namespace internal {

template <typename M, typename I>
class ContextForInfer {
 public:
  Context<M, I> GetContext() {
    return {.LayerMemory = MakeVtable(std::make_index_sequence<M::kLayers>())};
  }

 private:
  template <size_t Ind>
  auto GetterForLayer() {
    static_assert(Ind < M::kLayers, "Index out of range");
    using S = typename M::template Traits<Ind>::scratch_space_t;
    return absl::AnyInvocable<S*()>([ctx = this]() mutable {
      S* ptr = nullptr;
      if constexpr ((Ind & 1) == 0) {
        ptr = std::get_if<Ind / 2>(&ctx->evens_);
        if (ptr == nullptr) {
          ctx->evens_.template emplace<Ind / 2>();
          ptr = &std::get<Ind / 2>(ctx->evens_);
        }
      } else {
        ptr = std::get_if<Ind / 2>(&ctx->odds_);
        if (ptr == nullptr) {
          ctx->odds_.template emplace<Ind / 2>();
          ptr = &std::get<Ind / 2>(ctx->odds_);
        }
      }
      return ptr;
    });
  }

  template <size_t... L>
  auto MakeVtable(std::index_sequence<L...> seq) {
    return std::make_tuple(GetterForLayer<L>()...);
  }

  struct Areas {
    template <size_t... Ls>
    static auto InitTuple(std::index_sequence<Ls...> /* seq */) {
      return std::tuple<typename M::template Traits<Ls>::scratch_space_t...>();
    }

    using type_t = decltype(InitTuple(std::make_index_sequence<M::kLayers>()));
  };

  struct Odds {
    template <size_t... Is>
    static auto InitVariant(std::index_sequence<Is...> /* seq */) {
      if constexpr (sizeof...(Is) == 0) {
        return std::variant<int>();
      } else {
        return std::variant<
            typename M::template Traits<1 + Is * 2>::scratch_space_t...>();
      }
    }

    using type_t =
        decltype(InitVariant(std::make_index_sequence<M::kLayers / 2>()));
  };

  struct Evens {
    template <size_t... Is>
    static auto InitVariant(std::index_sequence<Is...> /* seq */) {
      if constexpr (sizeof...(Is) == 0) {
        return std::variant<int>();
      } else {
        return std::variant<
            typename M::template Traits<Is * 2>::scratch_space_t...>();
      }
    }

    using type_t =
        decltype(InitVariant(std::make_index_sequence<(M::kLayers + 1) / 2>()));
  };

  typename Evens::type_t evens_;
  typename Odds::type_t odds_;
};

template <typename SA>
class InferenceLayerContext final : public memory::LayerContext<SA> {
 public:
  explicit InferenceLayerContext(SA* area) : area_(area) {}
  SA* GetScratchArea() override { return area_; }

 private:
  SA* area_;
};

}  // namespace internal

namespace concepts {

template <typename M>
concept InputLayer = requires(M m) {
                       typename M::input_t;
                       typename M::output_t;
                     };

}  // namespace concepts

template <typename L, typename I, size_t P>
typename LayerTraits<L, typename L::input_t>::output_t InvokeLayer(
    const L* layer, const I& input, const Parameters<P>& parameters,
    typename memory::LayerContext<typename LayerTraits<L, I>::scratch_space_t>&
        context) {
  using Context = std::remove_reference_t<decltype(context)>;
  if constexpr (std::is_invocable_v<L, const typename L::input_t&, Context*>) {
    return (*layer)(input, &context);
  } else if constexpr (std::is_invocable_v<L, const typename L::input_t&,
                                           const Parameters<P>&, Context*>) {
    return (*layer)(input, parameters, &context);
  } else if constexpr (std::is_invocable_v<L, const typename L::input_t&,
                                           const Parameters<P>&>) {
    return (*layer)(input, parameters);
  } else {
    return (*layer)(input);
  }
}

template <typename... Ls>
class Layer {
 public:
 public:
  constexpr explicit Layer() : descriptors_(Ls()...) {}

  constexpr explicit Layer(
      const typename std::tuple_element_t<0, std::tuple<Ls...>>& layer)
      : descriptors_({layer}) {}

  constexpr explicit Layer(const std::tuple<Ls...>& layers)
      : descriptors_(layers) {}

  template <typename... Ls2>
  constexpr auto operator|(Layer<Ls2...> layers) const {
    return Layer<Ls..., Ls2...>(std::tuple_cat(descriptors_, layers.layers()));
  }

  constexpr const std::tuple<Ls...>& layers() const { return descriptors_; }

 private:
  std::tuple<Ls...> descriptors_;
};

template <typename... Ls>
class Model;

template <typename... Ls>
constexpr Model<Ls...> MakeModel(const std::tuple<Ls...>& layers) {
  return Model<Ls...>(layers);
}

template <typename Model, size_t LI>
  requires(LI < Model::kLayers)
struct LayerInput {
  using type =
      typename LayerTraits<typename Model::template L<LI - 1>,
                           typename LayerInput<Model, LI - 1>::type>::output_t;
};

template <typename Model>
struct LayerInput<Model, 0> {
  using type = typename Model::input_t;
};

inline float Emancipate(float f) { return f; }

template <typename... Ls>
class Model {
 public:
  using layers_t = std::tuple<Ls...>;
  template <size_t I>
  using L = std::tuple_element_t<I, layers_t>;
  constexpr static size_t kLayers = sizeof...(Ls);
  using input_t = typename L<0>::input_t;
  template <size_t LI>
  using Traits = LayerTraits<L<LI>, typename LayerInput<Model, LI>::type>;
  using output_t = typename Model::template Traits<sizeof...(Ls) - 1>::output_t;

  template <size_t LI>
  constexpr static size_t LayerParameters = Traits<LI>::parameter_count;

  constexpr explicit Model() = default;

  constexpr explicit Model(std::tuple<Ls...> layers)
      : layers_(std::move(layers)) {}

  template <size_t Ind = 0>
  static constexpr size_t all_parameters_count() {
    constexpr size_t count = LayerParameters<Ind>;
    if constexpr (Ind == sizeof...(Ls) - 1) {
      return count;
    } else {
      return count + all_parameters_count<Ind + 1>();
    }
  }

  auto operator()(const typename Model::input_t& input,
                  const ModelParameters<Model>& parameters) const {
    internal::ContextForInfer<Model, std::remove_cvref_t<decltype(input)>>
        context_for_infer;
    Context ctx = context_for_infer.GetContext();
    auto r = operator()(input, parameters, ctx);
    return Emancipate(std::move(r));
  }

  auto operator()(const typename Model::input_t& input,
                  const ModelParameters<Model>& parameters,
                  Context<Model, input_t>& context) const {
    return infer_layer<0>(input, parameters, context);
  }

  template <typename L, typename... Ls2>
  constexpr auto operator|(const Layer<L, Ls2...>& layers) const {
    return std::apply(
        [this](const L& layer, const Ls2&... layers) {
          auto new_layer = std::make_tuple(layer.stack(*this));
          if constexpr (sizeof...(Ls2) == 0) {
            return MakeModel(std::tuple_cat(layers_, std::move(new_layer)));
          } else {
            return MakeModel(std::tuple_cat(layers_, std::move(new_layer))) |
                   Layer<Ls2...>(std::make_tuple(layers...));
          }
        },
        layers.layers());
  }

  constexpr const std::tuple<Ls...>& layers() const { return layers_; }

  template <size_t Ind>
  constexpr auto& layer() const {
    return std::get<Ind>(layers_);
  }

 private:
  template <size_t Ind>
  auto infer_layer(const typename L<Ind>::input_t& input,
                   const ModelParameters<Model>& parameters,
                   auto& context) const {
    internal::InferenceLayerContext layer_context(
        std::get<Ind>(context.LayerMemory)());
    auto intermediate =
        InvokeLayer(&std::get<Ind>(layers_), input,
                    parameters.template layer_parameters<Ind>(), layer_context);
    if constexpr (Ind < sizeof...(Ls) - 1) {
      return infer_layer<Ind + 1>(std::move(intermediate), parameters, context);
    } else {
      return intermediate;
    }
  }

  std::tuple<Ls...> layers_;
};

}  // namespace uchen

#endif  // UCHEN_STATIC_UTILS_H_