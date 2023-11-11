#include "absl/functional/function_ref.h"

#include "uchen/tensor.h"

namespace uchen::extras {
namespace internal {
template <typename ValueType, size_t Dim, size_t... Dims>
class GeneratorStore {
 public:
  using Fn = absl::AnyInvocable<ValueType(const Index<Dim, Dims...>&)>;

  explicit GeneratorStore(Fn generator)
      : generator_(std::make_shared<Fn>(std::move(generator))) {}

  GeneratorStore(GeneratorStore& other) = default;
  GeneratorStore(GeneratorStore&& other) = default;

  ValueType item(size_t index) const {
    return (*generator_)(Index<Dim, Dims...>(index));
  }

  bool operator==(const GeneratorStore& other) const {
    return generator_.get() == other.generator_.get();
  }

 private:
  std::shared_ptr<Fn> generator_;
};

}  // namespace internal

template <typename T, size_t... Dims>
using Generated =
    ::uchen::internal::View<internal::GeneratorStore<T, Dims...>, Dims...>;

template <typename V, size_t... Dims>
Generated<V, Dims...> Generate(
    typename internal::GeneratorStore<V, Dims...>::Fn provider) {
  return ::uchen::internal::View<internal::GeneratorStore<V, Dims...>,
                                 Dims...>::MakeView(std::move(provider));
}
}  // namespace uchen::extras