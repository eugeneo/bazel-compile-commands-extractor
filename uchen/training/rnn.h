#ifndef UCHEN_TRAINING_RNN_H
#define UCHEN_TRAINING_RNN_H

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <list>
#include <utility>

#include "uchen/layer_traits.h"
#include "uchen/model.h"
#include "uchen/parameters.h"
#include "uchen/rnn.h"
#include "uchen/training/parameter_gradients.h"
#include "uchen/training/training_pass.h"

namespace uchen::training {
namespace impl {

template <size_t C>
struct ReturnGradientsLossFn {
  using target_t = Vector<float, C>;

  Vector<float, C> Gradient(const auto& /* actual */,
                            const Vector<float, C>& grad) const {
    return grad;
  }

  Vector<float, C> Gradient(const auto& /* actual */,
                            Vector<float, C>&& grad) const {
    return std::move(grad);
  }

  double Loss(const auto& /*a*/, const auto& /*b*/) {
    return std::numeric_limits<double>::quiet_NaN();
  }
};

template <typename I, typename M, size_t HS>
constexpr size_t Params = LayerTraits<RnnLayer<I, M, HS>, I>::parameter_count;
}  // namespace impl

template <typename I, typename M, size_t HS, typename HH>
class RecordingRnnScratchArea final
    : public ::uchen::internal::RnnScratchArea<I, M, HS, HH> {
 private:
  using Base = ::uchen::internal::RnnScratchArea<I, M, HS, HH>;
  using MM_LOSS_FN = impl::ReturnGradientsLossFn<M::output_t::elements>;
  using HH_LOSS_FN = impl::ReturnGradientsLossFn<HH::output_t::elements>;

  class RunIterator {
   private:
    class Run {
     public:
      Run(training::TrainingPass<M, typename Base::mm_input_t, MM_LOSS_FN>* mm,
          training::TrainingPass<HH, typename M::output_t, HH_LOSS_FN>* hh)
          : mm_(mm), hh_(hh) {}

      auto MmGradients(
          const Vector<float, M::output_t::elements>& output_gradients) {
        return mm_->BackPass(output_gradients);
      }

      auto HhGradients(const Vector<float, HS>& output_gradients) {
        return hh_->BackPass(output_gradients);
      }

      bool has_hh() const { return hh_ != nullptr; }

     private:
      training::TrainingPass<M, typename Base::mm_input_t, MM_LOSS_FN>* mm_;
      training::TrainingPass<HH, typename M::output_t, HH_LOSS_FN>* hh_;
    };

   public:
    RunIterator(
        typename std::list<training::TrainingPass<M, typename Base::mm_input_t,
                                                  MM_LOSS_FN>>::reverse_iterator
            mm_iter,
        typename std::list<training::TrainingPass<
            HH, typename M::output_t, HH_LOSS_FN>>::reverse_iterator hh_iter,
        typename std::list<training::TrainingPass<HH, typename M::output_t,
                                                  HH_LOSS_FN>>::reverse_iterator
            hh_end_iter)
        : mm_iter_(mm_iter), hh_iter_(hh_iter), hh_end_iter_(hh_end_iter) {}

    Run operator*() {
      return Run(&(*mm_iter_),
                 hh_iter_ == hh_end_iter_ ? nullptr : &(*hh_iter_));
    }

    bool operator==(const RunIterator& other) const {
      return mm_iter_ == other.mm_iter_ && hh_iter_ == other.hh_iter_;
    }

    bool operator!=(const RunIterator& other) const {
      return !(other == *this);
    }

    RunIterator& operator++() {
      mm_iter_++;
      if (hh_iter_ != hh_end_iter_) {
        hh_iter_++;
      }
      return *this;
    }

   private:
    typename std::list<training::TrainingPass<
        M, typename Base::mm_input_t, MM_LOSS_FN>>::reverse_iterator mm_iter_;
    typename std::list<training::TrainingPass<
        HH, typename M::output_t, HH_LOSS_FN>>::reverse_iterator hh_iter_;
    typename std::list<training::TrainingPass<
        HH, typename M::output_t, HH_LOSS_FN>>::reverse_iterator hh_end_iter_;
  };

 public:
  Vector<typename Base::value_type, HS> hh_run(
      const typename M::output_t& input, const HH& model,
      const ModelParameters<HH>& parameters) override {
    hh_passes_.emplace_back(&model, input, parameters, HH_LOSS_FN{});
    return hh_passes_.back().result();
  }

  typename M::output_t mm_run(const typename Base::mm_input_t& input,
                              const M& model,
                              const ModelParameters<M>& parameters) override {
    mm_passes_.emplace_back(&model, input, parameters, MM_LOSS_FN{});
    return mm_passes_.back().result();
  }

  std::span<typename Base::value_type, HS + M::output_t::elements>
  get_input_store() override {
    input_stores_.emplace_back();
    return input_stores_.back();
  }

  size_t runs() const { return mm_passes_.size(); }

  RunIterator begin() {
    return RunIterator(mm_passes_.rbegin(), hh_passes_.rbegin(),
                       hh_passes_.rend());
  }

  RunIterator end() {
    return RunIterator(mm_passes_.rend(), hh_passes_.rend(), hh_passes_.rend());
  }

 private:
  using input_store_t = std::array<typename Base::mm_input_t::value_type,
                                   Base::mm_input_t::elements>;
  std::list<input_store_t> input_stores_;
  std::list<training::TrainingPass<M, typename Base::mm_input_t, MM_LOSS_FN>>
      mm_passes_;
  std::list<training::TrainingPass<HH, typename M::output_t, HH_LOSS_FN>>
      hh_passes_;
};

template <typename I, typename M, size_t HS,
          typename HH = typename RnnLayer<I, M, HS>::HH>
Vector<float, 1> ComputeGradients(
    const RnnLayer<I, M, HS>& /* layer */, const I& /* input */,
    Vector<float, M::output_t::elements> output_gradients,
    const Parameters<training::impl::Params<I, M, HS>>& /* parameters */,
    std::span<float, training::impl::Params<I, M, HS>> parameter_gradients,
    ::uchen::internal::RnnScratchArea<I, M, HS, HH>* area) {
  auto* run_record = static_cast<RecordingRnnScratchArea<I, M, HS, HH>*>(area);
  ParameterGradients<M> m_gradients;
  ParameterGradients<HH> hh_gradients;
  for (auto run : *run_record) {
    auto g1 = run.MmGradients(output_gradients);
    m_gradients += g1.parameter_gradients;
    if (run.has_hh()) {
      auto g2 = run.HhGradients(Vector<float, HS>(std::span<float, HS>(
          const_cast<float*>(g1.input_gradients.data().data()) +
              g1.input_gradients.size() - HS,
          HS)));
      output_gradients = std::move(g2.input_gradients);
      hh_gradients += g2.parameter_gradients;
    }
  }
  std::copy(m_gradients.begin(), m_gradients.end(),
            parameter_gradients.begin());
  std::copy(hh_gradients.begin(), hh_gradients.end(),
            parameter_gradients.begin() + m_gradients.size());
  return {0};  // Does not matter
}

template <typename I, typename M, size_t HS, typename NL>
struct ConcreteTypeForGradient<
    ::uchen::internal::RnnScratchArea<I, M, HS, NL>> {
  using type = RecordingRnnScratchArea<I, M, HS, NL>;
};

}  // namespace uchen::training

#endif  // UCHEN_TRAINING_RNN_H