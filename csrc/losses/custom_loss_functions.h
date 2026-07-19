/*
 * Custom loss functions (LibTorch) — declarations for torch_utils native losses.
 */

#ifndef TORCH_UTILS_LOSSES_CUSTOM_LOSS_FUNCTIONS_H
#define TORCH_UTILS_LOSSES_CUSTOM_LOSS_FUNCTIONS_H

#include <utility>

#include <torch/torch.h>

namespace torch_utils_loss_detail {

std::pair<torch::Tensor, torch::Tensor> squeeze_outputs_labels(
    torch::Tensor outputs, torch::Tensor labels);

torch::Tensor elementwise_product(
    const torch::Tensor& outputs, const torch::Tensor& labels);

torch::Tensor mse_base(
    const torch::Tensor& outputs, const torch::Tensor& labels);

torch::Tensor mae_base(
    const torch::Tensor& outputs, const torch::Tensor& labels);

torch::Tensor loss1_multiplier(const torch::Tensor& product, double alpha);

torch::Tensor apply_loss2(
    torch::Tensor base, const torch::Tensor& product, double beta);

torch::Tensor loss3_multiplier(const torch::Tensor& product, double gamma);

torch::Tensor mean_reduced(torch::Tensor loss);

using BaseLossFn = torch::Tensor (*)(const torch::Tensor&, const torch::Tensor&);

torch::Tensor forward_loss1(
    torch::Tensor outputs, torch::Tensor labels, double alpha, BaseLossFn base_fn);

torch::Tensor forward_loss2(
    torch::Tensor outputs, torch::Tensor labels, double beta, BaseLossFn base_fn);

torch::Tensor forward_loss3(
    torch::Tensor outputs, torch::Tensor labels, double gamma, BaseLossFn base_fn);

}  // namespace torch_utils_loss_detail

class AdjMSELoss1Impl : public torch::nn::Module {
public:
    double alpha;

    explicit AdjMSELoss1Impl(double alpha_val = 2.0);
    torch::Tensor forward(torch::Tensor outputs, torch::Tensor labels);
};

TORCH_MODULE(AdjMSELoss1);  // C++ holder; Python binds AdjMSELoss1Impl via shared_ptr.

class AdjMSELoss2Impl : public torch::nn::Module {
public:
    double beta;

    explicit AdjMSELoss2Impl(double beta_val = 2.5);
    torch::Tensor forward(torch::Tensor outputs, torch::Tensor labels);
};

TORCH_MODULE(AdjMSELoss2);  // C++ holder; Python binds AdjMSELoss2Impl via shared_ptr.

class AdjMSELoss3Impl : public torch::nn::Module {
public:
    double gamma;

    explicit AdjMSELoss3Impl(double gamma_val = 0.1);
    torch::Tensor forward(torch::Tensor outputs, torch::Tensor labels);
};

TORCH_MODULE(AdjMSELoss3);  // C++ holder; Python binds AdjMSELoss3Impl via shared_ptr.

class AdjMAELoss1Impl : public torch::nn::Module {
public:
    double alpha;

    explicit AdjMAELoss1Impl(double alpha_val = 2.0);
    torch::Tensor forward(torch::Tensor outputs, torch::Tensor labels);
};

TORCH_MODULE(AdjMAELoss1);  // C++ holder; Python binds AdjMAELoss1Impl via shared_ptr.

class AdjMAELoss2Impl : public torch::nn::Module {
public:
    double beta;

    explicit AdjMAELoss2Impl(double beta_val = 2.5);
    torch::Tensor forward(torch::Tensor outputs, torch::Tensor labels);
};

TORCH_MODULE(AdjMAELoss2);  // C++ holder; Python binds AdjMAELoss2Impl via shared_ptr.

class AdjMAELoss3Impl : public torch::nn::Module {
public:
    double gamma;

    explicit AdjMAELoss3Impl(double gamma_val = 0.1);
    torch::Tensor forward(torch::Tensor outputs, torch::Tensor labels);
};

TORCH_MODULE(AdjMAELoss3);  // C++ holder; Python binds AdjMAELoss3Impl via shared_ptr.

#endif  // TORCH_UTILS_LOSSES_CUSTOM_LOSS_FUNCTIONS_H
