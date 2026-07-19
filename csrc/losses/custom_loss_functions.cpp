/*
 * Custom loss functions — LibTorch implementations.
 * Based on SSRN 3973086 / JDE65 reference; LibTorch port.
 */

#include "custom_loss_functions.h"

namespace torch_utils_loss_detail {

std::pair<torch::Tensor, torch::Tensor> squeeze_outputs_labels(
    torch::Tensor outputs, torch::Tensor labels) {
    outputs = outputs.squeeze();
    labels = labels.squeeze();
    return {outputs, labels};
}

torch::Tensor elementwise_product(
    const torch::Tensor& outputs, const torch::Tensor& labels) {
    return torch::mul(outputs, labels);
}

torch::Tensor mse_base(
    const torch::Tensor& outputs, const torch::Tensor& labels) {
    return torch::pow(outputs - labels, 2);
}

torch::Tensor mae_base(
    const torch::Tensor& outputs, const torch::Tensor& labels) {
    return torch::abs(outputs - labels);
}

torch::Tensor loss1_multiplier(const torch::Tensor& product, double alpha) {
    torch::Tensor adj = product;
    adj = torch::where(adj > 0,
                      torch::full_like(adj, 1.0 / alpha),
                      torch::full_like(adj, alpha));
    return adj;
}

torch::Tensor apply_loss2(
    torch::Tensor base, const torch::Tensor& product, double beta) {
    torch::Tensor adj_loss = beta - (beta - 0.5) /
                             (1.0 + torch::exp(10000.0 * product));
    return beta * base / (1.0 + adj_loss);
}

torch::Tensor loss3_multiplier(const torch::Tensor& product, double gamma) {
    torch::Tensor adj = product;
    adj = torch::where(adj > 0,
                      torch::full_like(adj, gamma),
                      torch::full_like(adj, 1.0 + gamma));
    return adj;
}

torch::Tensor mean_reduced(torch::Tensor loss) {
    return torch::mean(loss);
}

torch::Tensor forward_loss1(
    torch::Tensor outputs, torch::Tensor labels, double alpha, BaseLossFn base_fn) {
    std::tie(outputs, labels) = squeeze_outputs_labels(outputs, labels);
    torch::Tensor loss = base_fn(outputs, labels);
    torch::Tensor product = elementwise_product(outputs, labels);
    loss = loss * loss1_multiplier(product, alpha);
    return mean_reduced(loss);
}

torch::Tensor forward_loss2(
    torch::Tensor outputs, torch::Tensor labels, double beta, BaseLossFn base_fn) {
    std::tie(outputs, labels) = squeeze_outputs_labels(outputs, labels);
    torch::Tensor loss = base_fn(outputs, labels);
    torch::Tensor product = elementwise_product(outputs, labels);
    loss = apply_loss2(loss, product, beta);
    return mean_reduced(loss);
}

torch::Tensor forward_loss3(
    torch::Tensor outputs, torch::Tensor labels, double gamma, BaseLossFn base_fn) {
    std::tie(outputs, labels) = squeeze_outputs_labels(outputs, labels);
    torch::Tensor loss = base_fn(outputs, labels);
    torch::Tensor product = elementwise_product(outputs, labels);
    loss = loss * loss3_multiplier(product, gamma);
    return mean_reduced(loss);
}

}  // namespace torch_utils_loss_detail

AdjMSELoss1Impl::AdjMSELoss1Impl(double alpha_val) : torch::nn::Module(), alpha(alpha_val) {}

torch::Tensor AdjMSELoss1Impl::forward(torch::Tensor outputs, torch::Tensor labels) {
    return torch_utils_loss_detail::forward_loss1(
        outputs, labels, alpha, torch_utils_loss_detail::mse_base);
}

AdjMSELoss2Impl::AdjMSELoss2Impl(double beta_val) : torch::nn::Module(), beta(beta_val) {}

torch::Tensor AdjMSELoss2Impl::forward(torch::Tensor outputs, torch::Tensor labels) {
    return torch_utils_loss_detail::forward_loss2(
        outputs, labels, beta, torch_utils_loss_detail::mse_base);
}

AdjMSELoss3Impl::AdjMSELoss3Impl(double gamma_val) : torch::nn::Module(), gamma(gamma_val) {}

torch::Tensor AdjMSELoss3Impl::forward(torch::Tensor outputs, torch::Tensor labels) {
    return torch_utils_loss_detail::forward_loss3(
        outputs, labels, gamma, torch_utils_loss_detail::mse_base);
}

AdjMAELoss1Impl::AdjMAELoss1Impl(double alpha_val) : torch::nn::Module(), alpha(alpha_val) {}

torch::Tensor AdjMAELoss1Impl::forward(torch::Tensor outputs, torch::Tensor labels) {
    return torch_utils_loss_detail::forward_loss1(
        outputs, labels, alpha, torch_utils_loss_detail::mae_base);
}

AdjMAELoss2Impl::AdjMAELoss2Impl(double beta_val) : torch::nn::Module(), beta(beta_val) {}

torch::Tensor AdjMAELoss2Impl::forward(torch::Tensor outputs, torch::Tensor labels) {
    return torch_utils_loss_detail::forward_loss2(
        outputs, labels, beta, torch_utils_loss_detail::mae_base);
}

AdjMAELoss3Impl::AdjMAELoss3Impl(double gamma_val) : torch::nn::Module(), gamma(gamma_val) {}

torch::Tensor AdjMAELoss3Impl::forward(torch::Tensor outputs, torch::Tensor labels) {
    return torch_utils_loss_detail::forward_loss3(
        outputs, labels, gamma, torch_utils_loss_detail::mae_base);
}
