/*
 * pybind11 entrypoint for torch_utils._losses (LibTorch loss ops).
 */

#include <pybind11/pybind11.h>
#include <torch/extension.h>

#include "custom_loss_functions.h"

namespace py = pybind11;

namespace {

template <typename Impl, typename Param>
void register_adj_loss_module(
    py::module& m,
    const char* python_name,
    const char* param_name,
    double default_value,
    Param Impl::* param_ptr) {
    py::class_<Impl, std::shared_ptr<Impl>>(m, python_name)
        .def(py::init<double>(), py::arg(param_name) = default_value)
        .def("forward", &Impl::forward, py::arg("outputs"), py::arg("labels"))
        .def("__call__", &Impl::forward, py::arg("outputs"), py::arg("labels"))
        .def_readwrite(param_name, param_ptr);
}

}  // namespace

PYBIND11_MODULE(_losses, m) {
    m.doc() = "Native adjusted MSE/MAE losses (LibTorch + pybind11).";

    register_adj_loss_module<AdjMSELoss1Impl>(
        m, "AdjMSELoss1", "alpha", 2.0, &AdjMSELoss1Impl::alpha);
    register_adj_loss_module<AdjMSELoss2Impl>(
        m, "AdjMSELoss2", "beta", 2.5, &AdjMSELoss2Impl::beta);
    register_adj_loss_module<AdjMSELoss3Impl>(
        m, "AdjMSELoss3", "gamma", 0.1, &AdjMSELoss3Impl::gamma);
    register_adj_loss_module<AdjMAELoss1Impl>(
        m, "AdjMAELoss1", "alpha", 2.0, &AdjMAELoss1Impl::alpha);
    register_adj_loss_module<AdjMAELoss2Impl>(
        m, "AdjMAELoss2", "beta", 2.5, &AdjMAELoss2Impl::beta);
    register_adj_loss_module<AdjMAELoss3Impl>(
        m, "AdjMAELoss3", "gamma", 0.1, &AdjMAELoss3Impl::gamma);
}
