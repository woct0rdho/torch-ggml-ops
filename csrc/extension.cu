#include "routes_dense.cuh"
#include "routes_grouped.cuh"

#include <Python.h>
#include <torch/csrc/stable/library.h>

STABLE_TORCH_LIBRARY(torch_ggml_ops, m) {
    m.def("_mmq_launch(Tensor input, Tensor packed_weight, int quant_type, int out_features, "
          "Tensor(a!) output, Tensor(b!) workspace) -> ()");
    m.def("_mmq_grad_input_launch(Tensor grad_output, Tensor packed_weight, int quant_type, "
          "int in_features, Tensor(a!) grad_input) -> ()");
    m.def("_mmq_grad_input_split_launch(Tensor grad_output, Tensor packed_weight, int quant_type, "
          "int in_features, Tensor(a!) partials) -> ()");
    m.def("_mmq_grad_input_split_reduce_launch(Tensor partials, Tensor(a!) grad_input, int rows, "
          "int in_features, int slices) -> ()");
    m.def("_batched_mmq_launch(Tensor input, Tensor packed_weight, int quant_type, "
          "int out_features, Tensor(a!) output, Tensor(b!) workspace) -> ()");
    m.def("_batched_mmq_grad_input_launch(Tensor grad_output, Tensor packed_weight, "
          "int quant_type, int in_features, Tensor(a!) grad_input) -> ()");
    m.def("_grouped_mmq_launch(Tensor input, Tensor packed_weight, Tensor expert_indices, "
          "Tensor expert_offsets, int quant_type, int out_features, Tensor(a!) output, "
          "Tensor(b!) workspace, Tensor(c!) task_count, Tensor(d!) task_experts, "
          "Tensor(e!) task_row_starts, Tensor(f!) task_row_ends) -> ()");
    m.def("_grouped_mmq_grad_input_launch(Tensor grad_output, Tensor packed_weight, "
          "Tensor expert_indices, Tensor expert_offsets, int quant_type, int in_features, "
          "Tensor(a!) grad_input, Tensor(b!) task_count, Tensor(c!) task_experts, "
          "Tensor(d!) task_row_starts, Tensor(e!) task_row_ends) -> ()");
    m.def("_grouped_mmq_pair_launch(Tensor input, Tensor first_packed_weight, "
          "Tensor second_packed_weight, Tensor expert_indices, Tensor expert_offsets, "
          "int quant_type, int out_features, Tensor(a!) first_output, "
          "Tensor(b!) second_output, Tensor(c!) workspace, Tensor(d!) task_count, "
          "Tensor(e!) task_experts, Tensor(f!) task_row_starts, Tensor(g!) task_row_ends) -> ()");
    m.def("_grouped_mmq_pair_grad_input_launch(Tensor first_grad_output, Tensor second_grad_output, "
          "Tensor first_packed_weight, Tensor second_packed_weight, Tensor expert_indices, "
          "Tensor expert_offsets, int quant_type, int in_features, Tensor(a!) grad_input, "
          "Tensor(b!) task_count, Tensor(c!) task_experts, Tensor(d!) task_row_starts, "
          "Tensor(e!) task_row_ends) -> ()");
    m.def("_grouped_mmb_prepacked_launch(Tensor input, Tensor prepacked_weight, "
          "Tensor expert_indices, Tensor expert_offsets, int quant_type, int out_features, "
          "Tensor(a!) output, Tensor(b!) task_count, Tensor(c!) task_experts, "
          "Tensor(d!) task_row_starts, Tensor(e!) task_row_ends) -> ()");
    m.def("_grouped_mmb_prepacked_grad_input_launch(Tensor grad_output, Tensor prepacked_weight, "
          "Tensor expert_indices, Tensor expert_offsets, int quant_type, int in_features, "
          "Tensor(a!) grad_input, Tensor(b!) task_count, Tensor(c!) task_experts, "
          "Tensor(d!) task_row_starts, Tensor(e!) task_row_ends) -> ()");
    m.def("_grouped_mmb_prepacked_pair_launch(Tensor input, Tensor first_prepacked_weight, "
          "Tensor second_prepacked_weight, Tensor expert_indices, Tensor expert_offsets, "
          "int quant_type, int out_features, Tensor(a!) first_output, Tensor(b!) second_output, "
          "Tensor(c!) task_count, Tensor(d!) task_experts, Tensor(e!) task_row_starts, "
          "Tensor(f!) task_row_ends) -> ()");
    m.def("_grouped_mmb_prepacked_pair_grad_input_launch(Tensor first_grad_output, "
          "Tensor second_grad_output, Tensor first_prepacked_weight, "
          "Tensor second_prepacked_weight, Tensor expert_indices, Tensor expert_offsets, "
          "int quant_type, int in_features, Tensor(a!) grad_input, "
          "Tensor(b!) task_count, Tensor(c!) task_experts, Tensor(d!) task_row_starts, "
          "Tensor(e!) task_row_ends) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(torch_ggml_ops, CUDA, m) {
    m.impl("_mmq_launch", TORCH_BOX(&torch_ggml_ops::ops::mmq_launch));
    m.impl("_mmq_grad_input_launch", TORCH_BOX(&torch_ggml_ops::ops::mmq_grad_input_launch));
    m.impl("_mmq_grad_input_split_launch", TORCH_BOX(&torch_ggml_ops::ops::mmq_grad_input_split_launch));
    m.impl("_mmq_grad_input_split_reduce_launch", TORCH_BOX(&torch_ggml_ops::ops::mmq_grad_input_split_reduce_launch));
    m.impl("_batched_mmq_launch", TORCH_BOX(&torch_ggml_ops::ops::batched_mmq_launch));
    m.impl("_batched_mmq_grad_input_launch", TORCH_BOX(&torch_ggml_ops::ops::batched_mmq_grad_input_launch));
    m.impl("_grouped_mmq_launch", TORCH_BOX(&torch_ggml_ops::ops::grouped_mmq_launch));
    m.impl("_grouped_mmq_grad_input_launch", TORCH_BOX(&torch_ggml_ops::ops::grouped_mmq_grad_input_launch));
    m.impl("_grouped_mmq_pair_launch", TORCH_BOX(&torch_ggml_ops::ops::grouped_mmq_pair_launch));
    m.impl("_grouped_mmq_pair_grad_input_launch", TORCH_BOX(&torch_ggml_ops::ops::grouped_mmq_pair_grad_input_launch));
    m.impl("_grouped_mmb_prepacked_launch", TORCH_BOX(&torch_ggml_ops::ops::grouped_mmb_prepacked_launch));
    m.impl("_grouped_mmb_prepacked_grad_input_launch", TORCH_BOX(&torch_ggml_ops::ops::grouped_mmb_prepacked_grad_input_launch));
    m.impl("_grouped_mmb_prepacked_pair_launch", TORCH_BOX(&torch_ggml_ops::ops::grouped_mmb_prepacked_pair_launch));
    m.impl("_grouped_mmb_prepacked_pair_grad_input_launch", TORCH_BOX(&torch_ggml_ops::ops::grouped_mmb_prepacked_pair_grad_input_launch));
}

extern "C" PyObject * PyInit__C(void) {
    static PyModuleDef module = {
        PyModuleDef_HEAD_INIT,
        "_C",
        nullptr,
        -1,
        nullptr,
    };
    return PyModule_Create(&module);
}
