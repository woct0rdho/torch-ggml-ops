"""Autograd over the prepacked MMB projections.

The two public entry points retain PyTorch autograd for the routed activation and
nothing else: a prepacked bank and a route are not differentiable, exactly as in
`torch_ggml_ops.mmq_autograd`. A paired forward always differentiates with the
fused paired gradient, which accumulates both banks into one output, and a
cotangent that is missing is supplied as an explicit zero so the pair stays one
launch.
"""

import torch

from .mmb_cuda import (
    grouped_mmb_prepacked_cuda,
    grouped_mmb_prepacked_grad_input,
    grouped_mmb_prepacked_pair_cuda,
    grouped_mmb_prepacked_pair_grad_input,
)


class GroupedMMBPrepackedFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        input: torch.Tensor,
        prepacked_weight: torch.Tensor,
        expert_indices: torch.Tensor,
        expert_offsets: torch.Tensor,
        quant_type: int,
        out_features: int,
    ) -> torch.Tensor:
        ctx.quant_type = quant_type
        ctx.out_features = out_features
        ctx.in_features = input.shape[1]
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(prepacked_weight, expert_indices, expert_offsets)
        return grouped_mmb_prepacked_cuda(
            input,
            prepacked_weight,
            expert_indices,
            expert_offsets,
            quant_type,
            out_features,
        )

    @staticmethod
    def backward(ctx, *grad_outputs):
        (grad_output,) = grad_outputs
        grad_input = None
        if ctx.needs_input_grad[0]:
            prepacked_weight, expert_indices, expert_offsets = ctx.saved_tensors
            grad_input = grouped_mmb_prepacked_grad_input(
                grad_output,
                prepacked_weight,
                expert_indices,
                expert_offsets,
                ctx.quant_type,
                ctx.out_features,
                ctx.in_features,
            )
        return grad_input, None, None, None, None, None


class GroupedMMBPrepackedPairFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        input: torch.Tensor,
        first_prepacked_weight: torch.Tensor,
        second_prepacked_weight: torch.Tensor,
        expert_indices: torch.Tensor,
        expert_offsets: torch.Tensor,
        quant_type: int,
        out_features: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.quant_type = quant_type
        ctx.out_features = out_features
        ctx.in_features = input.shape[1]
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(
                first_prepacked_weight,
                second_prepacked_weight,
                expert_indices,
                expert_offsets,
            )
        return grouped_mmb_prepacked_pair_cuda(
            input,
            first_prepacked_weight,
            second_prepacked_weight,
            expert_indices,
            expert_offsets,
            quant_type,
            out_features,
        )

    @staticmethod
    def backward(ctx, *grad_outputs):
        first_grad_output, second_grad_output = grad_outputs
        grad_input = None
        if ctx.needs_input_grad[0]:
            if first_grad_output is None and second_grad_output is None:
                return grad_input, None, None, None, None, None, None
            if first_grad_output is None:
                assert second_grad_output is not None
                first_grad_output = torch.zeros_like(second_grad_output)
            if second_grad_output is None:
                second_grad_output = torch.zeros_like(first_grad_output)
            (
                first_prepacked_weight,
                second_prepacked_weight,
                expert_indices,
                expert_offsets,
            ) = ctx.saved_tensors
            grad_input = grouped_mmb_prepacked_pair_grad_input(
                first_grad_output,
                second_grad_output,
                first_prepacked_weight,
                second_prepacked_weight,
                expert_indices,
                expert_offsets,
                ctx.quant_type,
                ctx.out_features,
                ctx.in_features,
            )
        return grad_input, None, None, None, None, None, None
