#pragma once
#include <torch/torch.h>
#include "game/board_state.h"
#include "model/features.h"
#include "model/heads.h"
#include "model/model_config.h"
#include "model/model_output.h"
#include <vector>
#include <utility>

// The 3D counterpart of CNN2D (cnn2d.h): the same input_proj, residual blocks and heads, with
// Conv3d over the input descriptor's sideLens box and max(grid_w_, grid_h_, grid_d_) blocks.
// Requires the input descriptor's embDim == 3.
struct CNN3DImpl : torch::nn::Module {
    torch::nn::Conv3d input_proj{nullptr};       // 1x1x1 conv: feature_dim+1 -> hidden_dim
    std::vector<torch::nn::Sequential> blocks_;  // [k=0..num_blocks_-1]: Conv->ReLU->Conv (cfg.conv_size)
    OutputHeads heads;

    CNN3DConfig cfg_;
    int num_blocks_;
    int grid_d_, grid_h_, grid_w_;  // the input descriptor's sideLens [2], [1], [0] (no padding)

    CNN3DImpl(const CNN3DConfig& cfg, int num_stones, int num_players);

    // x: (B,S,F), valid: (B,S) → (B,F+1,D,H,W), the validity channel last
    torch::Tensor features_to_grid(const torch::Tensor& x, const torch::Tensor& valid) const;

    // Same contracts as CNN2DImpl's.
    ModelOutput forward(
        torch::Tensor x,
        torch::Tensor valid,
        torch::Tensor legal_mask);
    ModelInput prepare_input(const BoardState& state, const std::shared_ptr<const GameInput>& game) const;
    ModelOutput evaluate_inputs(const std::vector<const ModelInput*>& inputs);
};

TORCH_MODULE(CNN3D);
