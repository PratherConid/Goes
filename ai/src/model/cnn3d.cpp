#include "model/cnn3d.h"
#include <algorithm>
#include <stdexcept>
#include <string>

CNN3DImpl::CNN3DImpl(const CNN3DConfig& cfg, int num_stones, int num_players)
    : cfg_(cfg)
{
    const unsigned emb_dim = cfg.input_descr.at("embDim").get<unsigned>();
    if (emb_dim != 3)
        throw std::runtime_error("CNN3D requires a 3D embedding (embDim == 3), got embDim=" + std::to_string(emb_dim));

    const auto side_lens = cfg.input_descr.at("sideLens").get<std::vector<unsigned>>();
    grid_w_ = static_cast<int>(side_lens[0]);
    grid_h_ = static_cast<int>(side_lens[1]);
    grid_d_ = static_cast<int>(side_lens[2]);

    num_blocks_ = std::max({grid_w_, grid_h_, grid_d_});

    input_proj = register_module("input_proj",
        torch::nn::Conv3d(torch::nn::Conv3dOptions(cfg_.feature_dim + 1, cfg_.hidden_dim, 1)));

    int pad = cfg_.conv_size / 2;
    for (int k = 0; k < num_blocks_; k++) {
        torch::nn::Sequential seq;
        seq->push_back(torch::nn::Conv3d(
            torch::nn::Conv3dOptions(cfg_.hidden_dim, cfg_.hidden_dim, cfg_.conv_size).padding(pad)
        ));
        seq->push_back(torch::nn::ReLU());
        seq->push_back(torch::nn::Conv3d(
            torch::nn::Conv3dOptions(cfg_.hidden_dim, cfg_.hidden_dim, cfg_.conv_size).padding(pad)
        ));
        blocks_.push_back(register_module("block_" + std::to_string(k), seq));
    }

    heads.register_on(*this, cfg_.hidden_dim, num_stones, num_players);
}

torch::Tensor CNN3DImpl::features_to_grid(const torch::Tensor& x, const torch::Tensor& valid) const {
    // Slot s is grid cell (s / (H*W), s / W % H, s % W) (NodeSlots' layout: dimension 0 fastest).
    return torch::cat({x, valid.unsqueeze(-1)}, -1).permute({0, 2, 1})
        .reshape({x.size(0), x.size(2) + 1, grid_d_, grid_h_, grid_w_});
}

ModelOutput CNN3DImpl::forward(
    torch::Tensor x,
    torch::Tensor valid,
    torch::Tensor legal_mask)
{
    int64_t B = x.size(0);

    auto h = torch::relu(input_proj->forward(features_to_grid(x, valid))); // (B, hidden_dim, D, H, W)
    for (int k = 0; k < num_blocks_; k++) {
        auto out = blocks_[k]->forward(h);
        h = torch::relu(out + h);
    }

    auto h_slots = h.reshape({B, cfg_.hidden_dim, -1}).permute({0, 2, 1});  // (B, S, hidden_dim)
    return heads.forward(h_slots, legal_mask);
}

ModelInput CNN3DImpl::prepare_input(const BoardState& state, const std::shared_ptr<const GameInput>& game) const {
    return slot_input(state, cfg_.input_descr, game);
}

ModelOutput CNN3DImpl::evaluate_inputs(const std::vector<const ModelInput*>& inputs) {
    torch::NoGradGuard ng;
    auto dev = input_proj->weight.device();
    auto x     = stack_inputs(inputs, &ModelInput::features).to(dev);   // (B, S, F)
    auto valid = stack_valid(inputs).to(dev);                           // (B, S)
    auto mask  = stack_inputs(inputs, &ModelInput::legal_mask).to(dev); // (B, ns*S+1)
    return forward(x, valid, mask);
}
