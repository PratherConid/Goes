#pragma once
#include <torch/torch.h>
#include <cstring>
#include <memory>
#include <vector>

struct GameInput;  // features.h

// What every architecture's forward()/evaluate_inputs() returns, all left on the model's device, in
// the model's slot space (NodeSlots, features.h) - output_rows() (mcts.h) reads each row back at its
// own board's nodes.
struct ModelOutput {
    torch::Tensor policy;     // (B, numStones*S+1) softmax over legal actions
    torch::Tensor ownership;  // (B, S, 2*numStones+1) softmax over each location's final owner
                              // class (ownership_class()) - meaningless at slots no node occupies
    torch::Tensor rank;       // (B, num_rank_pairs, 3) pairwise outcome probabilities (RankHead,
                              // heads.h)
};

// A location's final owner class, as ModelOutput::ownership indexes it: s (1..num_stones) when
// stone type s occupies it, num_stones + t when it's empty and stone type t's territory, else 0
// (empty and no one's). `stone`/`territory` are BoardState::board's and ScoreData::territory_owner's
// values there (0 = none).
inline int ownership_class(int stone, int territory, int num_stones) {
    return stone > 0 ? stone : territory > 0 ? num_stones + territory : 0;
}

inline torch::Tensor ownership_class(const torch::Tensor& stone, const torch::Tensor& territory, int num_stones) {
    return torch::where(stone > 0, stone, torch::where(territory > 0, territory + num_stones, torch::zeros_like(stone)));
}

// One position's network input, on the CPU, in the model's slot space (slot_input(), features.h),
// so rows from different boards batch together. Built by the thread that wants the position
// evaluated - as KataGo's search threads fill their own input rows (NNInputs::fillRow*) before
// queueing them - so the thread running the network only stacks a batch and copies it to the device.
struct ModelInput {
    torch::Tensor features;    // (S, F) float32 - the current ply's features
    torch::Tensor legal_mask;  // (numStones*S+1,) bool
    torch::Tensor history;     // Transformer only: (T, S, F_history) float32, every past ply
    std::shared_ptr<const GameInput> game;  // the position's game's board-derived input
};

// Stacks equally-shaped, contiguous CPU tensors into one (rows.size(), ...) CPU tensor with plain
// memcpys - KataGo's server thread copies each queued input row into its batch buffer the same way.
// Unlike torch::stack, it never starts a libtorch parallel region (whose idle workers spin), however
// large the result.
inline torch::Tensor stack_cpu(const std::vector<torch::Tensor>& rows) {
    const torch::Tensor& first = rows.at(0);
    std::vector<int64_t> shape = {static_cast<int64_t>(rows.size())};
    for (int64_t d : first.sizes()) shape.push_back(d);
    auto out = torch::empty(shape, first.options());
    size_t bytes = static_cast<size_t>(first.numel()) * first.element_size();
    auto* dst = static_cast<char*>(out.data_ptr());
    for (size_t i = 0; i < rows.size(); i++) {
        TORCH_CHECK(rows[i].is_contiguous() && rows[i].sizes() == first.sizes() &&
                    rows[i].scalar_type() == first.scalar_type(), "stack_cpu: rows must match and be contiguous");
        std::memcpy(dst + i * bytes, rows[i].data_ptr(), bytes);
    }
    return out;
}

// stack_cpu() over one field of every input.
inline torch::Tensor stack_inputs(const std::vector<const ModelInput*>& inputs, torch::Tensor ModelInput::*field) {
    std::vector<torch::Tensor> rows;
    rows.reserve(inputs.size());
    for (const ModelInput* in : inputs) rows.push_back(in->*field);
    return stack_cpu(rows);
}
