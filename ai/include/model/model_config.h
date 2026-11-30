#pragma once
#include "model/features.h"
#include "nlohmann/json.hpp"
#include <memory>
#include <string>

// Model-building metadata, disjoint from GameConfig (game rules, shared with
// the TS client, see game/game_config.h) - written alongside a GameConfig
// to each checkpoint's <arch>_config.json by train.cpp (the two to_json()
// objects are joined into one file), read back separately by
// parse_model_config(). Has no shared/types.ts analog - it's purely an
// ai/-internal artifact.
//
// Base holds only the fields every architecture needs (modelType/featureDim/
// hiddenDim); architecture-specific fields (e.g. GNNConfig::num_layers) live
// on the matching subclass below, so e.g. CNN2DImpl only ever sees the fields
// it actually uses.
struct ModelConfig {
    std::string model_type;  // "cnn2d" | "cnn3d" | "unet2d" | "gnn" | "transformer" - matches the checkpoint filename prefix
    int feature_dim;
    // Hidden dim of whichever architecture model_type names. train.cpp's Args
    // keeps one CLI-configurable default per architecture (--cnn2d-hidden-dim etc.,
    // since a training run may target any one of them) but only the one
    // actually trained is persisted here.
    int hidden_dim;
    // Self-describing feature-block descriptor this model was trained with -
    // see compute_input_descr() (model/input_descr.h) for how it's built and
    // board_to_features() (features.cpp) for how it's consumed. Common to all
    // architectures (unlike num_layers below), so it lives on the base rather
    // than a subclass. No meaningful default exists without a GameConfig to
    // build one from - callers must always pass one explicitly.
    nlohmann::json input_descr;

    ModelConfig(std::string model_type_, int feature_dim_, int hidden_dim_,
                nlohmann::json input_descr_)
        : model_type(std::move(model_type_)), feature_dim(feature_dim_), hidden_dim(hidden_dim_),
          input_descr(std::move(input_descr_)) {}
    virtual ~ModelConfig() = default;

    // modelType/featureDim/hiddenDim/inputDescr only - subclasses with
    // additional fields (e.g. GNNConfig::num_layers) override this and extend
    // the result. Join with a GameConfig::to_json() (game/game_config.h) at
    // the call site for the full checkpoint JSON.
    virtual nlohmann::json to_json() const;
};

// CNN2D-specific model config. CNN2D's block count (num_blocks_) is derived from the input
// descriptor's sideLens at construction time, not user-configurable (see CNN2DImpl's ctor) - kept as
// its own type for symmetry with UNet2DConfig/GNNConfig and so CNN2DImpl only depends on CNN2D's own
// fields.
struct CNN2DConfig : ModelConfig {
    // Convolution kernel size for every conv in every block (see CNN2DImpl's
    // ctor) - must be odd (so "same" padding via conv_size/2 keeps spatial
    // dims exactly unchanged, required for the block's residual add) and > 1
    // (a 1x1 kernel can't be validated the same way and defeats the point of
    // a spatial conv here) - enforced by train.cpp's --cnn2d-conv-size parsing.
    int conv_size;

    CNN2DConfig(int feature_dim, int hidden_dim, nlohmann::json input_descr, int conv_size_)
        : ModelConfig("cnn2d", feature_dim, hidden_dim, std::move(input_descr)), conv_size(conv_size_) {}

    nlohmann::json to_json() const override;
};

// CNN3D-specific model config: the same field as CNN2DConfig, enforced by --cnn3d-conv-size.
struct CNN3DConfig : ModelConfig {
    int conv_size;

    CNN3DConfig(int feature_dim, int hidden_dim, nlohmann::json input_descr, int conv_size_)
        : ModelConfig("cnn3d", feature_dim, hidden_dim, std::move(input_descr)), conv_size(conv_size_) {}

    nlohmann::json to_json() const override;
};

// UNet2D-specific model config. No additional fields today - UNet2D's depth is derived from the input
// descriptor's sideLens, not user-configurable (see UNet2DImpl's ctor doc comment) - kept as its own
// type for the same reason as CNN2DConfig.
struct UNet2DConfig : ModelConfig {
    UNet2DConfig(int feature_dim, int hidden_dim, nlohmann::json input_descr)
        : ModelConfig("unet2d", feature_dim, hidden_dim, std::move(input_descr)) {}
};

// GNN-specific model config.
struct GNNConfig : ModelConfig {
    int num_layers;  // message-passing layer count - see MessagePassingGNNImpl's ctor.

    GNNConfig(int feature_dim, int hidden_dim, int num_layers_, nlohmann::json input_descr)
        : ModelConfig("gnn", feature_dim, hidden_dim, std::move(input_descr)), num_layers(num_layers_) {}

    nlohmann::json to_json() const override;
};

// Transformer-specific model config.
struct TransformerConfig : ModelConfig {
    // Cross-attention stack depth - the only attention stack in this architecture (see
    // TransformerImpl's ctor doc comment). Deliberately NOT GNNConfig::num_layers/--num-layers
    // (GNN's own message-passing depth flag, default 9) - kept as its own flag/field, per an
    // explicit decision not to complicate the shared --num-layers default or its meaning.
    int num_attn_layers;
    // Minimal per-ply feature descriptor for PAST plies only (plyMod + stoneOccupancy) - built
    // by compute_history_descr() (model/input_descr.h), independent of compute_input_descr(). The
    // inherited ModelConfig::input_descr is the full descriptor, used for the CURRENT ply only,
    // same meaning as CNN2D/CNN3D/UNet2D/GNN's input_descr. See TransformerImpl's ctor for
    // how this sizes the separate history-encoder MLP.
    nlohmann::json history_descr;

    TransformerConfig(int feature_dim, int hidden_dim, int num_attn_layers_,
                       nlohmann::json input_descr, nlohmann::json history_descr_)
        : ModelConfig("transformer", feature_dim, hidden_dim, std::move(input_descr)),
          num_attn_layers(num_attn_layers_), history_descr(std::move(history_descr_)) {}

    nlohmann::json to_json() const override;
};

// Parses a checkpoint's <arch>_config.json modelType/featureDim/hiddenDim/inputDescr keys - plus
// whichever extra keys the named architecture's own subclass carries (convSize for cnn2d/cnn3d, numLayers
// for gnn, numAttnLayers/historyDescr for transformer) - into the matching concrete subclass,
// selected by the modelType key. Every key is required; throws on a missing key or an unknown
// modelType. Call parse_game_cfg (game/game_config.h) on the same JSON separately for the
// GameConfig (numStones/numPlayers/etc.) fields joined into the same file. Used by server.cpp's
// load_model() and train.cpp's --resume validation.
std::unique_ptr<ModelConfig> parse_model_config(const nlohmann::json& cfg);

// True iff a and b are identical in every field (== ModelConfig::to_json()
// equality, which each subclass already overrides to include its own extra
// fields, e.g. GNNConfig::numLayers). Used by train.cpp's --resume validation.
bool strong_equal(const ModelConfig& a, const ModelConfig& b);
