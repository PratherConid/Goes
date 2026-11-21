// Model-vs-model matches: KataGo's match tool (cpp/command/match.cpp, cpp/configs/match_example.cfg)
// on Goes' self-play structure - one thread per game, searching with the play-mode settings, and one
// NNServer per model, so each model's network requests from every game are batched together. See
// ai/Readme.md's "Matches".
//
// Usage: goes_match --a <dir>/<arch>_<iter>.pt --b <dir>/<arch>_<iter>.pt [--games 64] ...
// Run with --help for the full option list.
#include "game/board_config.h"
#include "game/cleg_eval.h"
#include "game/cleg_parser.h"
#include "game/game_config.h"
#include "mcts/mcts.h"
#include "mcts/nn_server.h"
#include "model/any_model.h"
#include "model/features.h"
#include "model/model_config.h"
#include "training/checkpoint_files.h"
#include "util/cli.h"
#include <torch/torch.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include "nlohmann/json.hpp"

using json = nlohmann::json;
namespace fs = std::filesystem;
using Clock = std::chrono::high_resolution_clock;

// KataGo's chosenMoveTemperatureHalflife.
static constexpr float kTemperatureHalflife = 19.0f;

// ── CLI argument parsing ──────────────────────────────────────────────────────

struct Args {
    std::string model_a, model_b;   // <dir>/<arch>_<iter>.pt files
    int games = 64;
    // Defaults below are KataGo's match_example.cfg values.
    int visits = 500;                // maxVisits
    float temperature_early = 0.6f;  // chosenMoveTemperatureEarly
    float temperature = 0.2f;        // chosenMoveTemperature
    int max_plies = 1200;            // maxMovesPerGame
    int concurrent = 64;
    std::optional<int> nn_server_threads;  // per model; default: one per device
    int nn_max_batch = 128;
    std::vector<int> gpus;           // empty: cuda:0, or the CPU without CUDA
    bool cpu = false;
    std::optional<uint64_t> seed;
    std::string out_path;
    int verbosity = 1;
};

static void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " --a PATH --b PATH [options]\n"
              << "  --a PATH                  (required) Model A: a <arch>_<iter>.pt file in a goes_train checkpoint\n"
              << "                            directory, whose <arch>_config.json describes it and the game\n"
              << "  --b PATH                  (required) Model B, likewise; its game config must match A's\n"
              << "                            (weak_equal(), as goes_server matches checkpoints)\n"
              << "  --games N                 Games to play; game 2k and 2k+1 share a board, A moving first in\n"
              << "                            the first (default: 64)\n"
              << "  --visits N                Visits per search (default: 500)\n"
              << "  --temperature-early F     Move temperature at the start of a game (default: 0.6)\n"
              << "  --temperature F           Move temperature it decays to, half-life 19 plies scaled by\n"
              << "                            19/sqrt(N) (default: 0.2)\n"
              << "  --max-plies N             Plies after which a game is scored as it stands; the game\n"
              << "                            config's maxPlies applies if tighter (default: 1200)\n"
              << "  --concurrent N            Games played at once, one thread each (default: 64)\n"
              << "  --nn-server-threads N     Threads evaluating each model's network requests (default: one\n"
              << "                            per device)\n"
              << "  --nn-max-batch N          Most network requests evaluated as one batch (default: 128)\n"
              << "  --gpus LIST               CUDA devices, e.g. 0,1 - each model's network server thread i uses\n"
              << "                            the (i mod count)-th, each GPU with its own copy of both models\n"
              << "                            (default: cuda:0)\n"
              << "  --cpu                     Force CPU even if CUDA is available\n"
              << "  --seed N                  Seed for the boards and searches (default: random)\n"
              << "  --out PATH                Write one JSON line per finished game to PATH\n"
              << "  --verbosity N             0=summary only, 1=per-game (default: 1)\n";
}

static Args parse_args(int argc, char* argv[]) {
    Args args;
    auto need = [&](int& i) -> std::string {
        if (i + 1 >= argc) { std::cerr << argv[i] << " requires a value\n"; std::exit(1); }
        return argv[++i];
    };
    auto positive = [](const std::string& flag, double v) {
        if (v <= 0) { std::cerr << flag << " must be > 0 (got " << v << ")\n"; std::exit(1); }
    };
    auto non_negative = [](const std::string& flag, double v) {
        if (v < 0) { std::cerr << flag << " must be >= 0 (got " << v << ")\n"; std::exit(1); }
    };
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") { print_usage(argv[0]); std::exit(0); }
        else if (a == "--a") args.model_a = need(i);
        else if (a == "--b") args.model_b = need(i);
        else if (a == "--games") { args.games = std::stoi(need(i)); positive(a, args.games); }
        else if (a == "--visits") { args.visits = std::stoi(need(i)); positive(a, args.visits); }
        else if (a == "--temperature-early") { args.temperature_early = std::stof(need(i)); non_negative(a, args.temperature_early); }
        else if (a == "--temperature") { args.temperature = std::stof(need(i)); non_negative(a, args.temperature); }
        else if (a == "--max-plies") { args.max_plies = std::stoi(need(i)); positive(a, args.max_plies); }
        else if (a == "--concurrent") { args.concurrent = std::stoi(need(i)); positive(a, args.concurrent); }
        else if (a == "--nn-server-threads") { args.nn_server_threads = std::stoi(need(i)); positive(a, *args.nn_server_threads); }
        else if (a == "--nn-max-batch") { args.nn_max_batch = std::stoi(need(i)); positive(a, args.nn_max_batch); }
        else if (a == "--gpus") args.gpus = parse_int_list(a, need(i), 0);
        else if (a == "--cpu") args.cpu = true;
        else if (a == "--seed") args.seed = std::stoull(need(i));
        else if (a == "--out") args.out_path = need(i);
        else if (a == "--verbosity") args.verbosity = std::stoi(need(i));
        else { std::cerr << "Unknown argument: " << a << "\n"; std::exit(1); }
    }
    if (args.model_a.empty() || args.model_b.empty()) {
        std::cerr << "--a and --b are required\n";
        print_usage(argv[0]);
        std::exit(1);
    }
    return args;
}

// Throws std::runtime_error with `parts` streamed together - main() prints it as "Error: <parts>".
template <class... Parts>
[[noreturn]] static void fail(const Parts&... parts) {
    std::ostringstream msg;
    (msg << ... << parts);
    throw std::runtime_error(msg.str());
}

// ── Models ────────────────────────────────────────────────────────────────────

// The network evaluation devices; each model's network server thread i uses the (i mod count)-th.
static std::vector<torch::Device> match_devices(const Args& args) {
    if (args.cpu || !torch::cuda::is_available()) {
        if (!args.gpus.empty()) fail("--gpus needs CUDA (and no --cpu)");
        return {torch::kCPU};
    }
    if (args.gpus.empty()) return {torch::Device(torch::kCUDA, 0)};
    std::vector<torch::Device> devices;
    int count = static_cast<int>(torch::cuda::device_count());
    for (int gpu : args.gpus) {
        if (gpu >= count) fail("--gpus: device ", gpu, " does not exist (", count, " visible)");
        devices.emplace_back(torch::kCUDA, static_cast<torch::DeviceIndex>(gpu));
    }
    return devices;
}

// One side of the match: a model file, its checkpoint directory's game and model configs, and one
// copy of the model per device.
struct Side {
    std::string path;
    GameConfig game_cfg;
    std::unique_ptr<ModelConfig> model_cfg;
    std::vector<AnyModel> models;
};

static Side load_side(const std::string& path, const std::vector<torch::Device>& devices) {
    if (!fs::is_regular_file(path)) fail("model file not found: ", path);
    auto cfg_path = find_config_json(fs::path(path).parent_path());
    if (!cfg_path) fail("no <arch>_config.json next to ", path);
    json cfg_json = json::parse(std::ifstream(*cfg_path));
    Side side{path, parse_game_cfg(cfg_json), parse_model_config(cfg_json), {}};
    for (auto& d : devices)
        side.models.push_back(load_eval_model(*side.model_cfg, side.game_cfg.num_stones, side.game_cfg.num_players,
                                              path, d));
    return side;
}

// ── Games ─────────────────────────────────────────────────────────────────────

struct GameResult {
    int game = 0;
    uint32_t board_seed = 0;
    int N = 0;
    int a_player = 0;             // the player model A plays (1 = moves first)
    int plies = 0;
    std::vector<int> moves;       // flat actions (stone-major, num_stones*N = pass)
    std::vector<int> winners;
    std::vector<float> totals;    // per player (compute_player_totals())

    // +1 if A won outright, -1 if B did, 0 for a tie.
    int a_outcome() const {
        if (winners.size() != 1) return 0;
        return winners[0] == a_player ? 1 : -1;
    }
    float a_margin() const { return totals[a_player - 1] - totals[2 - a_player]; }

    json to_json() const {
        return {{"game", game}, {"boardSeed", board_seed}, {"N", N}, {"aPlayer", a_player}, {"plies", plies},
                {"winners", winners}, {"totals", totals}, {"aOutcome", a_outcome()}, {"moves", moves}};
    }
};

// What every game thread shares, read-only once the threads start.
struct Match {
    const Args& args;
    const GameConfig& cfg;
    std::vector<std::pair<uint32_t, std::shared_ptr<const BoardConfig>>> boards;  // per game pair
    NNServer* nn[2];              // A's, B's
    const json* input_descr[2];
};

// Plays game `g`: on its pair's board, model A as player 1 in even games and player 2 in odd ones.
static GameResult play_game(const Match& m, int g, MCTS& mcts) {
    const auto& [board_seed, bc] = m.boards[g / 2];
    GameResult r;
    r.game = g;
    r.board_seed = board_seed;
    r.N = bc->N;
    r.a_player = g % 2 == 0 ? 1 : 2;
    BoardState state = new_state(m.cfg, bc);
    state.max_plies = state.max_plies ? std::min(*state.max_plies, m.args.max_plies) : m.args.max_plies;
    const std::shared_ptr<const GameInput> input[2] = {make_game_input(state, *m.input_descr[0]),
                                                       make_game_input(state, *m.input_descr[1])};
    while (!state.game_over()) {
        const int side = state.next_turn.player == r.a_player ? 0 : 1;
        const float t = interpolate_early(kTemperatureHalflife, m.args.temperature_early, m.args.temperature,
                                          state.ply_count(), state.N);
        SearchResult res = mcts.search(state, RootSettings::play(m.args.visits, t), [&](const BoardState& s) {
            return m.nn[side]->evaluate(s, input[side]);
        });
        r.moves.push_back(res.move);
        apply_action(state, res.move);
    }
    r.plies = state.ply_count();
    r.winners = state.winners.value_or(std::vector<int>{});
    auto totals = compute_player_totals(BoardState::compute_points(state.score_rule, state.score()),
                                        state.stone_to_player_map, state.komi, state.score_rule,
                                        state.capture_count());
    for (int p = 1; p <= state.num_players; p++) r.totals.push_back(totals.count(p) ? totals.at(p) : 0.0f);
    return r;
}

// A's results so far, split by the player A played.
struct Tally {
    int wins[2] = {}, losses[2] = {}, ties[2] = {};
    double margin = 0.0;
    int64_t plies = 0;
    int games = 0;

    void add(const GameResult& r) {
        int i = r.a_player - 1, o = r.a_outcome();
        (o > 0 ? wins : o < 0 ? losses : ties)[i]++;
        margin += r.a_margin();
        plies += r.plies;
        games++;
    }
    std::string record(int i) const {
        return std::to_string(wins[i]) + "-" + std::to_string(losses[i]) + "-" + std::to_string(ties[i]);
    }
    double score() const {
        return (wins[0] + wins[1] + 0.5 * (ties[0] + ties[1])) / std::max(1, games);
    }
};

// The Elo difference a score s implies, with an infinite value at s = 0 or 1 printed as such.
static std::string elo(double s) {
    if (s <= 0.0) return "-inf";
    if (s >= 1.0) return "+inf";
    std::ostringstream oss;
    oss << std::showpos << std::fixed << std::setprecision(0) << -400.0 * std::log10(1.0 / s - 1.0);
    return oss.str();
}

// ── Main ──────────────────────────────────────────────────────────────────────

static void run(const Args& args) {
    const auto devices = match_devices(args);
    const int server_threads = args.nn_server_threads.value_or(static_cast<int>(devices.size()));
    if (server_threads < (int)devices.size())
        fail("--nn-server-threads (", server_threads, ") is less than the number of --gpus (", devices.size(),
             "), so some would go unused");
    Side a = load_side(args.model_a, devices), b = load_side(args.model_b, devices);
    if (!weak_equal(a.game_cfg, b.game_cfg))
        fail("the two models' game configs differ (", args.model_a, " vs ", args.model_b, ")");
    const GameConfig& cfg = a.game_cfg;
    if (cfg.num_players != 2) fail("goes_match needs a 2-player game config (got ", cfg.num_players, " players)");

    std::mt19937_64 rng(args.seed.value_or(std::random_device{}()));
    NNServer nn_a(server_threads, args.nn_max_batch), nn_b(server_threads, args.nn_max_batch);
    Match match{args, cfg, {}, {&nn_a, &nn_b}, {&a.model_cfg->input_descr, &b.model_cfg->input_descr}};
    // Every board is built and checked against both models' input descriptors before any game starts.
    const auto program = parse_cleg(cfg.board_descr);
    for (int p = 0; p < (args.games + 1) / 2; p++) {
        const auto board_seed = static_cast<uint32_t>(rng());
        auto bc = std::make_shared<const BoardConfig>(build_board_from_cleg(*program, board_seed));
        for (const Side* s : {&a, &b}) {
            try {
                compute_node_slots(*bc, s->model_cfg->input_descr);
            } catch (const std::runtime_error& e) {
                fail("board seed ", board_seed, " doesn't fit ", s->path, "'s input descriptor: ", e.what());
            }
        }
        match.boards.emplace_back(board_seed, std::move(bc));
    }
    new_state(cfg, match.boards.front().second);  // checks the game config, which a game thread can't report
    for (Side* s : {&a, &b}) {
        std::vector<Evaluator> evaluators;
        for (auto& model : s->models) evaluators.push_back(make_evaluator(model));
        (s == &a ? nn_a : nn_b).set_evaluators(std::move(evaluators));
    }

    std::cout << "A: " << args.model_a << "\nB: " << args.model_b << "\nBoard:\n" << cfg.board_descr
              << "\n" << args.games << " games, " << args.visits << " visits, move temperature "
              << args.temperature_early << " -> " << args.temperature << ", " << args.concurrent << " at a time on";
    for (auto& d : devices) std::cout << " " << d;
    std::cout << std::endl;

    std::ofstream out;
    if (!args.out_path.empty()) {
        out.open(args.out_path);
        if (!out) fail("cannot open --out file: ", args.out_path);
    }
    const auto t0 = Clock::now();
    Tally tally;
    std::mutex mutex;  // guards tally, out, std::cout and error below
    std::string error;
    std::atomic<int> next_game{0};
    std::atomic<bool> failed{false};
    std::vector<std::thread> threads;
    for (int t = 0; t < std::min(args.concurrent, args.games); t++)
        threads.emplace_back([&, seed = rng()] {
            MCTS mcts(SearchParams::server(), seed);
            try {
                for (int g; !failed && (g = next_game++) < args.games;) {
                    GameResult r = play_game(match, g, mcts);
                    std::lock_guard<std::mutex> lock(mutex);
                    tally.add(r);
                    if (out.is_open()) out << r.to_json().dump() << std::endl;
                    if (args.verbosity >= 1)
                        std::cout << "  game " << g << "  N=" << r.N << "  A=P" << r.a_player << "  plies=" << r.plies
                                  << "  totals=" << json(r.totals).dump() << "  A "
                                  << (r.a_outcome() > 0 ? "wins" : r.a_outcome() < 0 ? "loses" : "ties") << " by "
                                  << std::abs(r.a_margin()) << "  (" << tally.games << "/" << args.games << " done, A "
                                  << tally.wins[0] + tally.wins[1] << "-" << tally.losses[0] + tally.losses[1] << "-"
                                  << tally.ties[0] + tally.ties[1] << ")" << std::endl;
                }
            } catch (const std::exception& e) {
                std::lock_guard<std::mutex> lock(mutex);
                if (error.empty()) error = e.what();
                failed = true;
            }
        });
    for (auto& t : threads) t.join();
    if (!error.empty()) fail(error);

    const double minutes = std::chrono::duration<double>(Clock::now() - t0).count() / 60.0;
    const double s = tally.score(), se = std::sqrt(s * (1.0 - s) / std::max(1, tally.games));
    std::cout << std::fixed << std::setprecision(1)
              << "\nA vs B: " << tally.games << " games in " << minutes << " min\n"
              << "  A as P1 (moves first): " << tally.record(0) << " (W-L-T)\n"
              << "  A as P2:               " << tally.record(1) << "\n"
              << "  A score " << 100.0 * s << "% +- " << 196.0 * se << "% (95%), Elo " << elo(s) << " ["
              << elo(s - 1.96 * se) << ", " << elo(s + 1.96 * se) << "]\n"
              << "  A mean margin " << std::showpos << tally.margin / std::max(1, tally.games) << std::noshowpos
              << ", mean plies " << static_cast<double>(tally.plies) / std::max(1, tally.games) << "\n";
    for (auto [name, nn] : {std::pair{"A", &nn_a}, std::pair{"B", &nn_b}}) {
        NNServer::Stats st = nn->take_stats();
        std::cout << "  network " << name << ": " << st.rows << " rows in " << st.batches << " batches (avg "
                  << static_cast<double>(st.rows) / std::max<int64_t>(1, st.batches) << "), " << st.seconds
                  << "s evaluating\n";
    }
    std::cout << std::defaultfloat << std::flush;
}

int main(int argc, char* argv[]) {
    // As in goes_train: keeps libtorch's CPU ops in the calling thread instead of an OpenMP team per
    // network server thread, whose spin-waiting would take CPU from the game threads.
    torch::set_num_threads(1);
    try {
        run(parse_args(argc, argv));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
