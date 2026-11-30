#pragma once
#include <vector>
#include <map>
#include <string>
#include <array>
#include <utility>
#include <functional>

// Mirrors shared/fractal.ts. Positions are TS's centered ones; the boards built from them
// (board_config.cpp's fractal_board()) shift them to be nonnegative.

// Mirrors one element of shared/fractal.ts's GlueObjectType `step()` return value.
struct GlueStep {
    int sub_slot;
    std::vector<int> tags;
};

// Mirrors shared/fractal.ts's GlueObjectType. `step` is a `std::function` (not a bare function
// pointer) so menger_hyperface_glue_object() can capture state, as its TS closure does.
struct GlueObjectType {
    std::function<std::vector<GlueStep>(const std::vector<int>&)> step;
};

// Mirrors shared/fractal.ts's POINT_GLUE_OBJECT/EDGE_GLUE_OBJECT.
extern const GlueObjectType POINT_GLUE_OBJECT;
extern const GlueObjectType EDGE_GLUE_OBJECT;

// Mirrors shared/fractal.ts's glueObjectAddresses().
std::vector<std::string> glue_object_addresses(const GlueObjectType& object, const std::vector<int>& tags, int depth);

// Mirrors shared/fractal.ts's GlueEntry.
struct GlueEntry {
    GlueObjectType object;
    std::vector<int> self_vertices;
    std::vector<int> other_vertices;
};

// Mirrors shared/fractal.ts's SubDescr.
struct SubDescr {
    double scale;
    std::vector<double> shift;
};

// Mirrors shared/fractal.ts's FractalDescr. `glue_map` is keyed by `std::pair<int,int>` rather than a
// `"P,Q"` string (TS stringifies only because a JS `Map` has no compound keys).
struct FractalDescr {
    std::vector<std::vector<double>> leaf_pos;
    std::vector<std::pair<int, int>> leaf_conn;
    std::vector<SubDescr> sub_descr;
    std::map<std::pair<int, int>, GlueEntry> glue_map;
    double global_scale;
};

// Mirrors shared/fractal.ts's SubFlakeResult.
struct SubFlakeResult {
    std::vector<std::vector<double>> pos;
    std::vector<std::vector<int>> adj;
    std::map<std::string, int> labels;
};

// Mirrors shared/fractal.ts's nodeEdgeMergeFlakeRec().
SubFlakeResult node_edge_merge_flake_rec(int n, double scale, const std::vector<double>& offset, const FractalDescr& descr);

// Mirrors shared/fractal.ts's buildFractal()'s `{ pos, adj }` result.
struct FractalBoard {
    std::vector<std::vector<double>> pos;
    std::vector<std::vector<int>> adj;
};

// Mirrors shared/fractal.ts's buildFractal().
FractalBoard build_fractal(int n, const FractalDescr& descr);

// Mirror shared/fractal.ts's dodecahedronFractalDescr()/icosahedronFractalDescr()/
// regularPolygonFractalDescr()/centralPentagonFractalDescr().
const FractalDescr& dodecahedron_fractal_descr();
const FractalDescr& icosahedron_fractal_descr();
const FractalDescr& regular_polygon_fractal_descr(int n_sides, bool center);
const FractalDescr& central_pentagon_fractal_descr();

// Mirrors shared/fractal.ts's octahedronFractalDescr(), but with the leaf vertices at distance 1 from
// the center (as orthoplex_board(), board_config.h) instead of 1/sqrt(2).
const FractalDescr& octahedron_fractal_descr();

// Mirrors shared/fractal.ts's mengerFractalDescr().
const FractalDescr& menger_fractal_descr(int dim, const std::vector<int>& indicator);
