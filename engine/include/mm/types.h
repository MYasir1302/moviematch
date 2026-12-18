// MovieMatch engine: shared data types.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mm {

// One rating with dense (0-based) user and item indices.
struct Rating {
    int32_t u;
    int32_t i;
    float r;
};

// All ratings of a dataset plus the maps between raw ids and dense indices.
struct Dataset {
    int32_t n_users = 0;
    int32_t n_items = 0;
    std::vector<Rating> ratings;
    std::vector<int64_t> user_ids;  // dense index -> raw MovieLens id
    std::vector<int64_t> item_ids;  // dense index -> raw MovieLens id
    std::unordered_map<int64_t, int32_t> user_index;  // raw id -> dense index
    std::unordered_map<int64_t, int32_t> item_index;  // raw id -> dense index
};

// Training settings shared by the serial and parallel engines.
struct AlsOptions {
    int k = 20;              // latent factors
    double lambda = 0.05;    // regularization (weighted by rating count)
    int iters = 10;          // ALS iterations
    double test_frac = 0.1;  // share of ratings held out for test RMSE
    uint64_t seed = 42;      // seed for split and initialization
};

// Per-iteration record written to log.json.
struct IterStats {
    int iter = 0;
    double train_rmse = 0;
    double test_rmse = 0;
    double user_step_s = 0;
    double item_step_s = 0;
    double comm_s = 0;  // always 0 in the serial engine
};

// Learned factors: P is n_users x k, Q is n_items x k, both row-major.
struct Model {
    int k = 0;
    int32_t n_users = 0;
    int32_t n_items = 0;
    std::vector<double> P;
    std::vector<double> Q;
    std::vector<int64_t> user_ids;
    std::vector<int64_t> item_ids;
};

}  // namespace mm
