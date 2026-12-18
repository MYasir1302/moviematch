// MovieMatch engine: scoring and top-N recommendations.
#pragma once

#include <utility>
#include <vector>

#include "mm/types.h"

namespace mm {

struct Scored {
    int32_t item;  // dense item index
    double score;  // predicted rating, clamped to 0.5-5
};

// Mat-vec s = Q p over all items, then the n best items not in exclude,
// ranked by raw score and returned with scores clamped to 0.5-5.
// exclude is a per-item flag vector (size n_items) or empty.
std::vector<Scored> top_n(const Model& m, const double* p, const std::vector<char>& exclude, int n);

// Factors for a user who was not in the training run, from their ratings and fixed Q:
// p = (Q_u^T Q_u + lambda * n * I)^-1 Q_u^T r.
std::vector<double> fold_in_user(const Model& m, const std::vector<std::pair<int32_t, float>>& ratings,
                                 double lambda);

}  // namespace mm
