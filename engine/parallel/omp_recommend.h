// MovieMatch engine: OpenMP recommendation queries (Phase 3).
#pragma once

#include <vector>

#include "mm/recommend.h"
#include "mm/types.h"

namespace mm {

// Same result as top_n, with the mat-vec s = Q p split across threads; each
// thread keeps its own best n and the lists are merged at the end.
std::vector<Scored> omp_top_n(const Model& m, const double* p, const std::vector<char>& exclude, int n);

// The n users whose factor vectors have the highest cosine similarity with p
// (a mat-vec over P, split across threads). skip_row is left out (-1: none).
std::vector<Scored> omp_nearest_users(const Model& m, const double* p, int32_t skip_row, int n);

struct LikedItem {
    int32_t item;     // model item row
    int fans;         // neighbours who rated it 4 or more
    double avg;       // their average rating of it
};

// "Users like you also liked": movies rated 4+ by the neighbours, not in
// exclude, ranked by fans x average rating. d holds all ratings; its raw ids
// are mapped to model rows.
std::vector<LikedItem> liked_by_neighbours(const Model& m, const Dataset& d, const std::vector<Scored>& neighbours,
                                           const std::vector<char>& exclude, int n);

}  // namespace mm
