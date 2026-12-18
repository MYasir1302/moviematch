// MovieMatch engine: scoring and top-N recommendations.
#include "mm/recommend.h"

#include <algorithm>
#include <stdexcept>

#include "mm/als.h"
#include "mm/linalg.h"

namespace mm {

std::vector<Scored> top_n(const Model& m, const double* p, const std::vector<char>& exclude, int n) {
    std::vector<Scored> all;
    all.reserve(static_cast<size_t>(m.n_items));
    // Matrix-vector product: one dot product per item row of Q. Items are
    // ranked by the raw score so that several items above 5 keep their order;
    // the displayed score is clamped afterwards.
    for (int32_t i = 0; i < m.n_items; ++i) {
        if (!exclude.empty() && exclude[i]) continue;
        all.push_back({i, dot(p, &m.Q[static_cast<size_t>(i) * m.k], m.k)});
    }
    size_t keep = std::min(all.size(), static_cast<size_t>(std::max(n, 0)));
    // Ties are broken by item index so results are stable across compilers.
    auto better = [](const Scored& a, const Scored& b) {
        return a.score != b.score ? a.score > b.score : a.item < b.item;
    };
    std::partial_sort(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(keep), all.end(), better);
    all.resize(keep);
    for (Scored& s : all) s.score = s.score < 0.5 ? 0.5 : (s.score > 5.0 ? 5.0 : s.score);
    return all;
}

std::vector<double> fold_in_user(const Model& m, const std::vector<std::pair<int32_t, float>>& ratings,
                                 double lambda) {
    if (ratings.empty()) throw std::runtime_error("fold-in needs at least one rating");
    const int k = m.k;
    std::vector<double> A(static_cast<size_t>(k) * k, 0.0), b(static_cast<size_t>(k), 0.0);
    for (const auto& x : ratings) {
        const double* q = &m.Q[static_cast<size_t>(x.first) * k];
        for (int a = 0; a < k; ++a) {
            b[a] += x.second * q[a];
            for (int c = 0; c <= a; ++c) A[static_cast<size_t>(a) * k + c] += q[a] * q[c];
        }
    }
    double reg = lambda * static_cast<double>(ratings.size());
    for (int a = 0; a < k; ++a) A[static_cast<size_t>(a) * k + a] += reg;
    if (!cholesky_solve(A.data(), b.data(), k)) throw std::runtime_error("fold-in system is not positive definite");
    return b;
}

}  // namespace mm
