// MovieMatch engine: OpenMP recommendation queries.
#include "omp_recommend.h"

#include <algorithm>
#include <cmath>
#include <omp.h>
#include <unordered_map>

#include "mm/linalg.h"

namespace mm {
namespace {

bool better(const Scored& a, const Scored& b) { return a.score != b.score ? a.score > b.score : a.item < b.item; }

// Keep only the best n entries of v, sorted.
void keep_best(std::vector<Scored>& v, int n) {
    size_t keep = std::min(v.size(), static_cast<size_t>(std::max(n, 0)));
    std::partial_sort(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(keep), v.end(), better);
    v.resize(keep);
}

// Score rows [0, rows) with score(row) in parallel; each thread keeps its best n.
template <typename ScoreFn>
std::vector<Scored> parallel_best(int32_t rows, int n, ScoreFn score) {
    std::vector<std::vector<Scored>> per_thread(static_cast<size_t>(omp_get_max_threads()));
#pragma omp parallel
    {
        std::vector<Scored>& mine = per_thread[static_cast<size_t>(omp_get_thread_num())];
#pragma omp for schedule(static)
        for (int32_t r = 0; r < rows; ++r) {
            double s;
            if (score(r, s)) mine.push_back({r, s});
        }
        keep_best(mine, n);
    }
    std::vector<Scored> all;
    for (auto& v : per_thread) all.insert(all.end(), v.begin(), v.end());
    keep_best(all, n);
    return all;
}

}  // namespace

std::vector<Scored> omp_top_n(const Model& m, const double* p, const std::vector<char>& exclude, int n) {
    const int k = m.k;
    std::vector<Scored> best = parallel_best(m.n_items, n, [&](int32_t i, double& s) {
        if (!exclude.empty() && exclude[i]) return false;
        s = dot(p, &m.Q[static_cast<size_t>(i) * k], k);  // ranked by raw score
        return true;
    });
    for (Scored& x : best) x.score = std::min(5.0, std::max(0.5, x.score));
    return best;
}

std::vector<Scored> omp_nearest_users(const Model& m, const double* p, int32_t skip_row, int n) {
    const int k = m.k;
    const double pn = std::sqrt(dot(p, p, k));
    if (pn == 0) return {};
    return parallel_best(m.n_users, n, [&](int32_t u, double& s) {
        if (u == skip_row) return false;
        const double* q = &m.P[static_cast<size_t>(u) * k];
        double qn = std::sqrt(dot(q, q, k));
        if (qn == 0) return false;
        s = dot(p, q, k) / (pn * qn);
        return true;
    });
}

std::vector<LikedItem> liked_by_neighbours(const Model& m, const Dataset& d, const std::vector<Scored>& neighbours,
                                           const std::vector<char>& exclude, int n) {
    // Mark neighbours by their dataset index.
    std::vector<char> is_neighbour(static_cast<size_t>(d.n_users), 0);
    for (const Scored& s : neighbours) {
        auto it = d.user_index.find(m.user_ids[s.item]);
        if (it != d.user_index.end()) is_neighbour[it->second] = 1;
    }
    std::unordered_map<int64_t, int32_t> item_row;
    for (int32_t i = 0; i < m.n_items; ++i) item_row[m.item_ids[i]] = i;

    std::vector<int> fans(static_cast<size_t>(m.n_items), 0);
    std::vector<double> sum(static_cast<size_t>(m.n_items), 0.0);
    for (const Rating& x : d.ratings) {
        if (!is_neighbour[x.u] || x.r < 4.0f) continue;
        auto r = item_row.find(d.item_ids[x.i]);
        if (r == item_row.end() || (!exclude.empty() && exclude[r->second])) continue;
        fans[r->second]++;
        sum[r->second] += x.r;
    }
    std::vector<LikedItem> out;
    for (int32_t i = 0; i < m.n_items; ++i)
        if (fans[i] > 0) out.push_back({i, fans[i], sum[i] / fans[i]});
    std::sort(out.begin(), out.end(), [](const LikedItem& a, const LikedItem& b) {
        double sa = a.fans * a.avg, sb = b.fans * b.avg;
        return sa != sb ? sa > sb : a.item < b.item;
    });
    if (static_cast<int>(out.size()) > n) out.resize(static_cast<size_t>(n));
    return out;
}

}  // namespace mm
