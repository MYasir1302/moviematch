// MovieMatch engine: CSR construction.
#include "mm/csr.h"

#include <stdexcept>

namespace mm {

Csr build_csr_by_user(const std::vector<Rating>& ratings, int32_t n_users, int32_t n_items) {
    Csr m;
    m.n_rows = n_users;
    m.n_cols = n_items;
    m.ptr.assign(static_cast<size_t>(n_users) + 1, 0);

    // Count the ratings of each user.
    for (const Rating& x : ratings) {
        if (x.u < 0 || x.u >= n_users || x.i < 0 || x.i >= n_items)
            throw std::runtime_error("rating index out of range while building CSR");
        m.ptr[static_cast<size_t>(x.u) + 1]++;
    }
    // Prefix sum turns counts into row start offsets.
    for (int32_t r = 0; r < n_users; ++r) m.ptr[r + 1] += m.ptr[r];

    m.col.resize(ratings.size());
    m.val.resize(ratings.size());
    std::vector<int64_t> next(m.ptr.begin(), m.ptr.end() - 1);
    for (const Rating& x : ratings) {
        int64_t pos = next[x.u]++;
        m.col[pos] = x.i;
        m.val[pos] = x.r;
    }
    return m;
}

Csr transpose(const Csr& R) {
    Csr t;
    t.n_rows = R.n_cols;
    t.n_cols = R.n_rows;
    t.ptr.assign(static_cast<size_t>(t.n_rows) + 1, 0);
    for (int32_t j : R.col) t.ptr[static_cast<size_t>(j) + 1]++;
    for (int32_t r = 0; r < t.n_rows; ++r) t.ptr[r + 1] += t.ptr[r];
    t.col.resize(R.col.size());
    t.val.resize(R.val.size());
    std::vector<int64_t> next(t.ptr.begin(), t.ptr.end() - 1);
    // Rows of R are visited in order, so each transposed row lists its users in order.
    for (int32_t u = 0; u < R.n_rows; ++u)
        for (int64_t e = R.ptr[u]; e < R.ptr[u + 1]; ++e) {
            int64_t pos = next[R.col[e]]++;
            t.col[pos] = u;
            t.val[pos] = R.val[e];
        }
    return t;
}

std::vector<int32_t> column_counts(const Csr& m) {
    std::vector<int32_t> c(static_cast<size_t>(m.n_cols), 0);
    for (int32_t j : m.col) c[j]++;
    return c;
}

}  // namespace mm
