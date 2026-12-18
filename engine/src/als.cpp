// MovieMatch engine: ALS steps and the serial training loop.
#include "mm/als.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#include "mm/linalg.h"
#include "mm/rng.h"
#include "mm/timer.h"

namespace mm {

void init_item_factors(std::vector<double>& Q, int32_t n_items, int k, uint64_t seed) {
    Q.assign(static_cast<size_t>(n_items) * k, 0.0);
    Rng rng(seed ^ 0x9E3779B97F4A7C15ULL);
    double scale = 1.0 / std::sqrt(static_cast<double>(k));
    for (double& x : Q) x = rng.uniform() * scale;
}

void solve_user_rows(const Csr& R, int32_t row_begin, int32_t row_end, const double* Q, double* P, int k,
                     double lambda) {
    std::vector<double> A(static_cast<size_t>(k) * k), b(static_cast<size_t>(k));
    for (int32_t u = row_begin; u < row_end; ++u) {
        double* p = P + static_cast<size_t>(u - row_begin) * k;
        int64_t n = R.row_len(u);
        if (n == 0) {
            std::fill(p, p + k, 0.0);
            continue;
        }
        std::fill(A.begin(), A.end(), 0.0);
        std::fill(b.begin(), b.end(), 0.0);
        // Build the lower triangle of Q_u^T Q_u and the vector Q_u^T r_u.
        for (int64_t e = R.ptr[u]; e < R.ptr[u + 1]; ++e) {
            const double* q = Q + static_cast<size_t>(R.col[e]) * k;
            double r = R.val[e];
            for (int a = 0; a < k; ++a) {
                b[a] += r * q[a];
                double qa = q[a];
                double* Arow = &A[static_cast<size_t>(a) * k];
                for (int c = 0; c <= a; ++c) Arow[c] += qa * q[c];
            }
        }
        double reg = lambda * static_cast<double>(n);
        for (int a = 0; a < k; ++a) A[static_cast<size_t>(a) * k + a] += reg;
        if (!cholesky_solve(A.data(), b.data(), k)) throw std::runtime_error("user system is not positive definite");
        std::copy(b.begin(), b.end(), p);
    }
}

void accumulate_item_sums(const Csr& R, int32_t row_begin, int32_t row_end, const double* P, int k,
                          double* sums) {
    const int stride = item_stride(k);
    const int tri = k * (k + 1) / 2;
    for (int32_t u = row_begin; u < row_end; ++u) {
        const double* p = P + static_cast<size_t>(u - row_begin) * k;
        for (int64_t e = R.ptr[u]; e < R.ptr[u + 1]; ++e) {
            double* s = sums + static_cast<size_t>(R.col[e]) * stride;
            double r = R.val[e];
            // Packed lower triangle of p p^T, row by row.
            int idx = 0;
            for (int a = 0; a < k; ++a) {
                double pa = p[a];
                for (int c = 0; c <= a; ++c) s[idx++] += pa * p[c];
            }
            double* bvec = s + tri;
            for (int a = 0; a < k; ++a) bvec[a] += r * p[a];
        }
    }
}

void accumulate_item_sums_by_movie(const Csr& Rt, int32_t item_begin, int32_t item_end, const double* P, int k,
                                   double* sums) {
    const int stride = item_stride(k);
    const int tri = k * (k + 1) / 2;
    std::vector<double> acc(static_cast<size_t>(stride));
    for (int32_t i = item_begin; i < item_end; ++i) {
        std::fill(acc.begin(), acc.end(), 0.0);
        double* bvec = acc.data() + tri;
        for (int64_t e = Rt.ptr[i]; e < Rt.ptr[i + 1]; ++e) {
            const double* p = P + static_cast<size_t>(Rt.col[e]) * k;
            double r = Rt.val[e];
            int idx = 0;
            for (int a = 0; a < k; ++a) {
                double pa = p[a];
                for (int c = 0; c <= a; ++c) acc[idx++] += pa * p[c];
                bvec[a] += r * pa;
            }
        }
        std::copy(acc.begin(), acc.end(), sums + static_cast<size_t>(i - item_begin) * stride);
    }
}

void solve_items_from_sums(const double* sums, const std::vector<int32_t>& item_counts, int32_t item_begin,
                           int32_t item_end, double* Q, int k, double lambda) {
    const int stride = item_stride(k);
    const int tri = k * (k + 1) / 2;
    std::vector<double> A(static_cast<size_t>(k) * k), b(static_cast<size_t>(k));
    for (int32_t i = item_begin; i < item_end; ++i) {
        int32_t n = item_counts[i];
        if (n == 0) continue;
        const double* s = sums + static_cast<size_t>(i - item_begin) * stride;
        // Unpack the triangle into the lower half of a full k x k matrix.
        int idx = 0;
        for (int a = 0; a < k; ++a)
            for (int c = 0; c <= a; ++c) A[static_cast<size_t>(a) * k + c] = s[idx++];
        double reg = lambda * static_cast<double>(n);
        for (int a = 0; a < k; ++a) {
            A[static_cast<size_t>(a) * k + a] += reg;
            b[a] = s[tri + a];
        }
        if (!cholesky_solve(A.data(), b.data(), k)) throw std::runtime_error("item system is not positive definite");
        std::copy(b.begin(), b.end(), Q + static_cast<size_t>(i) * k);
    }
}

double predict_clamped(const double* p, const double* q, int k) {
    double x = dot(p, q, k);
    if (x < 0.5) return 0.5;
    if (x > 5.0) return 5.0;
    return x;
}

void squared_error(const std::vector<Rating>& ratings, const double* P, const double* Q, int k, double& sse,
                   int64_t& count) {
    sse = 0;
    count = 0;
    for (const Rating& x : ratings) {
        double e = x.r - predict_clamped(P + static_cast<size_t>(x.u) * k, Q + static_cast<size_t>(x.i) * k, k);
        sse += e * e;
        ++count;
    }
}

Model train_als_serial(const Dataset& d, const std::vector<Rating>& train, const std::vector<Rating>& test,
                       const AlsOptions& opt, std::vector<IterStats>& stats, bool verbose) {
    if (opt.k < 1 || opt.k > 256) throw std::runtime_error("k must be between 1 and 256");
    if (opt.lambda <= 0) throw std::runtime_error("lambda must be positive");
    if (opt.iters < 1) throw std::runtime_error("iters must be at least 1");

    const int k = opt.k;
    Csr R = build_csr_by_user(train, d.n_users, d.n_items);
    Csr Rt = transpose(R);  // movie-major copy for the movie step
    std::vector<int32_t> item_counts = column_counts(R);

    Model m;
    m.k = k;
    m.n_users = d.n_users;
    m.n_items = d.n_items;
    m.user_ids = d.user_ids;
    m.item_ids = d.item_ids;
    m.P.assign(static_cast<size_t>(d.n_users) * k, 0.0);
    init_item_factors(m.Q, d.n_items, k, opt.seed);

    std::vector<double> sums(static_cast<size_t>(d.n_items) * item_stride(k));
    stats.clear();
    for (int it = 1; it <= opt.iters; ++it) {
        IterStats s;
        s.iter = it;

        Timer t;
        solve_user_rows(R, 0, d.n_users, m.Q.data(), m.P.data(), k, opt.lambda);
        s.user_step_s = t.seconds();

        t.reset();
        accumulate_item_sums_by_movie(Rt, 0, d.n_items, m.P.data(), k, sums.data());
        solve_items_from_sums(sums.data(), item_counts, 0, d.n_items, m.Q.data(), k, opt.lambda);
        s.item_step_s = t.seconds();

        double sse;
        int64_t cnt;
        squared_error(train, m.P.data(), m.Q.data(), k, sse, cnt);
        s.train_rmse = cnt ? std::sqrt(sse / cnt) : 0.0;
        squared_error(test, m.P.data(), m.Q.data(), k, sse, cnt);
        s.test_rmse = cnt ? std::sqrt(sse / cnt) : 0.0;
        stats.push_back(s);

        if (verbose)
            std::printf("iter %2d  train RMSE %.4f  test RMSE %.4f  user step %.3fs  movie step %.3fs\n", it,
                        s.train_rmse, s.test_rmse, s.user_step_s, s.item_step_s);
    }
    return m;
}

}  // namespace mm
