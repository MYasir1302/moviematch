// MovieMatch engine unit tests (no framework needed). Run: test_engine
// Exit code 0 means every check passed.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <functional>
#include <string>
#include <vector>

#include "mm/als.h"
#include "mm/csr.h"
#include "mm/io.h"
#include "mm/linalg.h"
#include "mm/partition.h"
#include "mm/recommend.h"
#include "mm/rng.h"

namespace fs = std::filesystem;

static int g_checks = 0;
static int g_failed = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_failed;                                                          \
            std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
        }                                                                        \
    } while (0)

#define CHECK_NEAR(a, b, tol) CHECK(std::fabs((a) - (b)) <= (tol))

static bool throws(const std::function<void()>& f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

static fs::path temp_dir() {
    auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    fs::path p = fs::temp_directory_path() / ("mm_test_" + std::to_string(stamp));
    fs::create_directories(p);
    return p;
}

static void write_file(const fs::path& p, const std::string& text) {
    std::ofstream f(p, std::ios::binary);
    f << text;
}

// Low-rank ratings: r = 3 + u . v (clamped), with a fixed seed.
static mm::Dataset make_low_rank(int n_users, int n_items, int rank, double density, uint64_t seed) {
    mm::Rng rng(seed);
    std::vector<double> U(static_cast<size_t>(n_users) * rank), V(static_cast<size_t>(n_items) * rank);
    for (double& x : U) x = (rng.uniform() - 0.5) * 2.0;
    for (double& x : V) x = (rng.uniform() - 0.5) * 2.0;
    mm::Dataset d;
    d.n_users = n_users;
    d.n_items = n_items;
    for (int u = 0; u < n_users; ++u) { d.user_ids.push_back(u + 1); d.user_index[u + 1] = u; }
    for (int i = 0; i < n_items; ++i) { d.item_ids.push_back(i + 1); d.item_index[i + 1] = i; }
    for (int u = 0; u < n_users; ++u)
        for (int i = 0; i < n_items; ++i) {
            if (rng.uniform() >= density) continue;
            double r = 3.0 + mm::dot(&U[static_cast<size_t>(u) * rank], &V[static_cast<size_t>(i) * rank], rank);
            r = std::fmin(5.0, std::fmax(0.5, r));
            d.ratings.push_back({u, i, static_cast<float>(r)});
        }
    return d;
}

static void test_cholesky() {
    std::printf("cholesky\n");
    double A[9] = {4, 2, 0, 2, 5, 1, 0, 1, 3};
    double x_true[3] = {1, -2, 3};
    double b[3];
    for (int i = 0; i < 3; ++i) b[i] = A[i * 3] * x_true[0] + A[i * 3 + 1] * x_true[1] + A[i * 3 + 2] * x_true[2];
    CHECK(mm::cholesky_solve(A, b, 3));
    for (int i = 0; i < 3; ++i) CHECK_NEAR(b[i], x_true[i], 1e-12);

    double bad[4] = {1, 2, 2, 1};  // eigenvalues 3 and -1: not positive definite
    double bb[2] = {1, 1};
    CHECK(!mm::cholesky_solve(bad, bb, 2));
}

static void test_csr() {
    std::printf("csr\n");
    std::vector<mm::Rating> r = {{1, 2, 4.f}, {0, 1, 3.f}, {1, 0, 5.f}, {0, 2, 1.f}, {2, 2, 2.f}};
    mm::Csr m = mm::build_csr_by_user(r, 3, 3);
    CHECK(m.nnz() == 5);
    CHECK(m.ptr[0] == 0 && m.ptr[1] == 2 && m.ptr[2] == 4 && m.ptr[3] == 5);
    CHECK(m.row_len(2) == 1 && m.col[4] == 2 && m.val[4] == 2.f);
    auto c = mm::column_counts(m);
    CHECK(c[0] == 1 && c[1] == 1 && c[2] == 3);
    std::vector<mm::Rating> out_of_range = {{3, 0, 4.f}};
    CHECK(throws([&] { mm::build_csr_by_user(out_of_range, 3, 3); }));
}

static void test_loader(const fs::path& dir) {
    std::printf("loader\n");
    write_file(dir / "a.dat", "1::10::5::978300760\r\n1::20::3::978302109\r\n2::10::4::978301968\r\n");
    write_file(dir / "b.data", "1\t10\t5\t881250949\n1\t20\t3\t891717742\n2\t10\t4\t878887116\n");
    write_file(dir / "c.csv", "userId,movieId,rating,timestamp\n1,10,5.0,964982703\n1,20,3.0,964981247\n2,10,4.0,964982224\n");
    for (const char* name : {"a.dat", "b.data", "c.csv"}) {
        mm::Dataset d = mm::load_ratings((dir / name).string());
        CHECK(d.n_users == 2 && d.n_items == 2 && d.ratings.size() == 3);
        CHECK(d.user_ids[0] == 1 && d.item_ids[1] == 20);
        CHECK(d.ratings[2].u == 1 && d.ratings[2].i == 0 && d.ratings[2].r == 4.f);
    }
    write_file(dir / "bad_rating.csv", "1,10,7.0,0\n");
    CHECK(throws([&] { mm::load_ratings((dir / "bad_rating.csv").string()); }));
    write_file(dir / "bad_line.csv", "1,10,5.0,0\n2,abc,4.0,0\n");
    CHECK(throws([&] { mm::load_ratings((dir / "bad_line.csv").string()); }));
    write_file(dir / "empty.csv", "userId,movieId,rating,timestamp\n");
    CHECK(throws([&] { mm::load_ratings((dir / "empty.csv").string()); }));
    CHECK(throws([&] { mm::load_ratings((dir / "missing.csv").string()); }));

    write_file(dir / "movies.csv", "movieId,title,genres\n10,\"Matrix, The (1999)\",Sci-Fi\n20,Heat (1995),Crime\n");
    auto t = mm::load_movie_titles((dir / "movies.csv").string());
    CHECK(t[10] == "Matrix, The (1999)" && t[20] == "Heat (1995)");
    write_file(dir / "movies.dat", "10::Toy Story (1995)::Animation\n");
    CHECK(mm::load_movie_titles((dir / "movies.dat").string())[10] == "Toy Story (1995)");
}

static void test_split() {
    std::printf("split\n");
    mm::Dataset d = make_low_rank(60, 90, 3, 0.3, 11);
    std::vector<mm::Rating> tr, te, tr2, te2;
    mm::train_test_split(d.ratings, 0.2, 5, d.n_users, d.n_items, tr, te);
    CHECK(tr.size() + te.size() == d.ratings.size());
    CHECK(te.size() > d.ratings.size() / 10);
    std::vector<int> ut(d.n_users, 0), it(d.n_items, 0);
    for (auto& x : tr) { ut[x.u]++; it[x.i]++; }
    bool covered = true;
    for (auto& x : te) covered = covered && ut[x.u] > 0 && it[x.i] > 0;
    CHECK(covered);
    mm::train_test_split(d.ratings, 0.2, 5, d.n_users, d.n_items, tr2, te2);
    CHECK(te2.size() == te.size() && te2[0].u == te[0].u && te2[0].i == te[0].i);
}

static void test_item_sums_split_by_rows() {
    // The Allreduce in Phase 3 relies on this: summing per-block movie sums
    // gives exactly the sums of one pass over all users.
    std::printf("movie sums add up across user blocks\n");
    mm::Dataset d = make_low_rank(50, 40, 3, 0.4, 3);
    mm::Csr R = mm::build_csr_by_user(d.ratings, d.n_users, d.n_items);
    const int k = 4;
    std::vector<double> P(static_cast<size_t>(d.n_users) * k), Q;
    mm::init_item_factors(Q, d.n_items, k, 1);
    mm::solve_user_rows(R, 0, d.n_users, Q.data(), P.data(), k, 0.05);

    size_t n = static_cast<size_t>(d.n_items) * mm::item_stride(k);
    std::vector<double> whole(n, 0.0), a(n, 0.0), b(n, 0.0);
    mm::accumulate_item_sums(R, 0, d.n_users, P.data(), k, whole.data());
    int split = 17;
    mm::accumulate_item_sums(R, 0, split, P.data(), k, a.data());
    mm::accumulate_item_sums(R, split, d.n_users, P.data() + static_cast<size_t>(split) * k, k, b.data());
    double max_diff = 0;
    for (size_t j = 0; j < n; ++j) max_diff = std::fmax(max_diff, std::fabs(whole[j] - (a[j] + b[j])));
    CHECK(max_diff < 1e-9);

    // Movie-by-movie sums (used for speed) equal the rating-by-rating sums.
    mm::Csr Rt = mm::transpose(R);
    CHECK(Rt.n_rows == d.n_items && Rt.nnz() == R.nnz());
    std::vector<double> by_movie(n, -1.0);  // overwritten, so stale values must not survive
    mm::accumulate_item_sums_by_movie(Rt, 0, d.n_items, P.data(), k, by_movie.data());
    double mm_diff = 0;
    for (size_t j = 0; j < n; ++j) mm_diff = std::fmax(mm_diff, std::fabs(whole[j] - by_movie[j]));
    CHECK(mm_diff < 1e-9);
    // A sub-range of movies writes only its own rows.
    int mb = 10, me = 25;
    std::vector<double> part(static_cast<size_t>(me - mb) * mm::item_stride(k));
    mm::accumulate_item_sums_by_movie(Rt, mb, me, P.data(), k, part.data());
    double part_diff = 0;
    for (size_t j = 0; j < part.size(); ++j)
        part_diff = std::fmax(part_diff, std::fabs(part[j] - whole[static_cast<size_t>(mb) * mm::item_stride(k) + j]));
    CHECK(part_diff < 1e-9);

    // The user step on a block equals the same rows of a full user step.
    std::vector<double> Pb(static_cast<size_t>(d.n_users - split) * k);
    mm::solve_user_rows(R, split, d.n_users, Q.data(), Pb.data(), k, 0.05);
    double pd = 0;
    for (size_t j = 0; j < Pb.size(); ++j) pd = std::fmax(pd, std::fabs(Pb[j] - P[static_cast<size_t>(split) * k + j]));
    CHECK(pd == 0.0);
}

static void test_als_converges() {
    std::printf("ALS learns low-rank data\n");
    mm::Dataset d = make_low_rank(120, 150, 3, 0.35, 21);
    std::vector<mm::Rating> tr, te;
    mm::train_test_split(d.ratings, 0.1, 42, d.n_users, d.n_items, tr, te);
    mm::AlsOptions opt;
    opt.k = 6;
    opt.lambda = 0.01;
    opt.iters = 15;
    std::vector<mm::IterStats> s1, s2;
    mm::Model m1 = mm::train_als_serial(d, tr, te, opt, s1, false);
    std::printf("  test RMSE: iter 1 %.4f -> iter %d %.4f\n", s1.front().test_rmse, opt.iters, s1.back().test_rmse);
    CHECK(s1.back().train_rmse < s1.front().train_rmse);
    CHECK(s1.back().train_rmse < 0.15);
    CHECK(s1.back().test_rmse < 0.30);

    // Same seed, same data: bit-identical result.
    mm::Model m2 = mm::train_als_serial(d, tr, te, opt, s2, false);
    CHECK(s2.back().test_rmse == s1.back().test_rmse);
    CHECK(m1.Q == m2.Q);

    // Invalid settings are rejected.
    mm::AlsOptions bad = opt;
    bad.lambda = 0;
    CHECK(throws([&] { mm::train_als_serial(d, tr, te, bad, s2, false); }));
}

static void test_recommend_and_model_files(const fs::path& dir) {
    std::printf("recommend, fold-in, model files\n");
    mm::Dataset d = make_low_rank(40, 60, 2, 0.4, 8);
    std::vector<mm::Rating> tr, te;
    mm::train_test_split(d.ratings, 0.1, 1, d.n_users, d.n_items, tr, te);
    mm::AlsOptions opt;
    opt.k = 4;
    opt.iters = 5;
    std::vector<mm::IterStats> st;
    mm::Model m = mm::train_als_serial(d, tr, te, opt, st, false);

    std::vector<char> exclude(static_cast<size_t>(m.n_items), 0);
    exclude[0] = exclude[1] = 1;
    auto best = mm::top_n(m, m.P.data(), exclude, 10);
    CHECK(best.size() == 10);
    bool sorted = true, skips = true;
    for (size_t j = 0; j < best.size(); ++j) {
        if (j && best[j].score > best[j - 1].score) sorted = false;
        if (best[j].item == 0 || best[j].item == 1) skips = false;
    }
    CHECK(sorted && skips);

    // Fold-in of user 0's train ratings equals the user step for that row with the final Q.
    std::vector<std::pair<int32_t, float>> mine;
    std::vector<mm::Rating> mine_r;
    for (auto& x : tr)
        if (x.u == 0) { mine.emplace_back(x.i, x.r); mine_r.push_back({0, x.i, x.r}); }
    auto p = mm::fold_in_user(m, mine, opt.lambda);
    mm::Csr one = mm::build_csr_by_user(mine_r, 1, m.n_items);
    std::vector<double> p2(static_cast<size_t>(m.k));
    mm::solve_user_rows(one, 0, 1, m.Q.data(), p2.data(), m.k, opt.lambda);
    double diff = 0;
    for (int f = 0; f < m.k; ++f) diff = std::fmax(diff, std::fabs(p[f] - p2[f]));
    CHECK(diff < 1e-12);

    mm::save_model(m, (dir / "model").string());
    mm::Model back = mm::load_model((dir / "model").string());
    CHECK(back.k == m.k && back.P == m.P && back.Q == m.Q && back.item_ids == m.item_ids);
    write_file(dir / "model" / "Q.bin", "nope");
    CHECK(throws([&] { mm::load_model((dir / "model").string()); }));
}

static void test_partition() {
    std::printf("partition\n");
    // 6 users holding 1, 1, 1, 1, 8 and 4 ratings (16 in all).
    std::vector<int64_t> ptr = {0, 1, 2, 3, 4, 12, 16};
    auto b = mm::partition_by_ratings(ptr, 2);
    CHECK(b.size() == 3 && b[0] == 0 && b[2] == 6);
    // The heavy user (8 ratings) cannot be split, so the best largest part holds 12.
    CHECK(std::max(ptr[b[1]] - ptr[0], ptr[6] - ptr[b[1]]) == 12);
    auto u = mm::partition_by_users(6, 4);
    CHECK(u[0] == 0 && u[1] == 1 && u[2] == 3 && u[3] == 4 && u[4] == 6);
    // More parts than users still gives valid, ordered boundaries.
    auto many = mm::partition_by_ratings(ptr, 8);
    bool ordered = many.front() == 0 && many.back() == 6;
    for (size_t j = 1; j < many.size(); ++j) ordered = ordered && many[j] >= many[j - 1];
    CHECK(ordered);
    // Every part non-empty when there are enough users.
    auto three = mm::partition_by_ratings(ptr, 3);
    CHECK(three[1] > 0 && three[2] > three[1] && three[3] == 6);

    // On skewed data, splitting by ratings is more even than splitting by users.
    mm::Dataset d = make_low_rank(200, 100, 2, 0.0, 1);
    mm::Rng rng(3);
    for (int uu = 0; uu < 200; ++uu) {
        int n = uu < 20 ? 80 : 5;  // 20 heavy users
        for (int j = 0; j < n; ++j) d.ratings.push_back({uu, static_cast<int32_t>(rng.below(100)), 3.f});
    }
    mm::Csr R = mm::build_csr_by_user(d.ratings, 200, 100);
    auto worst = [&](const std::vector<int32_t>& bb) {
        int64_t mx = 0;
        for (size_t r = 0; r + 1 < bb.size(); ++r) mx = std::max(mx, R.ptr[bb[r + 1]] - R.ptr[bb[r]]);
        return mx;
    };
    CHECK(worst(mm::partition_by_ratings(R.ptr, 4)) < worst(mm::partition_by_users(200, 4)));
}

int main() {
    fs::path dir = temp_dir();
    test_cholesky();
    test_csr();
    test_loader(dir);
    test_split();
    test_partition();
    test_item_sums_split_by_rows();
    test_als_converges();
    test_recommend_and_model_files(dir);
    std::error_code ec;
    fs::remove_all(dir, ec);
    std::printf("\n%d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
