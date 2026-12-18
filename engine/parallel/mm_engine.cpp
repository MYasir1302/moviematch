// MovieMatch Phase 3: parallel recommendation engine (MPI + OpenMP).
//
// Training runs on N MPI processes, each with T OpenMP threads:
//   mpiexec -n 4 mm_engine train --data ratings.dat --threads 2 [--k 20] [--lambda 0.05]
//           [--iters 10] [--test 0.1] [--seed 42] [--partition ratings|users]
//           [--movie-solve split|all] [--out DIR] [--quiet]
//
// Queries run as one process with T threads (no mpiexec needed):
//   mm_engine recommend --model DIR (--user ID [--data FILE] | [--user ID] --fold-in "ID:STARS,..."
//                       | [--user ID] --fold-in-file PATH)
//                       [--movies FILE] [--top 10] [--threads T]
//   mm_engine similar   --model DIR --data FILE (--user ID | [--user ID] --fold-in "..." |
//                       [--user ID] --fold-in-file PATH)
//                       [--movies FILE] [--top 10] [--neighbours 20] [--threads T]
//
// Exit codes: 0 ok, 1 bad arguments, 2 bad input data, 3 internal error.
#include <cstdint>  // MS-MPI's mpi.h needs the fixed-width types first under MinGW
#include <mpi.h>
#include <omp.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <unordered_map>
#include <sstream>
#include <string>
#include <vector>

#include "mm/als.h"
#include "mm/cli.h"
#include "mm/csr.h"
#include "mm/io.h"
#include "mm/linalg.h"
#include "mm/partition.h"
#include "mm/recommend.h"
#include "mm/timer.h"
#include "omp_als.h"
#include "omp_recommend.h"

namespace {

using mm::Args;
using mm::UsageError;

void print_usage() {
    std::fprintf(stderr,
                 "MovieMatch parallel engine (Phase 3)\n\n"
                 "  mpiexec -n N mm_engine train --data FILE [--threads T] [--k 20] [--lambda 0.05]\n"
                 "        [--iters 10] [--test 0.1] [--seed 42] [--partition ratings|users]\n"
                 "        [--movie-solve split|all] [--out DIR] [--quiet]\n"
                 "  mm_engine recommend --model DIR (--user ID [--data FILE] | [--user ID] --fold-in \"ID:STARS,...\"\n"
                 "        | [--user ID] --fold-in-file PATH)\n"
                 "        [--movies FILE] [--top 10] [--threads T] [--lambda 0.05]\n"
                 "  mm_engine similar   --model DIR --data FILE (--user ID | [--user ID] --fold-in \"...\"\n"
                 "        | [--user ID] --fold-in-file PATH)\n"
                 "        [--movies FILE] [--top 10] [--neighbours 20] [--threads T] [--lambda 0.05]\n");
}

int set_threads(const Args& a) {
    int t = static_cast<int>(mm::to_int(mm::arg(a, "threads", "1"), "threads"));
    if (t < 1 || t > 256) throw UsageError("--threads must be between 1 and 256");
    omp_set_num_threads(t);
    return t;
}

// ---------------------------------------------------------------- training

// Send each process its block of rows of a CSR matrix held by rank 0.
// Row lengths go with one Scatterv, then column indices and ratings with two more.
mm::Csr scatter_csr(const mm::Csr* global, const std::vector<int32_t>& bounds, int32_t n_cols, int rank, int size) {
    std::vector<int> row_counts(size), row_displs(size), nz_counts(size), nz_displs(size);
    std::vector<int> lens;
    if (rank == 0) {
        for (int r = 0; r < size; ++r) {
            int64_t first = global->ptr[bounds[r]], last = global->ptr[bounds[r + 1]];
            if (last > INT_MAX) throw std::runtime_error("too many ratings for one Scatterv (over 2^31)");
            row_counts[r] = bounds[r + 1] - bounds[r];
            row_displs[r] = bounds[r];
            nz_counts[r] = static_cast<int>(last - first);
            nz_displs[r] = static_cast<int>(first);
        }
        lens.resize(static_cast<size_t>(global->n_rows));
        for (int32_t u = 0; u < global->n_rows; ++u) lens[u] = static_cast<int>(global->row_len(u));
    }
    MPI_Bcast(nz_counts.data(), size, MPI_INT, 0, MPI_COMM_WORLD);

    mm::Csr local;
    local.n_rows = bounds[rank + 1] - bounds[rank];
    local.n_cols = n_cols;
    std::vector<int> my_lens(static_cast<size_t>(local.n_rows));
    MPI_Scatterv(rank == 0 ? lens.data() : nullptr, row_counts.data(), row_displs.data(), MPI_INT, my_lens.data(),
                 local.n_rows, MPI_INT, 0, MPI_COMM_WORLD);
    local.ptr.assign(static_cast<size_t>(local.n_rows) + 1, 0);
    for (int32_t u = 0; u < local.n_rows; ++u) local.ptr[u + 1] = local.ptr[u] + my_lens[u];

    int my_nnz = nz_counts[rank];
    local.col.resize(static_cast<size_t>(my_nnz));
    local.val.resize(static_cast<size_t>(my_nnz));
    MPI_Scatterv(rank == 0 ? global->col.data() : nullptr, nz_counts.data(), nz_displs.data(), MPI_INT,
                 local.col.data(), my_nnz, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Scatterv(rank == 0 ? global->val.data() : nullptr, nz_counts.data(), nz_displs.data(), MPI_FLOAT,
                 local.val.data(), my_nnz, MPI_FLOAT, 0, MPI_COMM_WORLD);
    return local;
}

int run_train(const Args& a, int rank, int size) {
    mm::AlsOptions opt;
    std::string data = mm::require_arg(a, "data");
    opt.k = static_cast<int>(mm::to_int(mm::arg(a, "k", "20"), "k"));
    opt.lambda = mm::to_double(mm::arg(a, "lambda", "0.05"), "lambda");
    opt.iters = static_cast<int>(mm::to_int(mm::arg(a, "iters", "10"), "iters"));
    opt.test_frac = mm::to_double(mm::arg(a, "test", "0.1"), "test");
    opt.seed = static_cast<uint64_t>(mm::to_int(mm::arg(a, "seed", "42"), "seed"));
    std::string out = mm::arg(a, "out", "models/parallel");
    std::string partition = mm::arg(a, "partition", "ratings");
    // split: Reduce_scatter the movie sums, each process solves 1/N of the movies,
    //        then Allgatherv of Q.  all: one Allreduce, every process solves every movie.
    std::string movie_solve = mm::arg(a, "movie-solve", "split");
    bool quiet = mm::arg(a, "quiet") == "1";
    int threads = set_threads(a);
    if (opt.k < 1 || opt.k > 256) throw UsageError("--k must be between 1 and 256");
    if (opt.lambda <= 0) throw UsageError("--lambda must be positive");
    if (opt.iters < 1 || opt.iters > 1000) throw UsageError("--iters must be between 1 and 1000");
    if (opt.test_frac < 0 || opt.test_frac >= 0.9) throw UsageError("--test must be in [0, 0.9)");
    if (partition != "ratings" && partition != "users") throw UsageError("--partition must be ratings or users");
    if (movie_solve != "split" && movie_solve != "all") throw UsageError("--movie-solve must be split or all");
    const int k = opt.k;

    // Rank 0 reads the file, splits it exactly as the serial engine does, and builds CSR.
    mm::Dataset d;
    mm::Csr R_all, T_all;
    std::vector<int32_t> bounds(static_cast<size_t>(size) + 1), item_counts;
    int32_t dims[2] = {0, 0};
    int64_t n_train = 0, n_test = 0;
    double load_s = 0;
    int ok = 1;
    std::string load_error;
    if (rank == 0) {
        try {
            mm::Timer t;
            d = mm::load_ratings(data);
            std::vector<mm::Rating> train, test;
            mm::train_test_split(d.ratings, opt.test_frac, opt.seed, d.n_users, d.n_items, train, test);
            n_train = static_cast<int64_t>(train.size());
            n_test = static_cast<int64_t>(test.size());
            R_all = mm::build_csr_by_user(train, d.n_users, d.n_items);
            T_all = mm::build_csr_by_user(test, d.n_users, d.n_items);
            item_counts = mm::column_counts(R_all);
            bounds = partition == "ratings" ? mm::partition_by_ratings(R_all.ptr, size)
                                            : mm::partition_by_users(d.n_users, size);
            dims[0] = d.n_users;
            dims[1] = d.n_items;
            load_s = t.seconds();
        } catch (const std::exception& e) {
            ok = 0;
            load_error = e.what();
        }
    }
    MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!ok) {
        if (rank == 0) std::fprintf(stderr, "error: %s\n", load_error.c_str());
        return 2;
    }

    // Distribute sizes, the partition and the per-movie rating counts, then the user blocks.
    double setup_start = MPI_Wtime();
    MPI_Bcast(dims, 2, MPI_INT, 0, MPI_COMM_WORLD);
    const int32_t n_users = dims[0], n_items = dims[1];
    MPI_Bcast(bounds.data(), size + 1, MPI_INT, 0, MPI_COMM_WORLD);
    item_counts.resize(static_cast<size_t>(n_items));
    MPI_Bcast(item_counts.data(), n_items, MPI_INT, 0, MPI_COMM_WORLD);
    mm::Csr R = scatter_csr(rank == 0 ? &R_all : nullptr, bounds, n_items, rank, size);
    mm::Csr T = scatter_csr(rank == 0 ? &T_all : nullptr, bounds, n_items, rank, size);
    if (rank == 0) {
        R_all = mm::Csr();  // rank 0 keeps only its own block from here on
        T_all = mm::Csr();
    }
    double setup_s = MPI_Wtime() - setup_start;

    // Ratings per process, to report how even the partition is.
    long long my_nnz = R.nnz();
    std::vector<long long> rank_nnz(static_cast<size_t>(size));
    MPI_Gather(&my_nnz, 1, MPI_LONG_LONG, rank_nnz.data(), 1, MPI_LONG_LONG, 0, MPI_COMM_WORLD);
    if (rank == 0 && !quiet) {
        long long mx = *std::max_element(rank_nnz.begin(), rank_nnz.end()), sum = 0;
        for (long long v : rank_nnz) sum += v;
        std::printf("%d processes x %d threads, partition by %s, movie solve %s: ratings per process max %lld, "
                    "average %.0f (imbalance %.1f%%)\n",
                    size, threads, partition.c_str(), movie_solve.c_str(), mx, double(sum) / size,
                    100.0 * (mx * size / double(sum) - 1));
    }

    // Every process starts from the same Q (same seed); P rows are local.
    std::vector<double> Q, P(static_cast<size_t>(R.n_rows) * k, 0.0);
    mm::init_item_factors(Q, n_items, k, opt.seed);
    mm::Csr Rt = mm::transpose(R);  // movie-major copy of this process's block, built once
    std::vector<double> sums(static_cast<size_t>(n_items) * mm::item_stride(k));
    const int n_sums = static_cast<int>(sums.size());

    // Split mode: process r solves movies [ib[r], ib[r+1]).
    const int stride = mm::item_stride(k);
    std::vector<int32_t> ib = mm::partition_by_users(n_items, size);
    std::vector<int> sum_counts(size), q_counts(size), q_displs(size);
    for (int r = 0; r < size; ++r) {
        sum_counts[r] = (ib[r + 1] - ib[r]) * stride;
        q_counts[r] = (ib[r + 1] - ib[r]) * k;
        q_displs[r] = ib[r] * k;
    }
    std::vector<double> my_sums(static_cast<size_t>(std::max(sum_counts[rank], 1)));

    std::vector<mm::IterStats> stats;
    double my_compute = 0;
    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();
    for (int it = 1; it <= opt.iters; ++it) {
        mm::IterStats s;
        s.iter = it;

        double t = MPI_Wtime();
        mm::omp_user_step(R, Q.data(), P.data(), k, opt.lambda);  // no communication
        s.user_step_s = MPI_Wtime() - t;

        t = MPI_Wtime();
        double* buf = sums.data();
        mm::omp_accumulate_by_movie(Rt, P.data(), k, buf);
        double acc_s = MPI_Wtime() - t;

        if (movie_solve == "all") {
            t = MPI_Wtime();
            MPI_Allreduce(MPI_IN_PLACE, buf, n_sums, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            s.comm_s = MPI_Wtime() - t;

            t = MPI_Wtime();
            mm::omp_solve_items(buf, item_counts, 0, n_items, Q.data(), k, opt.lambda);
            s.item_step_s = acc_s + (MPI_Wtime() - t);
        } else {
            // Each process receives the summed rows of its own movies only.
            t = MPI_Wtime();
            MPI_Reduce_scatter(buf, my_sums.data(), sum_counts.data(), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            s.comm_s = MPI_Wtime() - t;

            t = MPI_Wtime();
            mm::omp_solve_items(my_sums.data(), item_counts, ib[rank], ib[rank + 1], Q.data(), k, opt.lambda);
            s.item_step_s = acc_s + (MPI_Wtime() - t);

            // Share the new movie factors: k doubles per movie instead of 230.
            t = MPI_Wtime();
            MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, Q.data(), q_counts.data(), q_displs.data(), MPI_DOUBLE,
                           MPI_COMM_WORLD);
            s.comm_s += MPI_Wtime() - t;
        }

        // Global train and test RMSE: local sums, one small Allreduce.
        t = MPI_Wtime();
        double e[4];
        mm::omp_csr_squared_error(R, P.data(), Q.data(), k, e[0], e[1]);
        mm::omp_csr_squared_error(T, P.data(), Q.data(), k, e[2], e[3]);
        double eval_s = MPI_Wtime() - t;
        t = MPI_Wtime();
        MPI_Allreduce(MPI_IN_PLACE, e, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        s.comm_s += MPI_Wtime() - t;
        s.train_rmse = e[1] > 0 ? std::sqrt(e[0] / e[1]) : 0;
        s.test_rmse = e[3] > 0 ? std::sqrt(e[2] / e[3]) : 0;
        my_compute += s.user_step_s + s.item_step_s + eval_s;
        stats.push_back(s);

        if (rank == 0 && !quiet)
            std::printf("iter %2d  train RMSE %.4f  test RMSE %.4f  user step %.3fs  movie step %.3fs  "
                        "comm %.3fs\n",
                        it, s.train_rmse, s.test_rmse, s.user_step_s, s.item_step_s, s.comm_s);
        if (rank == 0) std::fflush(stdout);  // the web app reads progress line by line through a pipe
    }
    double total_s = MPI_Wtime() - t_start;

    // Slowest and fastest process: the gap is time lost to load imbalance.
    double compute_max = 0, compute_min = 0;
    MPI_Reduce(&my_compute, &compute_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&my_compute, &compute_min, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);

    // Collect all user factors on rank 0.
    std::vector<int> counts(size), displs(size);
    for (int r = 0; r < size; ++r) {
        counts[r] = (bounds[r + 1] - bounds[r]) * k;
        displs[r] = bounds[r] * k;
    }
    std::vector<double> P_all;
    if (rank == 0) P_all.resize(static_cast<size_t>(n_users) * k);
    MPI_Gatherv(P.data(), static_cast<int>(P.size()), MPI_DOUBLE, rank == 0 ? P_all.data() : nullptr,
                counts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        mm::Model m;
        m.k = k;
        m.n_users = n_users;
        m.n_items = n_items;
        m.P = std::move(P_all);
        m.Q = std::move(Q);
        m.user_ids = d.user_ids;
        m.item_ids = d.item_ids;
        mm::save_model(m, out);

        std::ostringstream extra;
        extra.setf(std::ios::fixed);
        extra.precision(6);
        extra << "  \"partition\": \"" << partition << "\",\n";
        extra << "  \"movie_solve\": \"" << movie_solve << "\",\n";
        extra << "  \"load_s\": " << load_s << ",\n  \"setup_s\": " << setup_s << ",\n";
        extra << "  \"rank_compute_max_s\": " << compute_max << ",\n  \"rank_compute_min_s\": " << compute_min << ",\n";
        extra << "  \"rank_ratings\": [";
        for (int r = 0; r < size; ++r) extra << (r ? ", " : "") << rank_nnz[r];
        extra << "],\n";
        mm::write_log_json((std::filesystem::path(out) / "log.json").string(), "mpi+openmp", opt, d, n_train, n_test,
                           size, threads, stats, total_s, extra.str());
        double comm = 0;
        for (const auto& s : stats) comm += s.comm_s;
        std::printf("training %.3fs on %d x %d (communication %.3fs, setup %.3fs), final test RMSE %.4f, model in %s\n",
                    total_s, size, threads, comm, setup_s, stats.back().test_rmse, out.c_str());
    }
    return 0;
}

// ----------------------------------------------------------------- queries

// Parse "ID:STARS,ID:STARS" (commas, spaces or new lines between entries).
std::vector<std::pair<int64_t, float>> parse_fold_in(std::string s) {
    for (char& c : s)
        if (c == '\n' || c == '\r' || c == ' ' || c == '\t') c = ',';
    std::vector<std::pair<int64_t, float>> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        size_t colon = item.find(':');
        if (colon == std::string::npos) throw UsageError("fold-in entries must look like MOVIE_ID:STARS");
        int64_t id = mm::to_int(item.substr(0, colon), "fold-in");
        double r = mm::to_double(item.substr(colon + 1), "fold-in");
        if (r < 0.5 || r > 5.0) throw UsageError("fold-in stars must be between 0.5 and 5");
        out.emplace_back(id, static_cast<float>(r));
    }
    if (out.empty()) throw UsageError("the fold-in ratings are empty");
    return out;
}

// Fold-in ratings from --fold-in "..." or from --fold-in-file PATH (for users
// with many ratings: a Windows command line holds at most 32,767 characters).
std::string fold_in_text(const Args& a) {
    std::string inline_text = mm::arg(a, "fold-in"), path = mm::arg(a, "fold-in-file");
    if (!inline_text.empty() && !path.empty()) throw UsageError("give --fold-in or --fold-in-file, not both");
    if (path.empty()) return inline_text;
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open fold-in file: " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// Who the query is for: their factors, the movies to hide, and a JSON header.
struct QueryUser {
    std::vector<double> p;
    std::vector<char> exclude;
    int32_t row = -1;                               // model row of this user, -1 if not in the model
    std::vector<std::pair<int32_t, float>> known;   // fold-in ratings (model item rows)
    std::string header;
};

// --user ID alone: factors from the trained model.
// --fold-in / --fold-in-file: factors from these ratings with Q fixed; adding
// --user ID as well (the web app does this) marks who it is, so the user is
// not counted as their own neighbour.
QueryUser resolve_user(const Args& a, const mm::Model& m, const mm::Dataset* d) {
    QueryUser q;
    q.exclude.assign(static_cast<size_t>(m.n_items), 0);
    std::unordered_map<int64_t, int32_t> item_row;
    for (int32_t i = 0; i < m.n_items; ++i) item_row[m.item_ids[i]] = i;
    double lambda = mm::to_double(mm::arg(a, "lambda", "0.05"), "lambda");

    std::string user = mm::arg(a, "user");
    std::string fold = fold_in_text(a);
    if (user.empty() && fold.empty()) throw UsageError("give --user, --fold-in or --fold-in-file");
    int64_t raw_user = 0;
    if (!user.empty()) {
        raw_user = mm::to_int(user, "user");
        auto it = std::find(m.user_ids.begin(), m.user_ids.end(), raw_user);
        if (it != m.user_ids.end()) q.row = static_cast<int32_t>(it - m.user_ids.begin());
    }

    if (fold.empty()) {
        if (q.row < 0)
            throw std::runtime_error("user " + user + " is not in this model; give their ratings with --fold-in-file");
        q.p.assign(m.P.begin() + static_cast<std::ptrdiff_t>(q.row) * m.k,
                   m.P.begin() + static_cast<std::ptrdiff_t>(q.row + 1) * m.k);
        if (d) {
            auto u = d->user_index.find(raw_user);
            if (u != d->user_index.end())
                for (const mm::Rating& x : d->ratings)
                    if (x.u == u->second) {
                        auto r = item_row.find(d->item_ids[x.i]);
                        if (r != item_row.end()) q.exclude[r->second] = 1;
                    }
        }
        q.header = "\"user\": " + user + ", \"mode\": \"trained\"";
        return q;
    }

    int skipped = 0;
    for (const auto& x : parse_fold_in(fold)) {
        auto r = item_row.find(x.first);
        if (r == item_row.end()) { ++skipped; continue; }
        q.known.emplace_back(r->second, x.second);
        q.exclude[r->second] = 1;
    }
    if (q.known.empty()) throw std::runtime_error("none of the fold-in movies are in this model");
    q.p = mm::fold_in_user(m, q.known, lambda);
    q.header = std::string("\"user\": ") + (user.empty() ? "null" : user) + ", \"mode\": \"fold-in\", \"used_ratings\": " +
               std::to_string(q.known.size()) + ", \"unknown_movies\": " + std::to_string(skipped);
    return q;
}

std::string title_json(const std::unordered_map<int64_t, std::string>& titles, int64_t raw) {
    auto t = titles.find(raw);
    return t == titles.end() ? "null" : "\"" + mm::json_escape(t->second) + "\"";
}

// For "because you liked ...": among the user's movies rated 4 or more, the one
// whose factor vector is most similar (cosine) to the recommended movie's. -1 if none.
int32_t closest_liked(const mm::Model& m, const std::vector<std::pair<int32_t, float>>& known, int32_t item) {
    const int k = m.k;
    const double* q = &m.Q[static_cast<size_t>(item) * k];
    double qn = std::sqrt(mm::dot(q, q, k)), best = -2.0;
    int32_t pick = -1;
    for (const auto& x : known) {
        if (x.second < 4.0f) continue;
        const double* o = &m.Q[static_cast<size_t>(x.first) * k];
        double on = std::sqrt(mm::dot(o, o, k));
        if (qn == 0 || on == 0) continue;
        double c = mm::dot(q, o, k) / (qn * on);
        if (c > best) { best = c; pick = x.first; }
    }
    return pick;
}

int run_recommend(const Args& a) {
    set_threads(a);
    mm::Model m = mm::load_model(mm::require_arg(a, "model"));
    int top = static_cast<int>(mm::to_int(mm::arg(a, "top", "10"), "top"));
    if (top < 1 || top > 1000) throw UsageError("--top must be between 1 and 1000");
    auto titles = mm::load_movie_titles(mm::arg(a, "movies"));
    std::string data = mm::arg(a, "data");
    mm::Dataset d;
    if (!data.empty()) d = mm::load_ratings(data);
    QueryUser q = resolve_user(a, m, data.empty() ? nullptr : &d);

    std::vector<mm::Scored> best = mm::omp_top_n(m, q.p.data(), q.exclude, top);
    std::printf("{%s, \"items\": [", q.header.c_str());
    for (size_t j = 0; j < best.size(); ++j) {
        int64_t raw = m.item_ids[best[j].item];
        int32_t why = closest_liked(m, q.known, best[j].item);
        std::string because = why < 0 ? "null" : std::to_string(static_cast<long long>(m.item_ids[why]));
        std::printf("%s\n  {\"movie\": %lld, \"score\": %.4f, \"because\": %s, \"title\": %s}", j ? "," : "",
                    static_cast<long long>(raw), best[j].score, because.c_str(), title_json(titles, raw).c_str());
    }
    std::printf("\n]}\n");
    return 0;
}

int run_similar(const Args& a) {
    set_threads(a);
    mm::Model m = mm::load_model(mm::require_arg(a, "model"));
    int top = static_cast<int>(mm::to_int(mm::arg(a, "top", "10"), "top"));
    int nb = static_cast<int>(mm::to_int(mm::arg(a, "neighbours", "20"), "neighbours"));
    if (top < 1 || top > 1000) throw UsageError("--top must be between 1 and 1000");
    if (nb < 1 || nb > 1000) throw UsageError("--neighbours must be between 1 and 1000");
    auto titles = mm::load_movie_titles(mm::arg(a, "movies"));
    mm::Dataset d = mm::load_ratings(mm::require_arg(a, "data"));
    QueryUser q = resolve_user(a, m, &d);

    std::vector<mm::Scored> neighbours = mm::omp_nearest_users(m, q.p.data(), q.row, nb);
    std::vector<mm::LikedItem> liked = mm::liked_by_neighbours(m, d, neighbours, q.exclude, top);
    std::printf("{%s, \"neighbours\": %zu, \"items\": [", q.header.c_str(), neighbours.size());
    for (size_t j = 0; j < liked.size(); ++j) {
        int64_t raw = m.item_ids[liked[j].item];
        std::printf("%s\n  {\"movie\": %lld, \"fans\": %d, \"avg\": %.3f, \"title\": %s}", j ? "," : "",
                    static_cast<long long>(raw), liked[j].fans, liked[j].avg, title_json(titles, raw).c_str());
    }
    std::printf("\n]}\n");
    return 0;
}

int report(const std::exception& e, bool usage, bool print) {
    if (print) {
        std::fprintf(stderr, "error: %s\n", e.what());
        if (usage) {
            std::fprintf(stderr, "\n");
            print_usage();
        }
    }
    return usage ? 1 : 2;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }
    std::string cmd = argv[1];

    if (cmd == "train") {
        int provided = 0, rank = 0, size = 1, rc = 0;
        MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);
        try {
            rc = run_train(mm::parse_args(argc, argv, 2), rank, size);
        } catch (const UsageError& e) {
            rc = report(e, true, rank == 0);  // every rank sees the same bad arguments
        } catch (const std::exception& e) {
            // A failure on one rank after the data is distributed cannot be recovered.
            std::fprintf(stderr, "error on rank %d: %s\n", rank, e.what());
            MPI_Abort(MPI_COMM_WORLD, 3);
        }
        MPI_Finalize();
        return rc;
    }

    try {
        if (cmd == "recommend") return run_recommend(mm::parse_args(argc, argv, 2));
        if (cmd == "similar") return run_similar(mm::parse_args(argc, argv, 2));
        if (cmd == "help" || cmd == "--help" || cmd == "-h") {
            print_usage();
            return 0;
        }
        throw UsageError("unknown command: " + cmd);
    } catch (const UsageError& e) {
        return report(e, true, true);
    } catch (const std::runtime_error& e) {
        return report(e, false, true);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "internal error: %s\n", e.what());
        return 3;
    }
}
