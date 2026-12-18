// MovieMatch Phase 2: serial prototype of the recommendation engine.
//
//   mm_serial info      --data ratings.csv
//   mm_serial train     --data ratings.csv [--k 20] [--lambda 0.05] [--iters 10]
//                       [--test 0.1] [--seed 42] [--out models/serial]
//   mm_serial recommend --model models/serial --user 42 [--data ratings.csv]
//                       [--movies movies.csv] [--top 10]
//   mm_serial recommend --model models/serial --fold-in "1:5,260:4.5,1196:5"
//                       [--movies movies.csv] [--top 10] [--lambda 0.05]
//
// Exit codes: 0 ok, 1 bad arguments, 2 bad input data, 3 internal error.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "mm/als.h"
#include "mm/io.h"
#include "mm/recommend.h"
#include "mm/timer.h"

namespace {

struct UsageError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

void print_usage() {
    std::fprintf(stderr,
                 "MovieMatch serial engine (Phase 2 prototype)\n\n"
                 "  mm_serial info      --data FILE\n"
                 "  mm_serial train     --data FILE [--k 20] [--lambda 0.05] [--iters 10]\n"
                 "                      [--test 0.1] [--seed 42] [--out DIR] [--quiet]\n"
                 "  mm_serial recommend --model DIR (--user ID [--data FILE] | --fold-in \"ID:STARS,...\")\n"
                 "                      [--movies FILE] [--top 10] [--lambda 0.05]\n\n"
                 "FILE may be MovieLens ratings.dat (ml-1m, ml-10m), u.data (ml-100k) or ratings.csv.\n");
}

// Parse "--key value" pairs; flags without a value are stored as "1".
std::map<std::string, std::string> parse_args(int argc, char** argv, int start) {
    std::map<std::string, std::string> a;
    for (int j = start; j < argc; ++j) {
        std::string key = argv[j];
        if (key.rfind("--", 0) != 0) throw UsageError("unexpected argument: " + key);
        key = key.substr(2);
        if (key == "quiet") {
            a[key] = "1";
            continue;
        }
        if (j + 1 >= argc) throw UsageError("missing value for --" + key);
        a[key] = argv[++j];
    }
    return a;
}

std::string get(const std::map<std::string, std::string>& a, const std::string& key, const std::string& def = "") {
    auto it = a.find(key);
    return it == a.end() ? def : it->second;
}

std::string require(const std::map<std::string, std::string>& a, const std::string& key) {
    std::string v = get(a, key);
    if (v.empty()) throw UsageError("--" + key + " is required");
    return v;
}

long long to_int(const std::string& s, const std::string& name) {
    char* end = nullptr;
    long long v = std::strtoll(s.c_str(), &end, 10);
    if (s.empty() || *end != '\0') throw UsageError("--" + name + " must be an integer, got '" + s + "'");
    return v;
}

double to_double(const std::string& s, const std::string& name) {
    char* end = nullptr;
    double v = std::strtod(s.c_str(), &end);
    if (s.empty() || *end != '\0') throw UsageError("--" + name + " must be a number, got '" + s + "'");
    return v;
}

int cmd_info(const std::map<std::string, std::string>& a) {
    mm::Dataset d = mm::load_ratings(require(a, "data"));
    std::vector<int64_t> per_user(static_cast<size_t>(d.n_users), 0), per_item(static_cast<size_t>(d.n_items), 0);
    double sum = 0;
    for (const mm::Rating& x : d.ratings) {
        per_user[x.u]++;
        per_item[x.i]++;
        sum += x.r;
    }
    std::sort(per_user.begin(), per_user.end());
    std::sort(per_item.begin(), per_item.end());
    double density = static_cast<double>(d.ratings.size()) / (static_cast<double>(d.n_users) * d.n_items);
    std::printf("users           %d\n", d.n_users);
    std::printf("movies          %d\n", d.n_items);
    std::printf("ratings         %zu\n", d.ratings.size());
    std::printf("filled cells    %.3f%% (empty %.3f%%)\n", 100 * density, 100 * (1 - density));
    std::printf("mean rating     %.3f\n", sum / static_cast<double>(d.ratings.size()));
    std::printf("ratings/user    min %lld  median %lld  max %lld\n", static_cast<long long>(per_user.front()),
                static_cast<long long>(per_user[per_user.size() / 2]), static_cast<long long>(per_user.back()));
    std::printf("ratings/movie   min %lld  median %lld  max %lld\n", static_cast<long long>(per_item.front()),
                static_cast<long long>(per_item[per_item.size() / 2]), static_cast<long long>(per_item.back()));
    return 0;
}

int cmd_train(const std::map<std::string, std::string>& a) {
    mm::AlsOptions opt;
    std::string data = require(a, "data");
    opt.k = static_cast<int>(to_int(get(a, "k", "20"), "k"));
    opt.lambda = to_double(get(a, "lambda", "0.05"), "lambda");
    opt.iters = static_cast<int>(to_int(get(a, "iters", "10"), "iters"));
    opt.test_frac = to_double(get(a, "test", "0.1"), "test");
    opt.seed = static_cast<uint64_t>(to_int(get(a, "seed", "42"), "seed"));
    std::string out = get(a, "out", "models/serial");
    bool quiet = get(a, "quiet") == "1";
    if (opt.k < 1 || opt.k > 256) throw UsageError("--k must be between 1 and 256");
    if (opt.lambda <= 0) throw UsageError("--lambda must be positive");
    if (opt.iters < 1 || opt.iters > 1000) throw UsageError("--iters must be between 1 and 1000");
    if (opt.test_frac < 0 || opt.test_frac >= 0.9) throw UsageError("--test must be in [0, 0.9)");

    mm::Timer total;
    mm::Timer t;
    mm::Dataset d = mm::load_ratings(data);
    double load_s = t.seconds();
    std::vector<mm::Rating> train, test;
    mm::train_test_split(d.ratings, opt.test_frac, opt.seed, d.n_users, d.n_items, train, test);
    if (!quiet)
        std::printf("loaded %zu ratings (%d users, %d movies) in %.2fs; train %zu, test %zu\n", d.ratings.size(),
                    d.n_users, d.n_items, load_s, train.size(), test.size());

    std::vector<mm::IterStats> stats;
    t.reset();
    mm::Model m = mm::train_als_serial(d, train, test, opt, stats, !quiet);
    double train_s = t.seconds();

    mm::save_model(m, out);
    mm::write_log_json((std::filesystem::path(out) / "log.json").string(), "serial", opt, d,
                       static_cast<int64_t>(train.size()), static_cast<int64_t>(test.size()), 1, 1, stats, train_s);
    std::printf("training %.3fs (total with loading %.3fs), final test RMSE %.4f, model in %s\n", train_s,
                total.seconds(), stats.back().test_rmse, out.c_str());
    return 0;
}

// Parse "ID:STARS,ID:STARS" for fold-in.
std::vector<std::pair<int64_t, float>> parse_fold_in(const std::string& s) {
    std::vector<std::pair<int64_t, float>> out;
    size_t start = 0;
    while (start < s.size()) {
        size_t comma = s.find(',', start);
        std::string item = s.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        size_t colon = item.find(':');
        if (colon == std::string::npos) throw UsageError("--fold-in entries must look like MOVIE_ID:STARS");
        int64_t id = to_int(item.substr(0, colon), "fold-in");
        double r = to_double(item.substr(colon + 1), "fold-in");
        if (r < 0.5 || r > 5.0) throw UsageError("--fold-in stars must be between 0.5 and 5");
        out.emplace_back(id, static_cast<float>(r));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    if (out.empty()) throw UsageError("--fold-in is empty");
    return out;
}

int cmd_recommend(const std::map<std::string, std::string>& a) {
    mm::Model m = mm::load_model(require(a, "model"));
    int top = static_cast<int>(to_int(get(a, "top", "10"), "top"));
    if (top < 1 || top > 1000) throw UsageError("--top must be between 1 and 1000");
    double lambda = to_double(get(a, "lambda", "0.05"), "lambda");
    auto titles = mm::load_movie_titles(get(a, "movies"));

    std::unordered_map<int64_t, int32_t> item_row;
    for (int32_t i = 0; i < m.n_items; ++i) item_row[m.item_ids[i]] = i;

    std::vector<char> exclude(static_cast<size_t>(m.n_items), 0);
    std::vector<double> p;
    std::string who;
    std::string user = get(a, "user");
    std::string fold = get(a, "fold-in");
    if (!user.empty() == !fold.empty()) throw UsageError("give exactly one of --user or --fold-in");

    if (!user.empty()) {
        int64_t raw = to_int(user, "user");
        auto it = std::find(m.user_ids.begin(), m.user_ids.end(), raw);
        if (it == m.user_ids.end())
            throw std::runtime_error("user " + user + " is not in this model; use --fold-in with their ratings");
        size_t row = static_cast<size_t>(it - m.user_ids.begin());
        p.assign(m.P.begin() + static_cast<std::ptrdiff_t>(row * m.k),
                 m.P.begin() + static_cast<std::ptrdiff_t>((row + 1) * m.k));
        // Hide movies the user already rated, if the ratings file is given.
        std::string data = get(a, "data");
        if (!data.empty()) {
            mm::Dataset d = mm::load_ratings(data);
            auto u = d.user_index.find(raw);
            if (u != d.user_index.end())
                for (const mm::Rating& x : d.ratings)
                    if (x.u == u->second) {
                        auto r = item_row.find(d.item_ids[x.i]);
                        if (r != item_row.end()) exclude[r->second] = 1;
                    }
        }
        who = "\"user\": " + user + ", \"mode\": \"trained\"";
    } else {
        std::vector<std::pair<int32_t, float>> known;
        int skipped = 0;
        for (const auto& x : parse_fold_in(fold)) {
            auto r = item_row.find(x.first);
            if (r == item_row.end()) { ++skipped; continue; }
            known.emplace_back(r->second, x.second);
            exclude[r->second] = 1;
        }
        if (known.empty()) throw std::runtime_error("none of the --fold-in movies are in this model");
        p = mm::fold_in_user(m, known, lambda);
        who = "\"user\": null, \"mode\": \"fold-in\", \"used_ratings\": " + std::to_string(known.size()) +
              ", \"unknown_movies\": " + std::to_string(skipped);
    }

    std::vector<mm::Scored> best = mm::top_n(m, p.data(), exclude, top);
    std::printf("{%s, \"items\": [", who.c_str());
    for (size_t j = 0; j < best.size(); ++j) {
        int64_t raw = m.item_ids[best[j].item];
        auto t = titles.find(raw);
        std::printf("%s\n  {\"movie\": %lld, \"score\": %.4f, \"title\": %s}", j ? "," : "", static_cast<long long>(raw),
                    best[j].score, t == titles.end() ? "null" : ("\"" + mm::json_escape(t->second) + "\"").c_str());
    }
    std::printf("\n]}\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }
    std::string cmd = argv[1];
    try {
        auto args = parse_args(argc, argv, 2);
        if (cmd == "info") return cmd_info(args);
        if (cmd == "train") return cmd_train(args);
        if (cmd == "recommend") return cmd_recommend(args);
        if (cmd == "help" || cmd == "--help" || cmd == "-h") {
            print_usage();
            return 0;
        }
        throw UsageError("unknown command: " + cmd);
    } catch (const UsageError& e) {
        std::fprintf(stderr, "error: %s\n\n", e.what());
        print_usage();
        return 1;
    } catch (const std::runtime_error& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "internal error: %s\n", e.what());
        return 3;
    }
}
