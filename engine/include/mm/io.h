// MovieMatch engine: reading datasets, splitting them, and saving models.
#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "mm/types.h"

namespace mm {

// Load ratings from any MovieLens text format; the format is detected from
// the first data line:
//   ml-1m / ml-10m  ratings.dat   "user::movie::rating::timestamp"
//   ml-100k         u.data        "user<TAB>movie<TAB>rating<TAB>timestamp"
//   ml-latest(-small), synthetic  ratings.csv "userId,movieId,rating,timestamp" (header allowed)
// Throws std::runtime_error with the line number on bad input.
Dataset load_ratings(const std::string& path);

// Load movie titles keyed by raw movie id (movies.dat, u.item or movies.csv).
// Returns an empty map if path is empty.
std::unordered_map<int64_t, std::string> load_movie_titles(const std::string& path);

// Split ratings into train and test. Every user and item that appears in
// test also keeps at least one rating in train, so it has learned factors.
void train_test_split(const std::vector<Rating>& all, double test_frac, uint64_t seed, int32_t n_users,
                      int32_t n_items, std::vector<Rating>& train, std::vector<Rating>& test);

// Model files: P.bin, Q.bin, users.txt, items.txt inside dir.
void save_model(const Model& m, const std::string& dir);
Model load_model(const std::string& dir);

// Write log.json with settings, per-iteration stats and totals. extra_json is
// inserted as additional top-level fields ("\"key\": value," lines).
void write_log_json(const std::string& path, const std::string& engine, const AlsOptions& opt,
                    const Dataset& d, int64_t n_train, int64_t n_test, int processes, int threads,
                    const std::vector<IterStats>& stats, double total_s, const std::string& extra_json = "");

// JSON string escaping for titles and paths.
std::string json_escape(const std::string& s);

}  // namespace mm
