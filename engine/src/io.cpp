// MovieMatch engine: dataset loading, train/test split and model files.
#include "mm/io.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "mm/rng.h"

namespace mm {
namespace {

enum class Format { DoubleColon, Tab, Comma };

std::runtime_error parse_error(const std::string& path, int64_t line_no, const std::string& what) {
    return std::runtime_error(path + ":" + std::to_string(line_no) + ": " + what);
}

// Split a line into fields according to the detected format.
std::vector<std::string> split_fields(const std::string& line, Format f) {
    std::vector<std::string> out;
    if (f == Format::DoubleColon) {
        size_t start = 0;
        while (true) {
            size_t pos = line.find("::", start);
            if (pos == std::string::npos) {
                out.push_back(line.substr(start));
                break;
            }
            out.push_back(line.substr(start, pos - start));
            start = pos + 2;
        }
    } else {
        char sep = (f == Format::Tab) ? '\t' : ',';
        std::stringstream ss(line);
        std::string field;
        while (std::getline(ss, field, sep)) out.push_back(field);
    }
    return out;
}

bool parse_int64(const std::string& s, int64_t& v) {
    if (s.empty()) return false;
    char* end = nullptr;
    long long x = std::strtoll(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0') return false;
    v = static_cast<int64_t>(x);
    return true;
}

bool parse_float(const std::string& s, float& v) {
    if (s.empty()) return false;
    char* end = nullptr;
    double x = std::strtod(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0') return false;
    v = static_cast<float>(x);
    return true;
}

void strip_cr(std::string& line) {
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
}

int32_t intern(std::unordered_map<int64_t, int32_t>& index, std::vector<int64_t>& ids, int64_t raw) {
    auto it = index.find(raw);
    if (it != index.end()) return it->second;
    int32_t id = static_cast<int32_t>(ids.size());
    index.emplace(raw, id);
    ids.push_back(raw);
    return id;
}

void write_matrix(const std::string& path, const std::vector<double>& data, int64_t rows, int64_t cols) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    const char magic[4] = {'M', 'M', 'F', '1'};
    f.write(magic, 4);
    f.write(reinterpret_cast<const char*>(&rows), sizeof rows);
    f.write(reinterpret_cast<const char*>(&cols), sizeof cols);
    f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(double)));
    if (!f) throw std::runtime_error("write failed: " + path);
}

std::vector<double> read_matrix(const std::string& path, int64_t& rows, int64_t& cols) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    char magic[4];
    f.read(magic, 4);
    if (!f || std::memcmp(magic, "MMF1", 4) != 0) throw std::runtime_error("not a MovieMatch matrix file: " + path);
    f.read(reinterpret_cast<char*>(&rows), sizeof rows);
    f.read(reinterpret_cast<char*>(&cols), sizeof cols);
    if (!f || rows < 0 || cols <= 0 || cols > 1024) throw std::runtime_error("bad matrix header: " + path);
    std::vector<double> data(static_cast<size_t>(rows * cols));
    f.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(double)));
    if (!f) throw std::runtime_error("matrix file is truncated: " + path);
    return data;
}

void write_ids(const std::string& path, const std::vector<int64_t>& ids) {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("cannot write " + path);
    for (int64_t id : ids) f << id << '\n';
}

std::vector<int64_t> read_ids(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<int64_t> ids;
    std::string line;
    while (std::getline(f, line)) {
        strip_cr(line);
        if (line.empty()) continue;
        int64_t v;
        if (!parse_int64(line, v)) throw std::runtime_error("bad id in " + path);
        ids.push_back(v);
    }
    return ids;
}

}  // namespace

Dataset load_ratings(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open ratings file: " + path);

    Dataset d;
    std::string line;
    int64_t line_no = 0;
    bool format_known = false;
    Format fmt = Format::Comma;

    while (std::getline(f, line)) {
        ++line_no;
        strip_cr(line);
        if (line.empty()) continue;

        if (!format_known) {
            if (line.find("::") != std::string::npos) fmt = Format::DoubleColon;
            else if (line.find('\t') != std::string::npos) fmt = Format::Tab;
            else if (line.find(',') != std::string::npos) fmt = Format::Comma;
            else throw parse_error(path, line_no, "unknown format (expected '::', tab or comma separators)");
            format_known = true;
        }

        std::vector<std::string> fields = split_fields(line, fmt);
        if (fields.size() < 3) throw parse_error(path, line_no, "expected at least 3 fields: user, movie, rating");

        int64_t raw_u, raw_i;
        float r;
        bool ok = parse_int64(fields[0], raw_u) && parse_int64(fields[1], raw_i) && parse_float(fields[2], r);
        if (!ok) {
            // A CSV header line such as "userId,movieId,rating,timestamp" is allowed once.
            if (line_no == 1 && fmt == Format::Comma) continue;
            throw parse_error(path, line_no, "could not read user, movie or rating");
        }
        if (r < 0.5f || r > 5.0f) throw parse_error(path, line_no, "rating outside 0.5-5");

        Rating x;
        x.u = intern(d.user_index, d.user_ids, raw_u);
        x.i = intern(d.item_index, d.item_ids, raw_i);
        x.r = r;
        d.ratings.push_back(x);
    }
    if (d.ratings.empty()) throw std::runtime_error("no ratings found in " + path);
    d.n_users = static_cast<int32_t>(d.user_ids.size());
    d.n_items = static_cast<int32_t>(d.item_ids.size());
    return d;
}

std::unordered_map<int64_t, std::string> load_movie_titles(const std::string& path) {
    std::unordered_map<int64_t, std::string> titles;
    if (path.empty()) return titles;
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open movies file: " + path);

    std::string line;
    while (std::getline(f, line)) {
        strip_cr(line);
        if (line.empty()) continue;
        int64_t id;
        std::string title;
        size_t dc = line.find("::");
        if (dc != std::string::npos) {
            // movies.dat: id::title::genres
            if (!parse_int64(line.substr(0, dc), id)) continue;
            size_t end = line.find("::", dc + 2);
            title = line.substr(dc + 2, end == std::string::npos ? std::string::npos : end - dc - 2);
        } else if (line.find('|') != std::string::npos) {
            // u.item: id|title|date|...
            size_t p1 = line.find('|');
            if (!parse_int64(line.substr(0, p1), id)) continue;
            size_t p2 = line.find('|', p1 + 1);
            title = line.substr(p1 + 1, p2 == std::string::npos ? std::string::npos : p2 - p1 - 1);
        } else {
            // movies.csv: id,title,genres where the title may be quoted and contain commas.
            size_t p1 = line.find(',');
            if (p1 == std::string::npos || !parse_int64(line.substr(0, p1), id)) continue;
            size_t start = p1 + 1;
            if (start < line.size() && line[start] == '"') {
                std::string t;
                size_t i = start + 1;
                for (; i < line.size(); ++i) {
                    if (line[i] == '"') {
                        if (i + 1 < line.size() && line[i + 1] == '"') { t += '"'; ++i; }
                        else break;
                    } else {
                        t += line[i];
                    }
                }
                title = t;
            } else {
                size_t p2 = line.find(',', start);
                title = line.substr(start, p2 == std::string::npos ? std::string::npos : p2 - start);
            }
        }
        titles[id] = title;
    }
    return titles;
}

void train_test_split(const std::vector<Rating>& all, double test_frac, uint64_t seed, int32_t n_users,
                      int32_t n_items, std::vector<Rating>& train, std::vector<Rating>& test) {
    if (test_frac < 0.0 || test_frac >= 1.0) throw std::runtime_error("test fraction must be in [0, 1)");
    std::vector<size_t> order(all.size());
    for (size_t j = 0; j < order.size(); ++j) order[j] = j;
    Rng rng(seed);
    rng.shuffle(order);

    size_t n_test = static_cast<size_t>(test_frac * static_cast<double>(all.size()));
    std::vector<char> is_test(all.size(), 0);
    std::vector<int32_t> user_train(static_cast<size_t>(n_users), 0), item_train(static_cast<size_t>(n_items), 0);
    for (size_t j = 0; j < all.size(); ++j) {
        if (j < n_test) is_test[order[j]] = 1;
    }
    for (size_t j = 0; j < all.size(); ++j) {
        if (!is_test[j]) { user_train[all[j].u]++; item_train[all[j].i]++; }
    }
    // Move a test rating back to train if its user or item would have no train ratings.
    for (size_t j = 0; j < all.size(); ++j) {
        if (is_test[j] && (user_train[all[j].u] == 0 || item_train[all[j].i] == 0)) {
            is_test[j] = 0;
            user_train[all[j].u]++;
            item_train[all[j].i]++;
        }
    }
    train.clear();
    test.clear();
    for (size_t j = 0; j < all.size(); ++j) (is_test[j] ? test : train).push_back(all[j]);
}

void save_model(const Model& m, const std::string& dir) {
    std::filesystem::create_directories(dir);
    namespace fs = std::filesystem;
    write_matrix((fs::path(dir) / "P.bin").string(), m.P, m.n_users, m.k);
    write_matrix((fs::path(dir) / "Q.bin").string(), m.Q, m.n_items, m.k);
    write_ids((fs::path(dir) / "users.txt").string(), m.user_ids);
    write_ids((fs::path(dir) / "items.txt").string(), m.item_ids);
}

Model load_model(const std::string& dir) {
    namespace fs = std::filesystem;
    Model m;
    int64_t pr, pc, qr, qc;
    m.P = read_matrix((fs::path(dir) / "P.bin").string(), pr, pc);
    m.Q = read_matrix((fs::path(dir) / "Q.bin").string(), qr, qc);
    if (pc != qc) throw std::runtime_error("P and Q have different k in " + dir);
    m.k = static_cast<int>(pc);
    m.n_users = static_cast<int32_t>(pr);
    m.n_items = static_cast<int32_t>(qr);
    m.user_ids = read_ids((fs::path(dir) / "users.txt").string());
    m.item_ids = read_ids((fs::path(dir) / "items.txt").string());
    if (static_cast<int64_t>(m.user_ids.size()) != pr || static_cast<int64_t>(m.item_ids.size()) != qr)
        throw std::runtime_error("id files do not match factor matrices in " + dir);
    return m;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", c);
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    return out;
}

void write_log_json(const std::string& path, const std::string& engine, const AlsOptions& opt,
                    const Dataset& d, int64_t n_train, int64_t n_test, int processes, int threads,
                    const std::vector<IterStats>& stats, double total_s, const std::string& extra_json) {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("cannot write " + path);
    double user_s = 0, item_s = 0, comm_s = 0;
    for (const IterStats& s : stats) { user_s += s.user_step_s; item_s += s.item_step_s; comm_s += s.comm_s; }
    char buf[512];
    f << "{\n";
    f << "  \"engine\": \"" << json_escape(engine) << "\",\n";
    f << "  \"processes\": " << processes << ",\n  \"threads\": " << threads << ",\n";
    std::snprintf(buf, sizeof buf,
                  "  \"k\": %d,\n  \"lambda\": %.6g,\n  \"iters\": %d,\n  \"test_frac\": %.4g,\n  \"seed\": %llu,\n",
                  opt.k, opt.lambda, opt.iters, opt.test_frac, static_cast<unsigned long long>(opt.seed));
    f << buf;
    f << "  \"users\": " << d.n_users << ",\n  \"items\": " << d.n_items << ",\n";
    f << "  \"train_ratings\": " << n_train << ",\n  \"test_ratings\": " << n_test << ",\n";
    if (!extra_json.empty()) f << extra_json;
    f << "  \"iterations\": [\n";
    for (size_t j = 0; j < stats.size(); ++j) {
        const IterStats& s = stats[j];
        std::snprintf(buf, sizeof buf,
                      "    {\"iter\": %d, \"train_rmse\": %.6f, \"test_rmse\": %.6f, \"user_step_s\": %.6f, "
                      "\"item_step_s\": %.6f, \"comm_s\": %.6f}%s\n",
                      s.iter, s.train_rmse, s.test_rmse, s.user_step_s, s.item_step_s, s.comm_s,
                      j + 1 < stats.size() ? "," : "");
        f << buf;
    }
    f << "  ],\n";
    std::snprintf(buf, sizeof buf,
                  "  \"total_s\": %.6f,\n  \"user_step_s\": %.6f,\n  \"item_step_s\": %.6f,\n  \"comm_s\": %.6f,\n"
                  "  \"final_test_rmse\": %.6f\n",
                  total_s, user_s, item_s, comm_s, stats.empty() ? 0.0 : stats.back().test_rmse);
    f << buf << "}\n";
}

}  // namespace mm
