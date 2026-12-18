// MovieMatch engine: small command-line helpers shared by the executables.
#pragma once

#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>

namespace mm {

struct UsageError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

using Args = std::map<std::string, std::string>;

// Parse "--key value" pairs from argv[start..]; keys listed in flags take no value.
inline Args parse_args(int argc, char** argv, int start, const std::string& flags = "quiet") {
    Args a;
    for (int j = start; j < argc; ++j) {
        std::string key = argv[j];
        if (key.rfind("--", 0) != 0) throw UsageError("unexpected argument: " + key);
        key = key.substr(2);
        if (("," + flags + ",").find("," + key + ",") != std::string::npos) {
            a[key] = "1";
            continue;
        }
        if (j + 1 >= argc) throw UsageError("missing value for --" + key);
        a[key] = argv[++j];
    }
    return a;
}

inline std::string arg(const Args& a, const std::string& key, const std::string& def = "") {
    auto it = a.find(key);
    return it == a.end() ? def : it->second;
}

inline std::string require_arg(const Args& a, const std::string& key) {
    std::string v = arg(a, key);
    if (v.empty()) throw UsageError("--" + key + " is required");
    return v;
}

inline long long to_int(const std::string& s, const std::string& name) {
    char* end = nullptr;
    long long v = std::strtoll(s.c_str(), &end, 10);
    if (s.empty() || *end != '\0') throw UsageError("--" + name + " must be an integer, got '" + s + "'");
    return v;
}

inline double to_double(const std::string& s, const std::string& name) {
    char* end = nullptr;
    double v = std::strtod(s.c_str(), &end);
    if (s.empty() || *end != '\0') throw UsageError("--" + name + " must be a number, got '" + s + "'");
    return v;
}

}  // namespace mm
