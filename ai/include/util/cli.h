#pragma once
#include <cstdlib>
#include <exception>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

// Command-line helpers shared by goes_train and goes_match.

// The comma-separated integers of `flag`'s `value`, each >= `min`; exits on anything else.
inline std::vector<int> parse_int_list(const std::string& flag, const std::string& value, int min) {
    std::vector<int> out;
    std::stringstream list(value);
    std::string item;
    while (std::getline(list, item, ',')) {
        size_t used = 0;
        int v = min - 1;
        try { v = std::stoi(item, &used); } catch (const std::exception&) {}
        if (v < min || used != item.size()) {
            std::cerr << flag << " expects comma-separated integers >= " << min << ", got '" << item << "'\n";
            std::exit(1);
        }
        out.push_back(v);
    }
    if (out.empty()) { std::cerr << flag << " needs at least one value\n"; std::exit(1); }
    return out;
}
