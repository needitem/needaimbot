#pragma once

// LiveControl: switches that can be changed while the program runs. The menu
// (tools/panel.py) writes them to the file given with --control:
//   {"aim": true, "record": false}
// A missing or damaged file changes nothing. Main loop only.

#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <system_error>
#include <utility>

#include "json.hpp"

class LiveControl {
public:
    struct State { bool aim = true, record = false; };

    explicit LiveControl(std::filesystem::path file) : file_(std::move(file)) {}

    // The wanted state, once each time the file is written.
    std::optional<State> changed() {
        if (file_.empty()) return std::nullopt;
        std::error_code ec;
        const auto stamp = std::filesystem::last_write_time(file_, ec);
        if (ec || (seen_ && stamp == stamp_)) return std::nullopt;
        seen_ = true;
        stamp_ = stamp;
        try {
            std::ifstream in(file_);
            const nlohmann::json j = nlohmann::json::parse(in);
            return State{j.at("aim").get<bool>(), j.at("record").get<bool>()};
        } catch (const std::exception& e) {
            std::cerr << "\n[Control] error in " << file_.string() << ": " << e.what() << std::endl;
            return std::nullopt;
        }
    }

private:
    std::filesystem::path file_;
    std::filesystem::file_time_type stamp_{};
    bool seen_ = false;
};
