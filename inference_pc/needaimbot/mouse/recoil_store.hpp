#pragma once

// Keeps what RecoilLearner has learned between runs, one file per game profile,
// next to the config file. Anything unexpected in the file means starting empty.

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <system_error>

#include "recoil_learner.hpp"

namespace recoil_store {

// Empty if the profile name is not usable as a file name.
inline std::filesystem::path pathFor(const std::filesystem::path& configPath, const std::string& profile) {
    const std::string name = profile.empty() ? "default" : profile;
    for (const char c : name) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
        if (!ok) return {};
    }
    return configPath.parent_path() / ("recoil_" + name + ".bin");
}

inline uint32_t crc32(std::string_view data) {
    uint32_t crc = 0xFFFFFFFFu;
    for (const char c : data) {
        crc ^= static_cast<uint8_t>(c);
        for (int i = 0; i < 8; ++i) crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

enum class LoadResult { None, Loaded, Rejected };

inline LoadResult load(const std::filesystem::path& path, RecoilLearner& learner) {
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    if (ec) return LoadResult::None;
    if (size <= sizeof(uint32_t) || size > RecoilLearner::kMaxSavedBytes + sizeof(uint32_t)) return LoadResult::Rejected;
    std::ifstream in(path, std::ios::binary);
    std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (!in || data.size() != size) return LoadResult::Rejected;
    uint32_t crc = 0;
    std::memcpy(&crc, data.data() + data.size() - sizeof(crc), sizeof(crc));
    data.resize(data.size() - sizeof(crc));
    return crc == crc32(data) && learner.restore(data) ? LoadResult::Loaded : LoadResult::Rejected;
}

// Written beside the target and renamed, so a crash cannot leave half a file.
inline bool save(const std::filesystem::path& path, const RecoilLearner& learner) {
    std::string data = learner.serialize();
    if (data.empty()) return false;
    const uint32_t crc = crc32(data);
    data.append(reinterpret_cast<const char*>(&crc), sizeof(crc));
    std::filesystem::path tmp = path;
    tmp += ".tmp";
    std::error_code ec;
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out.write(data.data(), static_cast<std::streamsize>(data.size()));
        out.close();
        if (!out) {
            std::filesystem::remove(tmp, ec);
            return false;
        }
    }
    std::filesystem::rename(tmp, path, ec);
    if (!ec) return true;
    std::error_code ignored;
    std::filesystem::remove(tmp, ignored);
    return false;
}

}  // namespace recoil_store
