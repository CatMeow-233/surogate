// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// Fork-owned (ledger T70, T34-T37, T92, T117). One strict reading of a fork switch's environment value, shared by the
// native switches that used to accept a value partly ('4G' read as 4, '0x800' as 0) or treat any value but "0" as on
// ('false' turned T35 on). surogate/_fork/switch_values.py applies the same rules to the same variables when the
// configuration is built (SFTConfig.__post_init__), so a wrong value is refused before the model is loaded, with the
// variable and the accepted values named; the native readers below stay as the second line for a process that does
// not start from that configuration.
//
// Rules (nullptr = unset):
//   flag      unset, "" or "0" -> false; "1" -> true; anything else throws.
//   count     unset or "" -> the default; otherwise decimal digits only (no sign, no space, no suffix) up to `max`.
//   uint32    unset or "" -> the default; decimal digits, or "0x"/"0X" and hex digits, up to 0xFFFFFFFF.
// Every refusal is std::invalid_argument("<VAR>=<value> is not accepted: expected <accepted values>").
//
// Plain host C++ (no CUDA): fork/patches/tests/native/test_switch_values.py compiles it and compares it with the
// Python rules value by value.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

namespace surogate_fork::switch_value {

[[noreturn]] inline void refuse(const char* var, const char* value, const char* accepted) {
    throw std::invalid_argument(std::string(var) + "=" + (value ? value : "") + " is not accepted: expected " +
                                accepted);
}

inline bool flag(const char* var, const char* value) {
    if (value == nullptr || value[0] == '\0' || (value[0] == '0' && value[1] == '\0')) return false;
    if (value[0] == '1' && value[1] == '\0') return true;
    refuse(var, value, "0 or 1 (unset or empty is 0)");
}

/// A whole non-negative decimal number up to `max`; `fallback` when unset or empty.
inline std::uint64_t count(const char* var, const char* value, std::uint64_t fallback, std::uint64_t max,
                           const char* accepted) {
    if (value == nullptr || value[0] == '\0') return fallback;
    std::uint64_t n = 0;
    for (const char* p = value; *p; ++p) {
        if (*p < '0' || *p > '9') refuse(var, value, accepted);
        const std::uint64_t d = static_cast<std::uint64_t>(*p - '0');
        if (n > (max - d) / 10) refuse(var, value, accepted);
        n = n * 10 + d;
    }
    return n;
}

/// A uint32 in decimal or 0x hex; `fallback` when unset or empty.
inline std::uint32_t uint32(const char* var, const char* value, std::uint32_t fallback) {
    constexpr const char* kAccepted = "a uint32 in decimal or 0x hex (no sign, no spaces)";
    if (value == nullptr || value[0] == '\0') return fallback;
    const bool hex = value[0] == '0' && (value[1] == 'x' || value[1] == 'X');
    if (!hex) return static_cast<std::uint32_t>(count(var, value, 0, 0xFFFFFFFFull, kAccepted));
    const char* p = value + 2;
    if (*p == '\0') refuse(var, value, kAccepted);
    std::uint64_t n = 0;
    for (; *p; ++p) {
        int d = -1;
        if (*p >= '0' && *p <= '9') d = *p - '0';
        else if (*p >= 'a' && *p <= 'f') d = *p - 'a' + 10;
        else if (*p >= 'A' && *p <= 'F') d = *p - 'A' + 10;
        if (d < 0) refuse(var, value, kAccepted);
        n = n * 16 + static_cast<std::uint64_t>(d);
        if (n > 0xFFFFFFFFull) refuse(var, value, kAccepted);
    }
    return static_cast<std::uint32_t>(n);
}

}  // namespace surogate_fork::switch_value
