// SPDX-License-Identifier: MIT
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <new>
#include <thread>

#include <Python.h>
#if PY_VERSION_HEX < 0x030D0000
#include <pythread.h>
#endif

namespace v16::py {

class mutex {
public:
    mutex(const mutex&)            = delete;
    mutex& operator=(const mutex&) = delete;

#if PY_VERSION_HEX >= 0x030D0000
    mutex() = default;
    void lock() noexcept { PyMutex_Lock(&lock_); }
    void unlock() noexcept { PyMutex_Unlock(&lock_); }
    bool reinit_after_fork() noexcept {
        lock_ = PyMutex{};
        return true;
    }

private:
    PyMutex lock_{};
#else
    mutex() : lock_(PyThread_allocate_lock()) {
        if (!lock_) throw std::bad_alloc{};
    }
    ~mutex() {
        if (lock_) PyThread_free_lock(lock_);
    }
    void lock() noexcept {
        if (PyThread_acquire_lock(lock_, NOWAIT_LOCK)) return;
        auto* state = PyEval_SaveThread();
        PyThread_acquire_lock(lock_, WAIT_LOCK);
        PyEval_RestoreThread(state);
    }
    void unlock() noexcept { PyThread_release_lock(lock_); }
    bool reinit_after_fork() noexcept {
        // Never free an inherited parent lock whose pthread state may be locked across fork().
        PyThread_type_lock fresh = PyThread_allocate_lock();
        if (!fresh) return false;
        lock_ = fresh;
        return true;
    }

private:
    PyThread_type_lock lock_;
#endif
};

using lock_guard = std::lock_guard<mutex>;

/** Return 1 with a new reference, 0 on a miss, or -1 with an active exception. */
[[nodiscard]] inline int dict_get_item_ref(
    PyObject* mp, PyObject* key, PyObject** result
) noexcept {
#if PY_VERSION_HEX >= 0x030D0000
    return PyDict_GetItemRef(mp, key, result);
#else
    *result = Py_XNewRef(PyDict_GetItemWithError(mp, key));
    if (*result) return 1;
    return PyErr_Occurred() ? -1 : 0;
#endif
}

/** Read an existing Unicode hash without computing it. */
[[nodiscard]] inline Py_hash_t read_unicode_cached_hash(PyObject* s) noexcept {
#if PY_VERSION_HEX >= 0x030F0000
    return PyUnstable_Unicode_GET_CACHED_HASH(s);
#else
    // Every Unicode object starts with the aligned PyASCIIObject header.
    auto& hash = reinterpret_cast<PyASCIIObject*>(s)->hash;
#ifdef Py_GIL_DISABLED
    return std::atomic_ref<Py_hash_t>(hash).load(std::memory_order_relaxed);
#else
    return hash;
#endif
#endif
}

[[nodiscard]] inline bool is_immortal_obj(PyObject* op) noexcept {
#if PY_VERSION_HEX >= 0x030E0000
    return PyUnstable_IsImmortal(op) != 0;
#else
    return _Py_IsImmortal(op) != 0;
#endif
}

struct race_pause_state {
    std::atomic<uint64_t> site_mask{0};
    std::atomic<uint32_t> pause_us{0};
};

inline race_pause_state& global_race_pause() noexcept {
    static race_pause_state state{};
    return state;
}

inline void configure_race_pause(uint64_t site_mask, uint32_t pause_us) noexcept {
    auto& s = global_race_pause();
    s.pause_us.store(pause_us, std::memory_order_relaxed);
    s.site_mask.store(pause_us ? site_mask : 0ULL, std::memory_order_release);
}

inline void maybe_race_pause(uint32_t site_bit) noexcept {
    auto& s = global_race_pause();
    const uint64_t mask = s.site_mask.load(std::memory_order_relaxed);
    if ((mask & (uint64_t{1} << (site_bit & 63u))) != 0ULL) [[unlikely]] {
        const uint32_t us = s.pause_us.load(std::memory_order_relaxed);
        if (us > 0u) std::this_thread::sleep_for(std::chrono::microseconds(us));
    }
}

#define V16_RACE_PAUSE(SITE_BIT) ::v16::py::maybe_race_pause(SITE_BIT)

}   // namespace v16::py
