#pragma once
#include <cstddef>
#include <functional>

namespace kata {

// Fixed-size worker pool for row-parallel kernels. GEMV at decode time is
// memory-bandwidth bound, so throughput comes from having many outstanding
// streams, not from wider vectors.
class ThreadPool {
public:
    explicit ThreadPool(unsigned n_threads);
    ~ThreadPool();
    ThreadPool(const ThreadPool &) = delete;
    ThreadPool & operator=(const ThreadPool &) = delete;

    unsigned size() const { return n_; }

    // Runs fn(worker_index) on every worker, including the calling thread as
    // worker 0, and returns when all are done.
    void run(const std::function<void(unsigned)> & fn);

    // request 0 = physical core count; the result is always capped by
    // KATA_MAX_THREADS (the load guard for this machine's instability).
    static unsigned default_threads(unsigned requested = 0);

    // 0 keeps the adaptive spin budget (EXP-0030); anything else pins it.
    void set_spin_us(unsigned us);

private:
    unsigned n_;
    struct Impl;
    Impl * impl_;
};

} // namespace kata
