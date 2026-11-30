#pragma once

#include <cstddef>
#include <memory>

#include "kata/placement.h"

namespace kata {

/// Abstract memory backing for DeviceBuffer. Each backend (CPU, HIP, future Vulkan)
/// provides its own implementation so no vendor headers leak into public APIs.
class DeviceBufferImpl {
public:
    virtual ~DeviceBufferImpl() = default;
    [[nodiscard]] virtual void * data() const = 0;
    [[nodiscard]] virtual size_t bytes() const = 0;
    [[nodiscard]] virtual Device device() const = 0;
    virtual void upload(const void * src, size_t n_bytes, size_t offset) = 0;
    virtual void download(void * dst, size_t n_bytes, size_t offset) const = 0;
    virtual void zero() = 0;
};

/// Move-only RAII handle for host or device memory.
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(std::unique_ptr<DeviceBufferImpl> impl);
    ~DeviceBuffer();

    DeviceBuffer(DeviceBuffer &&) noexcept;
    DeviceBuffer & operator=(DeviceBuffer &&) noexcept;
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer & operator=(const DeviceBuffer &) = delete;

    [[nodiscard]] bool valid() const { return impl_ != nullptr; }
    [[nodiscard]] explicit operator bool() const { return valid(); }
    [[nodiscard]] void * data() const;
    [[nodiscard]] size_t bytes() const;
    [[nodiscard]] Device device() const;

    void upload(const void * src, size_t n_bytes, size_t offset = 0);
    void download(void * dst, size_t n_bytes, size_t offset = 0) const;
    void zero();

private:
    std::unique_ptr<DeviceBufferImpl> impl_;
};

/// Abstract captured execution graph (HIP Graph, future Vulkan command buffer).
class DeviceGraphImpl {
public:
    virtual ~DeviceGraphImpl() = default;
};

/// Move-only RAII handle for a captured GPU execution graph.
class DeviceGraph {
public:
    DeviceGraph() = default;
    explicit DeviceGraph(std::unique_ptr<DeviceGraphImpl> impl);
    ~DeviceGraph();

    DeviceGraph(DeviceGraph &&) noexcept;
    DeviceGraph & operator=(DeviceGraph &&) noexcept;
    DeviceGraph(const DeviceGraph &) = delete;
    DeviceGraph & operator=(const DeviceGraph &) = delete;

    [[nodiscard]] bool valid() const { return impl_ != nullptr; }
    [[nodiscard]] explicit operator bool() const { return valid(); }
    [[nodiscard]] const DeviceGraphImpl * impl() const { return impl_.get(); }

private:
    std::unique_ptr<DeviceGraphImpl> impl_;
};

} // namespace kata
