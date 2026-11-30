#include "kata/device.h"

#include <stdexcept>
#include <utility>

namespace kata {

DeviceBuffer::DeviceBuffer(std::unique_ptr<DeviceBufferImpl> impl)
    : impl_(std::move(impl)) {}

DeviceBuffer::~DeviceBuffer() = default;
DeviceBuffer::DeviceBuffer(DeviceBuffer &&) noexcept = default;
DeviceBuffer & DeviceBuffer::operator=(DeviceBuffer &&) noexcept = default;

void * DeviceBuffer::data() const {
    return impl_ ? impl_->data() : nullptr;
}

size_t DeviceBuffer::bytes() const {
    return impl_ ? impl_->bytes() : 0;
}

Device DeviceBuffer::device() const {
    return impl_ ? impl_->device() : Device::Cpu;
}

void DeviceBuffer::upload(const void * src, size_t n_bytes, size_t offset) {
    if (!impl_) throw std::runtime_error("kata: upload on empty DeviceBuffer");
    impl_->upload(src, n_bytes, offset);
}

void DeviceBuffer::download(void * dst, size_t n_bytes, size_t offset) const {
    if (!impl_) throw std::runtime_error("kata: download on empty DeviceBuffer");
    impl_->download(dst, n_bytes, offset);
}

void DeviceBuffer::zero() {
    if (!impl_) throw std::runtime_error("kata: zero on empty DeviceBuffer");
    impl_->zero();
}

DeviceGraph::DeviceGraph(std::unique_ptr<DeviceGraphImpl> impl)
    : impl_(std::move(impl)) {}

DeviceGraph::~DeviceGraph() = default;
DeviceGraph::DeviceGraph(DeviceGraph &&) noexcept = default;
DeviceGraph & DeviceGraph::operator=(DeviceGraph &&) noexcept = default;

} // namespace kata
