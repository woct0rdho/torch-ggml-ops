#include "bundle_loader.h"

#include <dlfcn.h>
#include <hip/hip_runtime_api.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace torch_ggml_ops::bundle::detail {
namespace {

constexpr unsigned int kDefaultDynamicSharedBytes = 48u * 1024u;
constexpr int kMaxCachedDevices = 16;

struct LoadedKernel {
    std::vector<std::uint8_t> image;
    hipModule_t module = nullptr;
    hipFunction_t function = nullptr;
    std::atomic<unsigned int> max_dynamic_shared_bytes{kDefaultDynamicSharedBytes};
};

std::mutex loaded_kernels_mutex;
std::map<std::pair<int, KernelIndex>, std::unique_ptr<LoadedKernel>> loaded_kernels;
std::array<std::array<std::atomic<LoadedKernel *>, kKernelSymbols.size()>, kMaxCachedDevices>
    fast_kernel_cache{};

void check_hip(hipError_t status, const std::string & operation) {
    if (status != hipSuccess) {
        fail(operation + " failed: " + hipGetErrorString(status));
    }
}

void bundle_path_anchor() {}

std::filesystem::path bundle_directory() {
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void *>(&bundle_path_anchor), &info) == 0 ||
        info.dli_fname == nullptr) {
        fail("dladdr could not locate the extension shared object");
    }
    return std::filesystem::path(info.dli_fname).parent_path() /
        "kernels" / "gfx1151";
}

std::vector<std::uint8_t> read_artifact(const std::filesystem::path & path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        fail("cannot open kernel artifact " + path.string());
    }
    const std::streamoff end = file.tellg();
    if (end < 0) {
        fail("cannot determine kernel artifact size " + path.string());
    }
    std::vector<std::uint8_t> image(static_cast<std::size_t>(end));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char *>(image.data()), end)) {
        fail("cannot read kernel artifact " + path.string());
    }
    return image;
}

hipFunction_t resolve_function(KernelIndex index, unsigned int shared_memory) {
    if (index == kInvalidKernelIndex || index >= kKernelSymbols.size()) {
        fail("invalid kernel index " + std::to_string(index));
    }
    int device = -1;
    check_hip(hipGetDevice(&device), "hipGetDevice");

    // Lock-free steady-state fast path indexed directly by (device, KernelIndex).
    if (device >= 0 && device < kMaxCachedDevices) {
        LoadedKernel * cached =
            fast_kernel_cache[device][index].load(std::memory_order_acquire);
        if (cached != nullptr &&
            shared_memory <=
                cached->max_dynamic_shared_bytes.load(std::memory_order_acquire)) {
            return cached->function;
        }
    }

    const auto cache_key = std::make_pair(device, index);
    std::lock_guard<std::mutex> lock(loaded_kernels_mutex);
    LoadedKernel * entry = nullptr;
    const auto found = loaded_kernels.find(cache_key);
    if (found != loaded_kernels.end()) {
        entry = found->second.get();
    } else {
        const char * symbol = kernel_symbol(index);
        std::filesystem::path path = bundle_directory() / symbol;
        path += ".hsaco";
        auto loaded = std::make_unique<LoadedKernel>();
        loaded->image = read_artifact(path);
        check_hip(
            hipModuleLoadData(&loaded->module, loaded->image.data()),
            "hipModuleLoadData for " + path.string());
        const hipError_t function_status = hipModuleGetFunction(
            &loaded->function, loaded->module, symbol);
        if (function_status != hipSuccess) {
            (void)hipModuleUnload(loaded->module);
            fail("hipModuleGetFunction failed for " + std::string(symbol) +
                 ": " + hipGetErrorString(function_status));
        }
        entry = loaded.get();
        loaded_kernels.emplace(cache_key, std::move(loaded));
    }

    if (shared_memory >
        entry->max_dynamic_shared_bytes.load(std::memory_order_relaxed)) {
        check_hip(
            hipFuncSetAttribute(
                reinterpret_cast<const void *>(entry->function),
                hipFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(shared_memory)),
            "hipFuncSetAttribute for " + std::string(kernel_symbol(index)));
        entry->max_dynamic_shared_bytes.store(
            shared_memory, std::memory_order_release);
    }
    if (device >= 0 && device < kMaxCachedDevices) {
        fast_kernel_cache[device][index].store(entry, std::memory_order_release);
    }
    return entry->function;
}

} // namespace

[[noreturn]] void fail(const std::string & message) {
    throw std::runtime_error("gfx1151 kernel bundle: " + message);
}

void launch_kernel(
        KernelIndex index,
        unsigned int grid_x,
        unsigned int grid_y,
        unsigned int grid_z,
        unsigned int block_x,
        unsigned int block_y,
        unsigned int block_z,
        unsigned int shared_memory,
        hipStream_t stream,
        void ** arguments) {
    hipFunction_t function = resolve_function(index, shared_memory);
    const hipError_t status = hipModuleLaunchKernel(
        function,
        grid_x,
        grid_y,
        grid_z,
        block_x,
        block_y,
        block_z,
        shared_memory,
        stream,
        arguments,
        nullptr);
    if (status != hipSuccess) {
        fail("hipModuleLaunchKernel failed for " +
             std::string(kernel_symbol(index)) + ": " +
             hipGetErrorString(status));
    }
}

} // namespace torch_ggml_ops::bundle::detail
