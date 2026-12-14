#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "ane/Program.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" int sme_matmul_f32(const float *, const float *, float *, uint32_t, uint32_t, uint32_t);

namespace {
using splash::ane::Program;
using splash::ane::Surface;
using namespace std::chrono_literals;

constexpr uint32_t rows = 2048;
constexpr uint32_t inner = 2048;
constexpr uint32_t wide = 12288;
constexpr uint32_t narrow = 512;

float value(uint32_t row, uint32_t col, uint32_t seed) {
    const uint32_t hash = (row * 747796405U) ^ (col * 2891336453U) ^ seed;
    return float(int((hash ^ (hash >> 12)) % 15) - 7) / 8;
}

MPSMatrix *matrix(id<MTLDevice> device, uint32_t height, uint32_t width, uint32_t seed) {
    const auto stride = width * sizeof(_Float16);
    auto buffer = [device newBufferWithLength:height * stride options:MTLResourceStorageModeShared];
    if (buffer == nil) {
        throw std::runtime_error("Metal buffer allocation failed");
    }
    auto descriptor = [MPSMatrixDescriptor matrixDescriptorWithRows:height columns:width
                                                          rowBytes:stride dataType:MPSDataTypeFloat16];
    auto data = static_cast<_Float16 *>(buffer.contents);
    for (uint32_t r = 0; r < height; ++r) {
        for (uint32_t c = 0; c < width; ++c) {
            data[r * width + c] = seed ? _Float16(value(r, c, seed)) : _Float16(0);
        }
    }
    return [[MPSMatrix alloc] initWithBuffer:buffer descriptor:descriptor];
}

MPSMatrixMultiplication *projection(id<MTLDevice> device, uint32_t width) {
    return [[MPSMatrixMultiplication alloc] initWithDevice:device transposeLeft:NO transposeRight:YES
                                               resultRows:rows resultColumns:width interiorColumns:inner
                                                    alpha:1.0 beta:0.0];
}

std::string tensor(uint32_t height, uint32_t width) {
    return "tensor<fp16, [1, 1, " + std::to_string(height) + ", " + std::to_string(width) + "]>";
}

std::string mil(const Surface &x, const Surface &w, const Surface &y) {
    return "program(1.3)\n{\n func main<ios18>(" + x.bufferType(inner, rows) + " x, " +
           w.bufferType(narrow, inner) + " w) {\n " +
           tensor(inner, rows) + " a = tensor_buffer_to_tensor<ios17>(input = x);\n " +
           tensor(narrow, inner) + " b = tensor_buffer_to_tensor<ios17>(input = w);\n " +
           tensor(narrow, rows) + " p = matmul(transpose_x = bool(false), transpose_y = bool(false), x = b, y = a);\n " +
           y.bufferType(narrow, rows) + " y = tensor_to_tensor_buffer<ios17>(input = p, " +
           "interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" +
           y.strides(narrow) + "));\n } -> (y);\n}\n";
}

_Float16 &at(const Surface &surface, uint32_t row, uint32_t col) {
    auto data = static_cast<_Float16 *>(surface.buffer.contents());
    return data[row * (surface.strideBytes / sizeof(_Float16)) + col];
}

void wait_gpu(id<MTLCommandBuffer> command, dispatch_semaphore_t done) {
    if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 8 * NSEC_PER_SEC)) != 0 ||
        command.status != MTLCommandBufferStatusCompleted) {
        throw std::runtime_error("The Metal command did not complete");
    }
}

void run(const std::string &mode, const char *shader) {
    auto device = MTLCreateSystemDefaultDevice();
    auto queue = [device newCommandQueue];
    auto a = matrix(device, rows, inner, 654);
    auto w = matrix(device, wide, inner, 6549);
    auto y = matrix(device, rows, wide, 0);
    auto sw = matrix(device, narrow, inner, 655);
    auto sy = matrix(device, rows, narrow, 0);
    auto main_gpu = projection(device, wide);
    auto shared_gpu = projection(device, narrow);

    std::vector<float> ax, bx, out;
    if (mode == "sme") {
        ax.resize(inner * rows);
        bx.resize(inner * narrow);
        out.resize(rows * narrow);
        for (uint32_t k = 0; k < inner; ++k) {
            for (uint32_t r = 0; r < rows; ++r) ax[k * rows + r] = value(r, k, 654);
            for (uint32_t c = 0; c < narrow; ++c) bx[k * narrow + c] = value(c, k, 655);
        }
    }
    std::unique_ptr<splash::metal::MetalBackend> backend;
    std::unique_ptr<Program> program;
    std::optional<Program::Binding> binding;
    Surface x_surface, w_surface, y_surface;
    splash::metal::SharedEvent event;
    if (mode == "ane") {
        backend = std::make_unique<splash::metal::MetalBackend>(shader);
        x_surface = Surface::create(*backend, inner, rows, Surface::Element::Float16);
        w_surface = Surface::create(*backend, narrow, inner, Surface::Element::Float16);
        y_surface = Surface::create(*backend, narrow, rows, Surface::Element::Float16);
        for (uint32_t k = 0; k < inner; ++k) {
            for (uint32_t r = 0; r < rows; ++r) at(x_surface, k, r) = _Float16(value(r, k, 654));
            for (uint32_t c = 0; c < narrow; ++c) at(w_surface, c, k) = _Float16(value(c, k, 655));
        }
        program = std::make_unique<Program>(mil(x_surface, w_surface, y_surface),
                                            std::span<const uint8_t>(), Program::Limits{25s, {}});
        const auto procedure = program->procedure("main");
        std::vector<Surface> surfaces;
        for (const auto &name : program->inputs(procedure)) {
            if (name != "x" && name != "w") throw std::runtime_error("Unexpected ANE input " + name);
            surfaces.push_back(name == "x" ? x_surface : w_surface);
        }
        binding = program->bind(procedure, surfaces, y_surface);
        event = backend->newSharedEvent();
    }

    uint64_t next_event = 0;
    auto sample = [&](const std::string &path) {
        const auto start = std::chrono::steady_clock::now();
        auto gpu_done = dispatch_semaphore_create(0);
        auto command = [queue commandBuffer];
        if (command == nil) throw std::runtime_error("Metal command allocation failed");
        [main_gpu encodeToCommandBuffer:command leftMatrix:a rightMatrix:w resultMatrix:y];
        if (path == "gpu") {
            [shared_gpu encodeToCommandBuffer:command leftMatrix:a rightMatrix:sw resultMatrix:sy];
        }
        [command addCompletedHandler:^(id<MTLCommandBuffer>) { dispatch_semaphore_signal(gpu_done); }];
        [command commit];
        if (path == "sme" && sme_matmul_f32(ax.data(), bx.data(), out.data(), rows, inner, narrow) != 0) {
            throw std::runtime_error("The SME vector length does not divide the matrix shape");
        }
        if (path == "ane") {
            auto done = dispatch_semaphore_create(0);
            auto success = std::make_shared<bool>(false);
            const uint64_t ready = ++next_event;
            const uint64_t complete = ++next_event;
            event.signal(ready);
            program->enqueue(*binding, event, ready, complete, [done, success](bool ok) {
                *success = ok;
                dispatch_semaphore_signal(done);
            });
            if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 8 * NSEC_PER_SEC)) != 0 ||
                !*success) {
                throw std::runtime_error("The ANE projection did not complete");
            }
        }
        wait_gpu(command, gpu_done);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    };

    for (const auto &path : std::array<std::string, 3>{"gpu", mode, "gpu"}) {
        sample(path);
        for (int i = 0; i < 5; ++i) std::cout << path << " " << sample(path) << std::endl;
        float max_error = 0;
        for (uint32_t i = 0; i < 25; ++i) {
            const uint32_t r = 47 * i % rows;
            const uint32_t c = 61 * i % narrow;
            const uint32_t wide_col = 491 * i % wide;
            float expected = 0, expected_wide = 0;
            for (uint32_t k = 0; k < inner; ++k) {
                expected += value(r, k, 654) * value(c, k, 655);
                expected_wide += value(r, k, 654) * value(wide_col, k, 6549);
            }
            float got = 0;
            if (path == "ane") got = float(at(y_surface, c, r));
            else if (path == "sme") got = out[r * narrow + c];
            else got = float(static_cast<_Float16 *>(sy.data.contents)[r * narrow + c]);
            const float wide_value = float(static_cast<_Float16 *>(y.data.contents)[r * wide + wide_col]);
            if (!std::isfinite(got) || !std::isfinite(wide_value) ||
                std::abs(got - expected) > 0.125f || std::abs(wide_value - expected_wide) > 0.125f) {
                throw std::runtime_error("Projection output differs from FP32 reference");
            }
            max_error = std::max({max_error, std::abs(got - expected), std::abs(wide_value - expected_wide)});
        }
        std::cout << "max_error " << max_error << std::endl;
    }
}
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 3 || (std::string(argv[1]) != "sme" && std::string(argv[1]) != "ane")) {
            std::cerr << "Usage: overlap-probe sme|ane SPLASH_METALLIB\n";
            return 2;
        }
        try {
            run(argv[1], argv[2]);
        } catch (const std::exception &error) {
            std::cerr << error.what() << "\n";
            return 1;
        }
    }
}
