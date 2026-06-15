#include "trt_engine.hpp"

#include <algorithm>
#include <chrono>
#include <numeric>

namespace {

size_t volume(const nvinfer1::Dims& dims) {
    return std::accumulate(dims.d, dims.d + dims.nbDims, size_t{1}, std::multiplies<size_t>());
}

}  // namespace

std::vector<char> TRTEngine::read_engine_file(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        throw std::runtime_error("Failed to open engine file: " + path);
    }

    const std::streamsize size = file.tellg();
    if (size <= 0) {
        throw std::runtime_error("Engine file is empty: " + path);
    }

    file.seekg(0, std::ios::beg);
    std::vector<char> buffer(static_cast<size_t>(size));
    if (!file.read(buffer.data(), size)) {
        throw std::runtime_error("Failed to read engine file: " + path);
    }
    return buffer;
}

TRTEngine::TRTEngine(const std::string& engine_path) {
    const auto engine_data = read_engine_file(engine_path);

    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    if (!runtime_) {
        throw std::runtime_error("Failed to create TensorRT runtime");
    }

    engine_.reset(runtime_->deserializeCudaEngine(engine_data.data(), engine_data.size()));
    if (!engine_) {
        throw std::runtime_error("Failed to deserialize TensorRT engine");
    }

    context_.reset(engine_->createExecutionContext());
    if (!context_) {
        throw std::runtime_error("Failed to create TensorRT execution context");
    }

    const int32_t num_io = engine_->getNbIOTensors();
    if (num_io < 2) {
        throw std::runtime_error("Engine must have at least one input and one output tensor");
    }

    for (int32_t i = 0; i < num_io; ++i) {
        const char* name = engine_->getIOTensorName(i);
        const auto mode = engine_->getTensorIOMode(name);
        if (mode == nvinfer1::TensorIOMode::kINPUT) {
            input_name_ = name;
            input_dims_ = engine_->getTensorShape(name);
        } else if (mode == nvinfer1::TensorIOMode::kOUTPUT) {
            output_name_ = name;
            output_dims_ = engine_->getTensorShape(name);
        }
    }

    if (input_name_.empty() || output_name_.empty()) {
        throw std::runtime_error("Failed to resolve input/output tensor names");
    }

    input_bytes_ = volume(input_dims_) * sizeof(float);
    output_elements_ = volume(output_dims_);
    output_bytes_ = output_elements_ * sizeof(float);
    host_output_.resize(output_elements_);

    if (cudaStreamCreate(&stream_) != cudaSuccess) {
        throw std::runtime_error("Failed to create CUDA stream");
    }

    allocate_bindings();
}

TRTEngine::~TRTEngine() {
    free_bindings();
    if (stream_) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
}

void TRTEngine::allocate_bindings() {
    if (cudaMalloc(&device_input_, input_bytes_) != cudaSuccess) {
        throw std::runtime_error("Failed to allocate CUDA input buffer");
    }
    if (cudaMalloc(&device_output_, output_bytes_) != cudaSuccess) {
        throw std::runtime_error("Failed to allocate CUDA output buffer");
    }

    if (!context_->setTensorAddress(input_name_.c_str(), device_input_)) {
        throw std::runtime_error("Failed to set input tensor address");
    }
    if (!context_->setTensorAddress(output_name_.c_str(), device_output_)) {
        throw std::runtime_error("Failed to set output tensor address");
    }
}

void TRTEngine::free_bindings() {
    if (device_input_) {
        cudaFree(device_input_);
        device_input_ = nullptr;
    }
    if (device_output_) {
        cudaFree(device_output_);
        device_output_ = nullptr;
    }
}

void TRTEngine::warmup(int iterations) {
    std::vector<float> dummy(input_bytes_ / sizeof(float), 0.0f);
    for (int i = 0; i < iterations; ++i) {
        infer(dummy);
    }
}

std::vector<float> TRTEngine::infer(const std::vector<float>& input) {
    const size_t expected_elements = input_bytes_ / sizeof(float);
    if (input.size() != expected_elements) {
        throw std::runtime_error("Input size mismatch: expected " +
                                 std::to_string(expected_elements) + " elements, got " +
                                 std::to_string(input.size()));
    }

    std::lock_guard<std::mutex> lock(infer_mutex_);

    if (!context_->setTensorAddress(input_name_.c_str(), device_input_) ||
        !context_->setTensorAddress(output_name_.c_str(), device_output_)) {
        throw std::runtime_error("Failed to set tensor addresses");
    }

    if (cudaMemcpyAsync(device_input_, input.data(), input_bytes_, cudaMemcpyHostToDevice,
                        stream_) != cudaSuccess) {
        throw std::runtime_error("Failed to copy input to device");
    }

    if (!context_->enqueueV3(stream_)) {
        throw std::runtime_error("TensorRT enqueueV3 failed");
    }

    if (cudaMemcpyAsync(host_output_.data(), device_output_, output_bytes_, cudaMemcpyDeviceToHost,
                        stream_) != cudaSuccess) {
        throw std::runtime_error("Failed to copy output to host");
    }

    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        throw std::runtime_error("Failed to synchronize CUDA stream");
    }

    return host_output_;
}
