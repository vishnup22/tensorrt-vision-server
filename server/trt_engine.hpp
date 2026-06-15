#pragma once

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <cstdio>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

class TRTLogger : public nvinfer1::ILogger {
   public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::fprintf(stderr, "[TensorRT] %s\n", msg);
        }
    }
};

class TRTEngine {
   public:
    explicit TRTEngine(const std::string& engine_path);
    ~TRTEngine();

    TRTEngine(const TRTEngine&) = delete;
    TRTEngine& operator=(const TRTEngine&) = delete;

    void warmup(int iterations = 10);
    std::vector<float> infer(const std::vector<float>& input);

   private:
    static std::vector<char> read_engine_file(const std::string& path);
    void allocate_bindings();
    void free_bindings();

    TRTLogger logger_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;

    std::string input_name_;
    std::string output_name_;
    nvinfer1::Dims input_dims_{};
    nvinfer1::Dims output_dims_{};
    size_t input_bytes_{0};
    size_t output_bytes_{0};
    size_t output_elements_{0};

    void* device_input_{nullptr};
    void* device_output_{nullptr};
    std::vector<float> host_output_;

    std::mutex infer_mutex_;
    cudaStream_t stream_{nullptr};
};
