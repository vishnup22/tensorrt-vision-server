#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <mutex>
#include <numeric>
#include <string>
#include <vector>

#include "crow.h"
#include "preprocess.hpp"
#include "trt_engine.hpp"

namespace {

struct Metrics {
    std::atomic<uint64_t> requests_total{0};
    std::mutex latency_mutex;
    std::vector<double> latencies_ms;
};

double percentile(std::vector<double> values, double p) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const double rank = (p / 100.0) * static_cast<double>(values.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(rank));
    const size_t hi = static_cast<size_t>(std::ceil(rank));
    if (lo == hi) {
        return values[lo];
    }
    const double weight = rank - static_cast<double>(lo);
    return values[lo] * (1.0 - weight) + values[hi] * weight;
}

std::string resolve_engine_path() {
    if (const char* env_path = std::getenv("TRT_ENGINE_PATH")) {
        return std::string(env_path);
    }
    return "model/resnet50.engine";
}

std::pair<int, float> argmax_softmax(const std::vector<float>& logits) {
    if (logits.empty()) {
        return {0, 0.0f};
    }

    const auto it = std::max_element(logits.begin(), logits.end());
    const int class_id = static_cast<int>(std::distance(logits.begin(), it));
    const float max_logit = *it;

    float sum_exp = 0.0f;
    for (float logit : logits) {
        sum_exp += std::exp(logit - max_logit);
    }

    const float confidence = std::exp(logits[class_id] - max_logit) / sum_exp;
    return {class_id, confidence};
}

}  // namespace

int main() {
    try {
        const std::string engine_path = resolve_engine_path();
        std::cout << "Loading TensorRT engine: " << engine_path << std::endl;

        size_t mem_free_before = 0, mem_total_before = 0;
        cudaMemGetInfo(&mem_free_before, &mem_total_before);

        TRTEngine engine(engine_path);

        size_t mem_free_after = 0, mem_total_after = 0;
        cudaMemGetInfo(&mem_free_after, &mem_total_after);
        const double engine_memory_delta_mb =
            static_cast<double>(mem_free_before - mem_free_after) / (1024.0 * 1024.0);

        engine.warmup(10);
        std::cout << "Engine warmup complete" << std::endl;

        Metrics metrics;

        static constexpr size_t kMaxLatencySamples = 10000;

        crow::SimpleApp app;

        CROW_ROUTE(app, "/health")
        ([]() {
            crow::json::wvalue response;
            response["status"] = "ok";
            response["model"] = "resnet50";
            return crow::response(response);
        });

        CROW_ROUTE(app, "/metrics")
        ([&metrics]() {
            std::vector<double> snapshot;
            {
                std::lock_guard<std::mutex> lock(metrics.latency_mutex);
                snapshot = metrics.latencies_ms;
            }

            const double avg_latency =
                snapshot.empty() ? 0.0
                                 : std::accumulate(snapshot.begin(), snapshot.end(), 0.0) /
                                       static_cast<double>(snapshot.size());

            crow::json::wvalue response;
            response["requests_total"] = static_cast<int>(metrics.requests_total.load());
            response["avg_latency_ms"] = avg_latency;
            response["p99_latency_ms"] = percentile(snapshot, 99.0);
            return crow::response(response);
        });

        CROW_ROUTE(app, "/memory")
        ([&engine_path, engine_memory_delta_mb]() {
            double engine_file_mb = 0.0;
            {
                std::ifstream f(engine_path, std::ios::binary | std::ios::ate);
                if (f) {
                    engine_file_mb = static_cast<double>(f.tellg()) / (1024.0 * 1024.0);
                }
            }

            crow::json::wvalue response;
            response["server_pid"] = static_cast<int>(getpid());
            response["engine_file_mb"] = engine_file_mb;
            response["engine_memory_delta_mb"] = engine_memory_delta_mb;
            return crow::response(response);
        });

        CROW_ROUTE(app, "/predict")
            .methods("POST"_method)([&engine, &metrics](const crow::request& req) {
                const auto start = std::chrono::steady_clock::now();

                try {
                    crow::multipart::message msg(req);
                    const auto image_it = msg.part_map.find("image");
                    if (image_it == msg.part_map.end()) {
                        return crow::response(400, R"({"error":"missing 'image' form field"})");
                    }

                    const crow::multipart::part& image_part = image_it->second;
                    const auto* image_bytes =
                        reinterpret_cast<const uint8_t*>(image_part.body.data());
                    const int image_size = static_cast<int>(image_part.body.size());

                    const std::vector<float> input =
                        preprocess::decode_and_preprocess(image_bytes, image_size);
                    const std::vector<float> logits = engine.infer(input);
                    const auto [class_id, confidence] = argmax_softmax(logits);

                    const auto end = std::chrono::steady_clock::now();
                    const double latency_ms =
                        std::chrono::duration<double, std::milli>(end - start).count();

                    metrics.requests_total.fetch_add(1);
                    {
                        std::lock_guard<std::mutex> lock(metrics.latency_mutex);
                        if (metrics.latencies_ms.size() < kMaxLatencySamples) {
                            metrics.latencies_ms.push_back(latency_ms);
                        }
                    }

                    crow::json::wvalue response;
                    response["class_id"] = class_id;
                    response["confidence"] = confidence;
                    response["latency_ms"] = latency_ms;
                    return crow::response(response);
                } catch (const std::exception& ex) {
                    return crow::response(500, std::string(R"({"error":")") + ex.what() + R"("})");
                }
            });

        // Expected binary body: 1 × 3 × 224 × 224 float32 = 602112 bytes.
        // Skips JPEG decode and preprocessing — times engine.infer() only.
        // latency_ms in the response is pure TRT inference, comparable to
        // the PyTorch model(tensor) timing in the benchmark.
        static constexpr size_t kInputFloats = 3UL * 224 * 224;
        static constexpr size_t kInputBytes = kInputFloats * sizeof(float);

        CROW_ROUTE(app, "/predict_raw")
            .methods("POST"_method)([&engine, &metrics](const crow::request& req) {
                try {
                    if (req.body.size() != kInputBytes) {
                        return crow::response(400,
                                              "{\"error\":\"body must be 602112 bytes (150528 "
                                              "float32 in CHW order)\"}");
                    }

                    const float* src = reinterpret_cast<const float*>(req.body.data());
                    const std::vector<float> input(src, src + kInputFloats);

                    const auto infer_start = std::chrono::steady_clock::now();
                    const std::vector<float> logits = engine.infer(input);
                    const auto infer_end = std::chrono::steady_clock::now();

                    const auto [class_id, confidence] = argmax_softmax(logits);
                    const double latency_ms =
                        std::chrono::duration<double, std::milli>(infer_end - infer_start).count();

                    metrics.requests_total.fetch_add(1);
                    {
                        std::lock_guard<std::mutex> lock(metrics.latency_mutex);
                        if (metrics.latencies_ms.size() < kMaxLatencySamples) {
                            metrics.latencies_ms.push_back(latency_ms);
                        }
                    }

                    crow::json::wvalue response;
                    response["class_id"] = class_id;
                    response["confidence"] = confidence;
                    response["latency_ms"] = latency_ms;
                    return crow::response(response);
                } catch (const std::exception& ex) {
                    return crow::response(500, std::string(R"({"error":")") + ex.what() + R"("})");
                }
            });

        // Returns raw float32 logits as a JSON array — used by model/evaluate.py
        // to compare PyTorch FP32 vs TRT FP16 per-logit numerical precision.
        CROW_ROUTE(app, "/logits_raw").methods("POST"_method)([&engine](const crow::request& req) {
            try {
                if (req.body.size() != kInputBytes) {
                    return crow::response(
                        400,
                        "{\"error\":\"body must be 602112 bytes (150528 float32 in CHW order)\"}");
                }
                const float* src = reinterpret_cast<const float*>(req.body.data());
                const std::vector<float> input(src, src + kInputFloats);
                const std::vector<float> logits = engine.infer(input);

                crow::json::wvalue resp;
                for (size_t i = 0; i < logits.size(); ++i) {
                    resp["logits"][i] = static_cast<double>(logits[i]);
                }
                return crow::response(resp);
            } catch (const std::exception& ex) {
                return crow::response(500, std::string("{\"error\":\"") + ex.what() + "\"}");
            }
        });

        const uint16_t port = 8080;
        app.port(port).multithreaded().run();
    } catch (const std::exception& ex) {
        std::cerr << "Fatal error: " << ex.what() << std::endl;
        return 1;
    }

    return 0;
}
