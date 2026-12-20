#pragma once

#include "models/qwen3vl/qwen3vl_tokens.h"

#include "nn/tensor.h"

#include <atomic>
#include <functional>

namespace tela::text_encoder {

struct Fp32Trace {
  std::function<void(std::string_view, int, nn::Tensor<float>, cudaStream_t)> observe;
  Ring::Trace upload{};
  std::function<void()> on_stage_done;
};

class Fp32Encoder {
 public:
  Fp32Encoder(const std::filesystem::path& checkpoint, int device, std::size_t budget_bytes = 0);
  ~Fp32Encoder();
  Fp32Encoder(const Fp32Encoder&) = delete;
  Fp32Encoder& operator=(const Fp32Encoder&) = delete;
  const Config& config() const noexcept;
  TextStates encode(const Tokens& tokens, cudaStream_t stream, const std::atomic<bool>* cancel = nullptr,
                    const Fp32Trace& trace = {});
  Prompt encode(const Tokens& head, const Picture& sheet, const Tokens& clip, cudaStream_t stream,
                const std::atomic<bool>* cancel = nullptr, const Fp32Trace& trace = {});
  void release_gpu();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}
