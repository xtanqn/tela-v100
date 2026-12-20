#pragma once

#include "tela/engine.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace tela::engine {

inline constexpr int k_default_video_crf = 16;

struct VideoEncodeOptions {
  int crf = k_default_video_crf;
  std::string pix_fmt = "yuv420p";
};

struct Clip {
  std::vector<std::uint8_t> frames;
  int count = 0;
  int width = 0;
  int height = 0;
  double fps = 0.0;
  std::vector<float> audio;
  int audio_samples = 0;
  int audio_rate = 0;
};

struct Picture {
  std::vector<std::uint8_t> rgb;
  int width = 0;
  int height = 0;
};

// Short-edge cap as an equivalent pixel area, so the C ABI keeps one size field.
inline double ref_short_edge_megapixels(int width, int height, int short_edge) {
  const double scale = std::min(1.0, double(short_edge) / double(std::min(width, height)));
  return double(width) * scale * double(height) * scale / (1024.0 * 1024.0);
}

struct Pcm {
  std::vector<float> samples;
  int count = 0;
  int rate = 0;
};

struct ControlFrames {
  std::vector<std::uint8_t> rgb;
  int src_width = 0;
  int src_height = 0;
  int src_frames = 0;
  int width = 0;
  int height = 0;
  int frames = 0;
  int held_last = 0;
};

void check_file(const std::filesystem::path& file, const char* what);
void validate_video_encode(const VideoEncodeOptions& opt);
int default_video_crf();

Clip read_clip(const std::filesystem::path& video, int max_frames = 0, double target_fps = 24.0);
Picture read_picture(const std::filesystem::path& image);
Pcm read_pcm(const std::filesystem::path& file);
ControlFrames fit_control_frames(const std::uint8_t* src_rgb, int src_frames, int src_w, int src_h,
                                 int target_frames, int target_w, int target_h);
ControlFrames load_control_frames(const std::filesystem::path& path, int target_frames, int target_w, int target_h,
                                  double target_fps = 24.0);

// Writes the mp4 via ffmpeg; on return, outputs.mux_ms holds the wall-clock
// write time (previously untracked - ComfyUI-visible as the "save video" step).
void write_clip(const tela_outputs& outputs, const std::filesystem::path& mp4,
                const VideoEncodeOptions& encode = {}, double fps = 24.0);
void write_image(const tela_outputs& outputs, const std::filesystem::path& image);
void concat_clips(std::span<const std::filesystem::path> inputs, const std::filesystem::path& mp4,
                  const VideoEncodeOptions& encode = {});
bool convert_openai_rgba_mask(const std::filesystem::path& src, const std::filesystem::path& dst);

}
