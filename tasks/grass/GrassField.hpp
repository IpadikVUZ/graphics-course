#pragma once
#include <etna/Buffer.hpp>
#include <etna/Image.hpp>
#include <etna/Sampler.hpp>
#include <etna/GraphicsPipeline.hpp>
#include <etna/ComputePipeline.hpp>
#include <array>
#include "RenderSettings.hpp"

class GrassField
{
public:
  void allocateResources();
  void loadShaders();
  void setupPipelines();
  void updateTime(float seconds) { time = seconds; }
  void drawGui();
  void generate(vk::CommandBuffer cmd, const etna::Image& heightMap,
                const etna::Sampler& sampler, const DrawSettings& draw, uint32_t slot);
  void render(vk::CommandBuffer cmd, const DrawSettings& draw, uint32_t slot,
              bool depthOnly, uint32_t format);
private:
  static constexpr int kCells = 625;
  static constexpr float kCellSize = 100.f / kCells;
  static constexpr uint32_t kCapacity = kCells * kCells;
  static constexpr uint32_t kIndexCount = 21;
  static constexpr uint32_t kMaskSize = 1024;
  struct Frame { etna::Buffer instances, indirect; };
  std::array<Frame, 2> frames;
  etna::Buffer indices, maskStaging;
  etna::Image mask;
  etna::Sampler maskSampler;
  etna::ComputePipeline generatePipeline{};
  etna::GraphicsPipeline depthPipeline{};
  std::array<etna::GraphicsPipeline, 2> surfacePipelines{};
  bool maskPending = true;
  bool enabled = true;
  bool useMask = true;
  bool frustumCulling = true;
  float density = 0.9f;
  float height = 0.42f;
  float distance = 48.f;
  float windDirection = 35.f;
  float windStrength = 0.42f;
  float windSpeed = 1.8f;
  float time = 0.f;
};
