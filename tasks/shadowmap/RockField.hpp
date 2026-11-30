#pragma once
#include <etna/Buffer.hpp>
#include <etna/GraphicsPipeline.hpp>
#include <etna/Image.hpp>
#include <etna/Sampler.hpp>
#include <glm/glm.hpp>
#include <array>
#include <cstdint>
#include <cstdint>
#include <unordered_map>
#include <vector>
#include "RenderSettings.hpp"

class RockField
{
public:
  void allocateResources();
  void loadShaders();
  void setupPipelines();
  void uploadPendingTextures(vk::CommandBuffer cmd);
  void update(const DrawSettings& draw, const NoiseSettings& noise);
  void invalidate();
  void drawGui();
  void render(vk::CommandBuffer cmd, const etna::Image& heightMap,
              const etna::Sampler& sampler, const DrawSettings& draw, uint32_t frameSlot,
              bool depthOnly, uint32_t gbufferFormat, bool shadowPass = false);
  float maxCasterRadius() const;

private:
  struct Vertex
  {
    glm::vec4 position;
    glm::vec4 normal;
    glm::vec4 tangent;
    glm::vec4 uv;
  };

  struct Instance
  {
    glm::mat4 transform;
    glm::vec4 color;
  };

  struct Candidate
  {
    Instance instance;
    glm::vec3 center;
    float radius;
    uint32_t model;
  };

  struct Mesh
  {
    etna::Buffer vertices;
    etna::Buffer indices;
    std::array<etna::Buffer, 2> instances;
    std::array<etna::Buffer, 2> shadowInstances;
    std::array<etna::Buffer, 3> textureStaging;
    etna::Image albedo;
    etna::Image normalMap;
    etna::Image arm;
    uint32_t indexCount = 0;
    float radius = 1.f;
  };

  struct Chunk
  {
    std::vector<Candidate> candidates;
  };

  void loadMesh(uint32_t model, const char* path);
  void generateChunk(int x, int z);
  void updateVisible(const DrawSettings& draw);
  void loadMaterialTextures(Mesh& mesh, const char* stem);
  void uploadTextures(vk::CommandBuffer cmd, Mesh& mesh);
  float heightAt(glm::vec2 uv) const;

  static constexpr uint32_t kMaxInstances = 12000;
  static constexpr uint32_t kTextureSize = 1024;
  static constexpr uint32_t kTextureMipLevels = 11;
  static constexpr int kChunkCells = 6;
  static constexpr float kCellSize = 1.5f;
  static constexpr float kChunkSize = kChunkCells * kCellSize;

  std::array<Mesh, 2> meshes;
  std::array<std::vector<Instance>, 2> visible;
  std::array<std::vector<Instance>, 2> casters;
  std::unordered_map<int64_t, Chunk> chunks;
  vk::UniqueSampler materialSampler;
  etna::GraphicsPipeline depthPipeline{};
  etna::GraphicsPipeline shadowPipeline{};
  std::array<etna::GraphicsPipeline, 2> geometryPipelines{};
  NoiseSettings noise{};
  glm::vec3 cameraPos{0.f};
  float density = 0.12f;
  float drawDistance = 70.f;
  float minScale = 0.85f;
  float maxScale = 2.45f;
  std::array<bool, 2> pendingTextureUpload{true, true};
  bool dirty = true;
  bool noiseDirty = true;
};
