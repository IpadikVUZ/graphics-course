#include "GrassField.hpp"
#include "PipelineDepth.hpp"
#include "GBufferFormats.hpp"
#include <etna/Etna.hpp>
#include <etna/GlobalContext.hpp>
#include <etna/PipelineManager.hpp>
#include <etna/Profiling.hpp>
#include <imgui.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

namespace
{
struct GeneratePush
{
  glm::mat4 viewProj;
  glm::vec4 eyeRadius;
  glm::vec4 levels;
  glm::vec4 config; // density, height, mask tiling (negative = disabled), wind strength
  glm::ivec4 grid; // first cell xy, dispatch extent xy (negative x = no frustum culling)
};
struct BladePush
{
  glm::mat4 viewProj;
  glm::vec4 wind; // direction xz, strength, time * speed
};
static_assert(sizeof(GeneratePush) == 128);
static_assert(sizeof(BladePush) == 80);
static_assert(sizeof(vk::DrawIndexedIndirectCommand) == 20);
}

void GrassField::allocateResources()
{
  auto& ctx = etna::get_context();
  for (auto& f : frames)
  {
    f.instances = ctx.createBuffer(etna::Buffer::CreateInfo{
      .size = vk::DeviceSize(kCapacity) * 32,
      .bufferUsage = vk::BufferUsageFlagBits::eStorageBuffer,
      .name = "GrassVisibleInstances",
    });
    f.indirect = ctx.createBuffer(etna::Buffer::CreateInfo{
      .size = sizeof(vk::DrawIndexedIndirectCommand),
      .bufferUsage = vk::BufferUsageFlagBits::eStorageBuffer |
                     vk::BufferUsageFlagBits::eIndirectBuffer | vk::BufferUsageFlagBits::eTransferDst,
      .name = "GrassDrawIndexedIndirect",
    });
  }
  constexpr std::array<uint32_t, kIndexCount> bladeIndices{
    0,1,2, 1,3,2, 2,3,4, 3,5,4, 4,5,6, 5,7,6, 6,7,8
  };
  indices = ctx.createBuffer(etna::Buffer::CreateInfo{
    .size = sizeof(bladeIndices), .bufferUsage = vk::BufferUsageFlagBits::eIndexBuffer,
    .memoryUsage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
    .allocationCreate = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
    .name = "GrassBladeIndices",
  });
  std::memcpy(indices.data(), bladeIndices.data(), sizeof(bladeIndices));
  mask = ctx.createImage(etna::Image::CreateInfo{
    .extent = vk::Extent3D{kMaskSize, kMaskSize, 1}, .name = "SparseGrassPlacementMask",
    .format = vk::Format::eR8Unorm,
    .imageUsage = vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled,
  });
  maskStaging = ctx.createBuffer(etna::Buffer::CreateInfo{
    .size = kMaskSize * kMaskSize, .bufferUsage = vk::BufferUsageFlagBits::eTransferSrc,
    .memoryUsage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
    .allocationCreate = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
    .name = "GrassMaskUpload",
  });
  std::ifstream file(std::string(GRASS_ASSETS_ROOT) + "grass_mask_r8.bin", std::ios::binary);
  if (!file.read(reinterpret_cast<char*>(maskStaging.data()), kMaskSize * kMaskSize))
    throw std::runtime_error("Missing or invalid grass placement mask");
  maskSampler = etna::Sampler(etna::Sampler::CreateInfo{
    .addressMode = vk::SamplerAddressMode::eRepeat, .name = "GrassMaskSampler",
  });
  maskPending = true;
}

void GrassField::loadShaders()
{
  etna::create_program("grass_generate", {GRASS_SHADERS_ROOT "grass_generate.comp.spv"});
  etna::create_program("grass_depth", {GRASS_SHADERS_ROOT "grass.vert.spv"});
  etna::create_program("grass_surface", {GRASS_SHADERS_ROOT "grass.vert.spv", GRASS_SHADERS_ROOT "grass.frag.spv"});
}

void GrassField::setupPipelines()
{
  auto& manager = etna::get_context().getPipelineManager();
  generatePipeline = manager.createComputePipeline("grass_generate", {});
  auto info = etna::GraphicsPipeline::CreateInfo{
    .rasterizationConfig = vk::PipelineRasterizationStateCreateInfo{
      .polygonMode = vk::PolygonMode::eFill, .cullMode = vk::CullModeFlagBits::eNone,
      .frontFace = vk::FrontFace::eCounterClockwise, .lineWidth = 1.f,
    },
    .fragmentShaderOutput = {.colorAttachmentFormats = {}, .depthAttachmentFormat = vk::Format::eD32Sfloat},
  };
  depth_pipeline::configure(info, true, true, vk::CompareOp::eLess);
  depthPipeline = manager.createGraphicsPipeline("grass_depth", info);
  for (uint32_t i = 0; i < 2; ++i)
  {
    info.fragmentShaderOutput.colorAttachmentFormats = {gbuffer::formats[i][0], gbuffer::formats[i][1], gbuffer::formats[i][2]};
    depth_pipeline::configure(info, true, false, vk::CompareOp::eEqual);
    surfacePipelines[i] = manager.createGraphicsPipeline("grass_surface", info);
  }
}

void GrassField::drawGui()
{
  if (!ImGui::CollapsingHeader("Procedural grass", ImGuiTreeNodeFlags_DefaultOpen)) return;
  ImGui::Checkbox("Enable grass", &enabled);
  ImGui::SliderFloat("Grass density", &density, 0.f, 1.f);
  ImGui::SliderFloat("Grass height", &height, 0.1f, 1.0f);
  ImGui::SliderFloat("Grass distance", &distance, 5.f, 65.f);
  ImGui::Checkbox("Placement mask", &useMask);
  ImGui::Checkbox("Grass frustum culling", &frustumCulling);
  ImGui::SliderFloat("Wind direction", &windDirection, 0.f, 360.f);
  ImGui::SliderFloat("Wind strength", &windStrength, 0.f, 1.5f);
  ImGui::SliderFloat("Wind speed", &windSpeed, 0.f, 6.f);
  ImGui::TextDisabled("GPU instances / indexed indirect / 4 segments");
}

void GrassField::generate(vk::CommandBuffer cmd, const etna::Image& heightMap,
                          const etna::Sampler& sampler, const DrawSettings& draw, uint32_t slot)
{
  ETNA_PROFILE_GPU(cmd, GrassGenerate);
  if (!enabled) return;
  if (maskPending)
  {
    etna::set_state(cmd, mask.get(), vk::PipelineStageFlagBits2::eTransfer,
      vk::AccessFlagBits2::eTransferWrite, vk::ImageLayout::eTransferDstOptimal, vk::ImageAspectFlagBits::eColor);
    etna::flush_barriers(cmd);
    const std::array<vk::BufferImageCopy, 1> region{{vk::BufferImageCopy{
      .imageSubresource = vk::ImageSubresourceLayers{vk::ImageAspectFlagBits::eColor, 0, 0, 1},
      .imageExtent = vk::Extent3D{kMaskSize, kMaskSize, 1},
    }}};
    cmd.copyBufferToImage(maskStaging.get(), mask.get(), vk::ImageLayout::eTransferDstOptimal, region);
    etna::set_state(cmd, mask.get(), vk::PipelineStageFlagBits2::eComputeShader,
      vk::AccessFlagBits2::eShaderSampledRead, vk::ImageLayout::eShaderReadOnlyOptimal, vk::ImageAspectFlagBits::eColor);
    maskPending = false;
  }
  auto& f = frames[slot % 2];
  etna::set_state(cmd, f.indirect.get(), vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite);
  etna::flush_barriers(cmd);
  const vk::DrawIndexedIndirectCommand initial{kIndexCount, 0, 0, 0, 0};
  cmd.updateBuffer(f.indirect.get(), 0, sizeof(initial), &initial);
  etna::set_state(cmd, f.indirect.get(), vk::PipelineStageFlagBits2::eComputeShader,
      vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite);
  etna::set_state(cmd, f.instances.get(), vk::PipelineStageFlagBits2::eComputeShader,
      vk::AccessFlagBits2::eShaderStorageWrite);
  etna::flush_barriers(cmd);
  const auto gridCoord = [](float x) { return std::clamp(int(std::floor((x + 50.f) / kCellSize)), 0, kCells); };
  const int x0 = gridCoord(draw.eye.x - distance), z0 = gridCoord(draw.eye.z - distance);
  const int x1 = std::min(kCells, gridCoord(draw.eye.x + distance) + 1);
  const int z1 = std::min(kCells, gridCoord(draw.eye.z + distance) + 1);
  const int nx = x1 - x0, nz = z1 - z0;
  if (nx > 0 && nz > 0 && density > 0.f)
  {
    const GeneratePush push{draw.viewProj, glm::vec4(glm::vec3(draw.eye), distance), draw.levels,
      glm::vec4(density, height, useMask ? draw.detail.x : -draw.detail.x, windStrength),
      glm::ivec4(x0, z0, frustumCulling ? nx : -nx, nz)};
    auto shader = etna::get_shader_program("grass_generate");
    auto set = etna::create_descriptor_set(shader.getDescriptorLayoutId(0), cmd, {
      etna::Binding{0, heightMap.genBinding(sampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
      etna::Binding{1, mask.genBinding(maskSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
      etna::Binding{2, f.instances.genBinding()},
      etna::Binding{3, f.indirect.genBinding()},
    }, BarrierBehavior::eSuppressBarriers);
    cmd.bindPipeline(vk::PipelineBindPoint::eCompute, generatePipeline.getVkPipeline());
    cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, generatePipeline.getVkPipelineLayout(), 0, {set.getVkSet()}, {});
    cmd.pushConstants(generatePipeline.getVkPipelineLayout(), vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
    cmd.dispatch(uint32_t((nx + 7) / 8), uint32_t((nz + 7) / 8), 1);
  }
  // Transfer writes (zero-instance case) and compute writes both precede the indirect read.
  const vk::MemoryBarrier2 barrier{
    .srcStageMask = vk::PipelineStageFlagBits2::eTransfer | vk::PipelineStageFlagBits2::eComputeShader,
    .srcAccessMask = vk::AccessFlagBits2::eTransferWrite | vk::AccessFlagBits2::eShaderStorageWrite,
    .dstStageMask = vk::PipelineStageFlagBits2::eDrawIndirect | vk::PipelineStageFlagBits2::eVertexShader,
    .dstAccessMask = vk::AccessFlagBits2::eIndirectCommandRead | vk::AccessFlagBits2::eShaderStorageRead,
  };
  cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &barrier});
  etna::set_state(cmd, f.indirect.get(), vk::PipelineStageFlagBits2::eDrawIndirect, vk::AccessFlagBits2::eIndirectCommandRead);
  etna::set_state(cmd, f.instances.get(), vk::PipelineStageFlagBits2::eVertexShader, vk::AccessFlagBits2::eShaderStorageRead);
  etna::flush_barriers(cmd);
}

void GrassField::render(vk::CommandBuffer cmd, const DrawSettings& draw, uint32_t slot,
                        bool depthOnly, uint32_t format)
{
  if (!enabled) return;
  ETNA_PROFILE_GPU(cmd, GrassDrawIndirect);
  const auto& f = frames[slot % 2];
  const auto& pipeline = depthOnly ? depthPipeline : surfacePipelines[format];
  auto shader = etna::get_shader_program(depthOnly ? "grass_depth" : "grass_surface");
  auto set = etna::create_descriptor_set(shader.getDescriptorLayoutId(0), cmd, {
    etna::Binding{0, f.instances.genBinding()},
  }, BarrierBehavior::eSuppressBarriers);
  float angle = glm::radians(windDirection);
  const BladePush push{draw.viewProj, glm::vec4(std::cos(angle), std::sin(angle), windStrength, time * windSpeed)};
  cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline.getVkPipeline());
  cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, pipeline.getVkPipelineLayout(), 0, {set.getVkSet()}, {});
  cmd.pushConstants(pipeline.getVkPipelineLayout(), vk::ShaderStageFlagBits::eVertex, 0, sizeof(push), &push);
  cmd.bindIndexBuffer(indices.get(), 0, vk::IndexType::eUint32);
  cmd.drawIndexedIndirect(f.indirect.get(), 0, 1, sizeof(vk::DrawIndexedIndirectCommand));
}
