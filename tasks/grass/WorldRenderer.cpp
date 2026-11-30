#include "WorldRenderer.hpp"
#include "PipelineDepth.hpp"
#include "GBufferFormats.hpp"
#include <etna/GlobalContext.hpp>
#include <etna/Etna.hpp>
#include <etna/PipelineManager.hpp>
#include <etna/RenderTargetStates.hpp>
#include <etna/Profiling.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/ext/matrix_clip_space.hpp>
#include <limits>
#include <imgui.h>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <vector>
#include <span>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace
{
constexpr vk::PipelineStageFlags2 kDepthStages =
    vk::PipelineStageFlagBits2::eEarlyFragmentTests | vk::PipelineStageFlagBits2::eLateFragmentTests;
constexpr vk::AccessFlags2 kDepthRead = vk::AccessFlagBits2::eDepthStencilAttachmentRead;

void viewport(vk::CommandBuffer cmd, glm::uvec2 res)
{
  cmd.setViewport(0, {vk::Viewport{0.f, 0.f, float(res.x), float(res.y), 0.f, 1.f}});
  cmd.setScissor(0, {vk::Rect2D{{0, 0}, {res.x, res.y}}});
}

void beginRender(vk::CommandBuffer cmd, glm::uvec2 res,
                 std::span<const vk::ImageView> colorViews, bool clearColors,
                 vk::ImageView depthView = {}, bool clearDepth = false, bool loadColors = false,
                 const vk::Rect2D* renderBounds = nullptr, float depthClear = 1.f)
{
  std::array<vk::RenderingAttachmentInfo, 3> colors{};
  for (size_t i = 0; i < colorViews.size(); ++i)
  {
    colors[i].imageView = colorViews[i];
    colors[i].imageLayout = vk::ImageLayout::eColorAttachmentOptimal;
    colors[i].loadOp = clearColors ? vk::AttachmentLoadOp::eClear :
        (loadColors ? vk::AttachmentLoadOp::eLoad : vk::AttachmentLoadOp::eDontCare);
    colors[i].storeOp = vk::AttachmentStoreOp::eStore;
    colors[i].clearValue.color = vk::ClearColorValue(std::array<float, 4>{0.f, 0.f, 0.f, 0.f});
  }
  vk::RenderingAttachmentInfo depth{};
  if (depthView)
  {
    depth.imageView = depthView;
    depth.imageLayout = clearDepth ? vk::ImageLayout::eDepthStencilAttachmentOptimal :
                                     vk::ImageLayout::eDepthStencilReadOnlyOptimal;
    depth.loadOp = clearDepth ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad;
    depth.storeOp = clearDepth ? vk::AttachmentStoreOp::eStore : vk::AttachmentStoreOp::eNone;
    depth.clearValue.depthStencil = vk::ClearDepthStencilValue{depthClear, 0};
  }
  vk::RenderingInfo info{};
  info.renderArea = renderBounds ? *renderBounds : vk::Rect2D{{0, 0}, {res.x, res.y}};
  info.layerCount = 1;
  info.colorAttachmentCount = uint32_t(colorViews.size());
  info.pColorAttachments = colorViews.empty() ? nullptr : colors.data();
  info.pDepthAttachment = depthView ? &depth : nullptr;
  cmd.beginRendering(info);
  viewport(cmd, res);
}

void toSampled(vk::CommandBuffer cmd, const etna::Image& image, vk::ImageAspectFlagBits aspect)
{
  etna::set_state(cmd, image.get(), vk::PipelineStageFlagBits2::eFragmentShader,
                  vk::AccessFlagBits2::eShaderSampledRead,
                  aspect == vk::ImageAspectFlagBits::eDepth ?
                      vk::ImageLayout::eDepthStencilReadOnlyOptimal :
                      vk::ImageLayout::eShaderReadOnlyOptimal,
                  aspect);
}

void toColorAttachment(vk::CommandBuffer cmd, const etna::Image& image, bool load = false)
{
  vk::AccessFlags2 access = vk::AccessFlagBits2::eColorAttachmentWrite;
  if (load) access |= vk::AccessFlagBits2::eColorAttachmentRead;
  etna::set_state(cmd, image.get(), vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                  access,
                  vk::ImageLayout::eColorAttachmentOptimal, vk::ImageAspectFlagBits::eColor);
}

// Conservative screen bounds of the decal. When it intersects the eye plane,
// use the whole viewport for the snapshot; rasterization is still a box draw.
vk::Rect2D decalBounds(const glm::mat4& boxToClip, glm::uvec2 res)
{
  glm::vec2 lo(1.f), hi(-1.f);
  for (int z : {-1, 1})
    for (int y : {-1, 1})
      for (int x : {-1, 1})
      {
        const glm::vec4 p = boxToClip * glm::vec4(float(x), float(y), float(z), 1.f);
        if (p.w <= 0.0001f) return vk::Rect2D{{0, 0}, {res.x, res.y}};
        lo = glm::min(lo, glm::vec2(p) / p.w);
        hi = glm::max(hi, glm::vec2(p) / p.w);
      }
  if (lo.x >= 1.f || lo.y >= 1.f || hi.x <= -1.f || hi.y <= -1.f)
    return vk::Rect2D{{0, 0}, {0, 0}};
  const glm::vec2 a = (glm::clamp(lo, glm::vec2(-1.f), glm::vec2(1.f)) * 0.5f + 0.5f) * glm::vec2(res);
  const glm::vec2 b = (glm::clamp(hi, glm::vec2(-1.f), glm::vec2(1.f)) * 0.5f + 0.5f) * glm::vec2(res);
  const int32_t x0 = std::max(0, int32_t(std::floor(a.x)) - 1);
  const int32_t y0 = std::max(0, int32_t(std::floor(a.y)) - 1);
  const int32_t x1 = std::min(int32_t(res.x), int32_t(std::ceil(b.x)) + 1);
  const int32_t y1 = std::min(int32_t(res.y), int32_t(std::ceil(b.y)) + 1);
  return vk::Rect2D{{x0, y0}, {uint32_t(x1 - x0), uint32_t(y1 - y0)}};
}

vk::PipelineRasterizationStateCreateInfo rasterState()
{
  return vk::PipelineRasterizationStateCreateInfo{
    .polygonMode = vk::PolygonMode::eFill,
    .cullMode = vk::CullModeFlagBits::eNone,
    .frontFace = vk::FrontFace::eCounterClockwise,
    .lineWidth = 1.f,
  };
}
}

void WorldRenderer::resizeDepth(glm::uvec2 res)
{
  resolution = res;
  auto& ctx = etna::get_context();
  depth = ctx.createImage(etna::Image::CreateInfo{
    .extent = vk::Extent3D{res.x, res.y, 1},
    .name = "terrain_depth",
    .format = vk::Format::eD32Sfloat,
    .imageUsage = vk::ImageUsageFlagBits::eDepthStencilAttachment |
                  vk::ImageUsageFlagBits::eSampled,
  });
  hdr = ctx.createImage(etna::Image::CreateInfo{
    .extent = vk::Extent3D{res.x, res.y, 1},
    .name = "hdr_lighting_b10g11r11_ufloat",
    .format = vk::Format::eB10G11R11UfloatPack32,
    .imageUsage = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled,
  });
  if (tonemapperReady) tonemapper.resize(res);
  for (uint32_t format = 0; format < 2; ++format)
    for (uint32_t ping = 0; ping < 2; ++ping)
    {
      auto createGImage = [&](const char* name, vk::Format imageFormat) {
        return ctx.createImage(etna::Image::CreateInfo{
          .extent = vk::Extent3D{res.x, res.y, 1},
          .name = name,
          .format = imageFormat,
          .imageUsage = vk::ImageUsageFlagBits::eColorAttachment |
                        vk::ImageUsageFlagBits::eSampled |
                        vk::ImageUsageFlagBits::eTransferSrc |
                        vk::ImageUsageFlagBits::eTransferDst,
        });
      };
      auto& gb = gBuffers[format][ping];
      gb.albedo = createGImage(ping ? "DecalSnapshot_Albedo" : "G0_Albedo", gbuffer::formats[format][0]);
      gb.normal = createGImage(ping ? "DecalSnapshot_Normal" : "G1_WorldNormal_OctRG", gbuffer::formats[format][1]);
      gb.material = createGImage(ping ? "DecalSnapshot_Material" : "G2_Material_Roughness_Metallic_AO", gbuffer::formats[format][2]);
    }
}

void WorldRenderer::allocateResources(glm::uvec2 res)
{
  resizeDepth(res);
  auto& ctx = etna::get_context();
  shadowMap = ctx.createImage(etna::Image::CreateInfo{
    .extent = vk::Extent3D{kShadowSize, kShadowSize, 1},
    .name = "SunShadowMap_4096_D32_ReversedZ",
    .format = vk::Format::eD32Sfloat,
    .imageUsage = vk::ImageUsageFlagBits::eDepthStencilAttachment |
                  vk::ImageUsageFlagBits::eSampled,
  });
  shadowUniform = ctx.createBuffer(etna::Buffer::CreateInfo{
    .size = sizeof(ShadowSettings),
    .bufferUsage = vk::BufferUsageFlagBits::eUniformBuffer | vk::BufferUsageFlagBits::eTransferDst,
    .name = "SunShadowSettings",
  });
  heightMap = ctx.createImage(etna::Image::CreateInfo{
    .extent = vk::Extent3D{1024, 1024, 1},
    .name = "terrain_height_R32_SFLOAT",
    .format = vk::Format::eR32Sfloat,
    .imageUsage = vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled,
  });
  const auto createMaterialAtlas = [&](const char* name, vk::Format format) {
    auto info = etna::Image::CreateInfo{
      .extent = vk::Extent3D{kAtlasWidth, kAtlasHeight, 1},
      .name = name,
      .format = format,
      .imageUsage = vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled,
    };
    info.mipLevels = kTextureMipLevels;
    return ctx.createImage(info);
  };
  albedoAtlas = createMaterialAtlas("PBR_albedo_sand_grass_rock_snow", vk::Format::eR8G8B8A8Srgb);
  roughnessAtlas = createMaterialAtlas("PBR_roughness_sand_grass_rock_snow", vk::Format::eR8Unorm);
  detailHeightAtlas = createMaterialAtlas("PBR_detail_height_sand_grass_rock_snow", vk::Format::eR8Unorm);

  constexpr std::array<const char*, 3> files = {
    "albedo_mips.bin", "roughness_mips.bin", "detail_height_mips.bin"
  };
  constexpr std::array<uint32_t, 3> bytesPerPixel = {4, 1, 1};
  for (size_t i = 0; i < files.size(); ++i)
  {
    vk::DeviceSize size = 0;
    for (uint32_t mip = 0; mip < kTextureMipLevels; ++mip)
      size += vk::DeviceSize(kAtlasWidth >> mip) * (kAtlasHeight >> mip) * bytesPerPixel[i];

    const auto path = std::filesystem::path(GRASS_TEXTURES_ROOT) / files[i];
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input || input.tellg() != static_cast<std::streamoff>(size))
      throw std::runtime_error("Missing or invalid terrain texture: " + path.string());
    input.seekg(0);

    textureStaging[i] = ctx.createBuffer(etna::Buffer::CreateInfo{
      .size = size,
      .bufferUsage = vk::BufferUsageFlagBits::eTransferSrc,
      .memoryUsage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
      .allocationCreate =
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
      .name = files[i],
    });
    input.read(reinterpret_cast<char*>(textureStaging[i].data()), static_cast<std::streamsize>(size));
    if (!input)
      throw std::runtime_error("Could not read terrain texture: " + path.string());
  }
  materialSampler = ctx.getDevice().createSamplerUnique(vk::SamplerCreateInfo{
    .magFilter = vk::Filter::eLinear,
    .minFilter = vk::Filter::eLinear,
    .mipmapMode = vk::SamplerMipmapMode::eLinear,
    .addressModeU = vk::SamplerAddressMode::eClampToEdge,
    .addressModeV = vk::SamplerAddressMode::eClampToEdge,
    .addressModeW = vk::SamplerAddressMode::eClampToEdge,
    .maxLod = static_cast<float>(kTextureMipLevels - 1),
  }).value;

  auto createDecalTexture = [&](const char* name) {
    return ctx.createImage(etna::Image::CreateInfo{
      .extent = vk::Extent3D{1024, 256, 1},
      .name = name,
      .format = vk::Format::eR8G8B8A8Unorm,
      .imageUsage = vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled,
    });
  };
  decalAlbedo = createDecalTexture("decals_albedo_opacity_atlas");
  decalNormals = createDecalTexture("decals_tangent_normals_atlas");
  decalRoughness = createDecalTexture("decals_roughness_atlas");
  sampler = etna::Sampler(etna::Sampler::CreateInfo{.name = "terrain_linear_sampler"});
  gbufferSampler = ctx.getDevice().createSamplerUnique(vk::SamplerCreateInfo{
    .magFilter = vk::Filter::eNearest,
    .minFilter = vk::Filter::eNearest,
    .mipmapMode = vk::SamplerMipmapMode::eNearest,
    .addressModeU = vk::SamplerAddressMode::eClampToEdge,
    .addressModeV = vk::SamplerAddressMode::eClampToEdge,
    .addressModeW = vk::SamplerAddressMode::eClampToEdge,
  }).value;

  std::vector<uint32_t> meshIndices;
  meshIndices.reserve(kIndexCount);
  for (uint32_t y = 0; y < kGridCells; ++y)
    for (uint32_t x = 0; x < kGridCells; ++x)
    {
      const uint32_t a = y * (kGridCells + 1) + x;
      const uint32_t b = a + 1;
      const uint32_t c = a + kGridCells + 1;
      const uint32_t d = c + 1;
      meshIndices.insert(meshIndices.end(), {a, c, b, b, c, d});
    }
  indices = ctx.createBuffer(etna::Buffer::CreateInfo{
    .size = static_cast<vk::DeviceSize>(meshIndices.size() * sizeof(uint32_t)),
    .bufferUsage = vk::BufferUsageFlagBits::eIndexBuffer,
    .memoryUsage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
    .allocationCreate =
      VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
    .name = "terrain_256x256_index_grid",
  });
  std::memcpy(indices.data(), meshIndices.data(), meshIndices.size() * sizeof(uint32_t));
  for (auto& data : decalGpuBuffers)
    data = ctx.createBuffer(etna::Buffer::CreateInfo{
      .size = vk::DeviceSize(kDecalCount * sizeof(DecalGpu)),
      .bufferUsage = vk::BufferUsageFlagBits::eStorageBuffer,
      .memoryUsage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
      .allocationCreate = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                          VMA_ALLOCATION_CREATE_MAPPED_BIT,
      .name = "projective_decal_boxes",
    });
  rocks.allocateResources();
  grassField.allocateResources();
  sky.allocateResources();
  tonemapper.allocateResources(res);
  tonemapperReady = true;
  pendingGeneration = true;
  pendingDecalTextures = true;
}

void WorldRenderer::loadShaders()
{
  rocks.loadShaders();
  grassField.loadShaders();
  sky.loadShaders();
  tonemapper.loadShaders();
  etna::create_program("terrain_generate", {GRASS_SHADERS_ROOT "generate.comp.spv"});
  etna::create_program("decal_generate", {GRASS_SHADERS_ROOT "decal_generate.comp.spv"});
  etna::create_program("terrain_depth", {GRASS_SHADERS_ROOT "terrain.vert.spv"});
  etna::create_program("terrain_surface", {GRASS_SHADERS_ROOT "terrain.frag.spv",
                                             GRASS_SHADERS_ROOT "terrain.vert.spv"});
  etna::create_program("projective_decal", {GRASS_SHADERS_ROOT "decal.frag.spv",
                                             GRASS_SHADERS_ROOT "decal.vert.spv"});
  etna::create_program("deferred_lighting", {GRASS_SHADERS_ROOT "lighting.frag.spv",
                                               GRASS_SHADERS_ROOT "fullscreen.vert.spv"});
}

void WorldRenderer::setupPipelines(vk::Format swapchainFormat)
{
  auto& manager = etna::get_context().getPipelineManager();
  generatePipeline = manager.createComputePipeline("terrain_generate", {});
  generateDecalPipeline = manager.createComputePipeline("decal_generate", {});
  rocks.setupPipelines();
  grassField.setupPipelines();
  sky.setupPipeline();
  tonemapper.setupPipeline(swapchainFormat);

  auto depthInfo = etna::GraphicsPipeline::CreateInfo{
    .rasterizationConfig = rasterState(),
    .fragmentShaderOutput = {.colorAttachmentFormats = {},
                             .depthAttachmentFormat = vk::Format::eD32Sfloat},
  };
  depth_pipeline::configure(depthInfo, true, true, vk::CompareOp::eLess);
  depthPipeline = manager.createGraphicsPipeline("terrain_depth", depthInfo);
  depth_pipeline::configure(depthInfo, true, true, vk::CompareOp::eGreater);
  shadowPipeline = manager.createGraphicsPipeline("terrain_depth", depthInfo);

  for (uint32_t i = 0; i < 2; ++i)
  {
    auto surfaceInfo = etna::GraphicsPipeline::CreateInfo{
      .rasterizationConfig = rasterState(),
      .fragmentShaderOutput = {.colorAttachmentFormats = {gbuffer::formats[i][0], gbuffer::formats[i][1], gbuffer::formats[i][2]},
                               .depthAttachmentFormat = vk::Format::eD32Sfloat},
    };
    depth_pipeline::configure(surfaceInfo, true, false, vk::CompareOp::eEqual);
    geometryPipelines[i] = manager.createGraphicsPipeline("terrain_surface", surfaceInfo);

    auto decalInfo = etna::GraphicsPipeline::CreateInfo{
      .rasterizationConfig = rasterState(),
      .fragmentShaderOutput = {.colorAttachmentFormats = {gbuffer::formats[i][0], gbuffer::formats[i][1], gbuffer::formats[i][2]}},
    };
    depth_pipeline::configure(decalInfo, false, false, vk::CompareOp::eAlways);
    decalPipelines[i] = manager.createGraphicsPipeline("projective_decal", decalInfo);
  }
  auto lightingInfo = etna::GraphicsPipeline::CreateInfo{
    .rasterizationConfig = rasterState(),
    .fragmentShaderOutput = {.colorAttachmentFormats = {vk::Format::eB10G11R11UfloatPack32}},
  };
  depth_pipeline::configure(lightingInfo, false, false, vk::CompareOp::eAlways);
  lightingPipeline = manager.createGraphicsPipeline("deferred_lighting", lightingInfo);
}

void WorldRenderer::debugInput(const Keyboard&) {}

void WorldRenderer::update(const FramePacket& packet)
{
  const float aspect = static_cast<float>(resolution.x) / static_cast<float>(resolution.y);
  draw.viewProj = packet.mainCam.projTm(aspect) * packet.mainCam.viewTm();
  draw.eye = glm::vec4(packet.mainCam.position, 0.f);
  grassField.updateTime(packet.currentTime);
  lighting.invViewProj = glm::inverse(draw.viewProj);
  lighting.eye = draw.eye;
  lighting.light = glm::vec4(sky.sunDirection(), draw.light.w);
  lighting.options = glm::vec4(draw.detail.w, draw.levels.w, float(gbufferDebug), 0.f);

}

void WorldRenderer::drawGui()
{
  ImGui::Begin("Terrain");
  ImGui::SeparatorText("Noise");
  ImGui::SliderInt("Octaves", &noise.octaves, 1, 10);
  ImGui::SliderFloat("Scale", &noise.scale, 0.5f, 12.f);
  ImGui::SliderFloat("Persistence", &noise.persistence, 0.2f, 0.85f);
  ImGui::SliderFloat("Lacunarity", &noise.lacunarity, 1.5f, 3.5f);
  if (ImGui::Button("Regenerate"))
  {
    pendingGeneration = true;
    rocks.invalidate();
  }

  ImGui::SeparatorText("Lighting");
  ImGui::TextDisabled("Sun direction follows Procedural sky");
  ImGui::SliderFloat("Sunlight intensity", &draw.light.w, 0.1f, 15.f);
  ImGui::SliderFloat("Ambient strength", &draw.detail.w, 0.0f, 1.2f);
  ImGui::SeparatorText("Sun shadows (4096 x 4096, Reversed-Z)");
  ImGui::Checkbox("Enable shadows", &shadowsEnabled);
  ImGui::Checkbox("PCF 5x5", &pcfEnabled);
  ImGui::SliderFloat("Constant bias (world units)", &shadowMinBias, 0.f, 0.15f, "%.3f");
  ImGui::SliderFloat("Slope bias (world units)", &shadowSlopeBias, 0.f, 0.30f, "%.3f");
  ImGui::SeparatorText("Materials");
  ImGui::SliderFloat("Texture tiling", &draw.detail.x, 2.f, 40.f);
  ImGui::SliderFloat("Height detail", &draw.detail.y, 0.f, 2.5f);

  ImGui::SeparatorText("G-buffer and GPU profiling");
  ImGui::Checkbox("Compact G-buffer (RGBA8 / RG8 / RGBA8)", &compactGBuffer);
  const int bytesPerPixel = gbuffer::bytesPerPixel[compactGBuffer ? 0 : 1];
  const char* debugViews[] = {"Lit", "Albedo", "World normals", "Roughness", "Metallic", "AO", "Material (R/M/AO)", "Depth", "Shadow visibility", "Shadow map (Reversed-Z)"};
  ImGui::Combo("G-buffer view", &gbufferDebug, debugViews, IM_ARRAYSIZE(debugViews));
  const double mib = double(resolution.x) * resolution.y * (bytesPerPixel + 4) / (1024.0 * 1024.0);
  ImGui::Text("G-buffer: %d B/px + depth: 4 B/px", bytesPerPixel);
  ImGui::Text("Active attachments: %.2f MiB at %u x %u", mib, resolution.x, resolution.y);
  ImGui::Text("Active decal snapshot: %.2f MiB", double(resolution.x) * resolution.y * bytesPerPixel / (1024.0 * 1024.0));
  ImGui::TextUnformatted("GPU profiler: GBufferCompact / GBufferWide");

  ImGui::SeparatorText("Projective decals");
  ImGui::Checkbox("Enable decals", &decalsEnabled);
  ImGui::SliderFloat("Decal opacity", &globalDecalOpacity, 0.f, 1.f);
  ImGui::SliderFloat("Normal intensity", &globalDecalNormals, 0.f, 2.f);
  ImGui::SliderFloat("Roughness intensity", &globalDecalRoughness, 0.f, 2.f);
  constexpr const char* titles[kDecalCount] = {"Soil", "Moss", "Crack", "Wet patch", "More moss"};
  for (uint32_t i = 0; i < kDecalCount; ++i)
  {
    ImGui::PushID(int(i));
    auto& d = decals[i];
    if (ImGui::TreeNode(titles[i]))
    {
      ImGui::Checkbox("Enabled", &d.enabled);
      ImGui::SliderFloat("Opacity", &d.opacity, 0.f, 1.f);
      ImGui::SliderFloat("Normal", &d.normalStrength, 0.f, 2.f);
      ImGui::SliderFloat("Roughness", &d.roughnessStrength, 0.f, 2.f);
      ImGui::TreePop();
    }
    ImGui::PopID();
  }
  rocks.drawGui();
  grassField.drawGui();
  sky.drawGui();
  tonemapper.drawGui();
  ImGui::End();
}

void WorldRenderer::writeDecalBuffer(uint32_t slot)
{
  std::array<DecalGpu, kDecalCount> gpu{};
  for (uint32_t i = 0; i < kDecalCount; ++i)
  {
    const auto& d = decals[i];
    glm::mat4 m = glm::translate(glm::mat4(1.f), d.center);
    m = glm::rotate(m, glm::radians(d.yawDeg), glm::vec3(0.f, 1.f, 0.f));
    m = glm::scale(m, glm::max(d.halfSize, glm::vec3(0.1f)));
    gpu[i].boxToWorld = m;
    gpu[i].boxToClip = draw.viewProj * m;
    decalClipTransforms[i] = gpu[i].boxToClip;
    gpu[i].worldToBox = glm::inverse(m);
    gpu[i].tint = glm::vec4(d.tint, 1.f);
    gpu[i].controls = glm::vec4(d.opacity * (d.enabled ? 1.f : 0.f),
                               d.normalStrength, d.roughnessStrength, float(d.texture));
  }
  std::memcpy(decalGpuBuffers[slot].data(), gpu.data(), sizeof(gpu));
}

void WorldRenderer::generateMaps(vk::CommandBuffer cmd)
{
  const auto toStorage = [&](etna::Image& image) {
    etna::set_state(cmd, image.get(), vk::PipelineStageFlagBits2::eComputeShader,
                    vk::AccessFlagBits2::eShaderStorageWrite,
                    vk::ImageLayout::eGeneral, vk::ImageAspectFlagBits::eColor);
  };
  toStorage(heightMap);
  etna::flush_barriers(cmd);

  auto shader = etna::get_shader_program("terrain_generate");
  auto set = etna::create_descriptor_set(shader.getDescriptorLayoutId(0), cmd, {
    etna::Binding{0, heightMap.genBinding(vk::Sampler{}, vk::ImageLayout::eGeneral)},
  });
  cmd.bindPipeline(vk::PipelineBindPoint::eCompute, generatePipeline.getVkPipeline());
  cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute,
                         generatePipeline.getVkPipelineLayout(), 0, {set.getVkSet()}, {});
  cmd.pushConstants(generatePipeline.getVkPipelineLayout(),
                    vk::ShaderStageFlagBits::eCompute, 0, sizeof(noise), &noise);
  cmd.dispatch(32, 32, 1);

  const auto toSampled = [&](etna::Image& image) {
    etna::set_state(cmd, image.get(),
                    vk::PipelineStageFlagBits2::eVertexShader |
                      vk::PipelineStageFlagBits2::eFragmentShader |
                      vk::PipelineStageFlagBits2::eComputeShader,
                    vk::AccessFlagBits2::eShaderSampledRead,
                    vk::ImageLayout::eShaderReadOnlyOptimal,
                    vk::ImageAspectFlagBits::eColor);
  };
  toSampled(heightMap);
  etna::flush_barriers(cmd);
  pendingGeneration = false;
}

void WorldRenderer::uploadTextures(vk::CommandBuffer cmd)
{
  const std::array<etna::Image*, 3> atlases = {&albedoAtlas, &roughnessAtlas, &detailHeightAtlas};
  constexpr std::array<uint32_t, 3> bytesPerPixel = {4, 1, 1};

  const auto transition = [&](vk::ImageLayout oldLayout, vk::ImageLayout newLayout,
                              vk::PipelineStageFlags2 sourceStage, vk::AccessFlags2 sourceAccess,
                              vk::PipelineStageFlags2 targetStage, vk::AccessFlags2 targetAccess) {
    std::array<vk::ImageMemoryBarrier2, 3> barriers;
    for (size_t i = 0; i < atlases.size(); ++i)
      barriers[i] = vk::ImageMemoryBarrier2{
        .srcStageMask = sourceStage,
        .srcAccessMask = sourceAccess,
        .dstStageMask = targetStage,
        .dstAccessMask = targetAccess,
        .oldLayout = oldLayout,
        .newLayout = newLayout,
        .image = atlases[i]->get(),
        .subresourceRange = vk::ImageSubresourceRange{
          vk::ImageAspectFlagBits::eColor, 0, kTextureMipLevels, 0, 1},
      };
    cmd.pipelineBarrier2(vk::DependencyInfo{
      .imageMemoryBarrierCount = static_cast<uint32_t>(barriers.size()),
      .pImageMemoryBarriers = barriers.data(),
    });
  };

  transition(vk::ImageLayout::eUndefined, vk::ImageLayout::eTransferDstOptimal,
             vk::PipelineStageFlagBits2::eTopOfPipe, {},
             vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite);

  for (size_t i = 0; i < atlases.size(); ++i)
  {
    std::array<vk::BufferImageCopy, kTextureMipLevels> regions;
    vk::DeviceSize offset = 0;
    for (uint32_t mip = 0; mip < kTextureMipLevels; ++mip)
    {
      const uint32_t width = kAtlasWidth >> mip;
      const uint32_t height = kAtlasHeight >> mip;
      regions[mip] = vk::BufferImageCopy{
        .bufferOffset = offset,
        .imageSubresource = vk::ImageSubresourceLayers{vk::ImageAspectFlagBits::eColor, mip, 0, 1},
        .imageExtent = vk::Extent3D{width, height, 1},
      };
      offset += vk::DeviceSize(width) * height * bytesPerPixel[i];
    }
    cmd.copyBufferToImage(textureStaging[i].get(), atlases[i]->get(),
                          vk::ImageLayout::eTransferDstOptimal, regions);
  }

  transition(vk::ImageLayout::eTransferDstOptimal, vk::ImageLayout::eShaderReadOnlyOptimal,
             vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite,
             vk::PipelineStageFlagBits2::eFragmentShader, vk::AccessFlagBits2::eShaderSampledRead);
  pendingTextureUpload = false;
}

void WorldRenderer::generateDecalTextures(vk::CommandBuffer cmd)
{
  for (etna::Image* image : {&decalAlbedo, &decalNormals, &decalRoughness})
    etna::set_state(cmd, image->get(), vk::PipelineStageFlagBits2::eComputeShader,
                    vk::AccessFlagBits2::eShaderStorageWrite,
                    vk::ImageLayout::eGeneral, vk::ImageAspectFlagBits::eColor);
  etna::flush_barriers(cmd);
  auto shader = etna::get_shader_program("decal_generate");
  auto set = etna::create_descriptor_set(shader.getDescriptorLayoutId(0), cmd, {
    etna::Binding{0, decalAlbedo.genBinding(vk::Sampler{}, vk::ImageLayout::eGeneral)},
    etna::Binding{1, decalNormals.genBinding(vk::Sampler{}, vk::ImageLayout::eGeneral)},
    etna::Binding{2, decalRoughness.genBinding(vk::Sampler{}, vk::ImageLayout::eGeneral)},
  });
  cmd.bindPipeline(vk::PipelineBindPoint::eCompute, generateDecalPipeline.getVkPipeline());
  cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, generateDecalPipeline.getVkPipelineLayout(),
                         0, {set.getVkSet()}, {});
  cmd.dispatch(64, 16, 1);
  for (etna::Image* image : {&decalAlbedo, &decalNormals, &decalRoughness})
    toSampled(cmd, *image, vk::ImageAspectFlagBits::eColor);
  etna::flush_barriers(cmd);
  pendingDecalTextures = false;
}

void WorldRenderer::drawTerrain(vk::CommandBuffer cmd, bool depthOnly,
                                const DrawSettings& settings, bool shadowPass)
{
  auto shader = etna::get_shader_program(depthOnly ? "terrain_depth" : "terrain_surface");
  auto set = depthOnly ? etna::create_descriptor_set(shader.getDescriptorLayoutId(0), cmd, {
    etna::Binding{0, heightMap.genBinding(sampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
  }, BarrierBehavior::eSuppressBarriers) : etna::create_descriptor_set(shader.getDescriptorLayoutId(0), cmd, {
    etna::Binding{0, heightMap.genBinding(sampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
    etna::Binding{1, albedoAtlas.genBinding(materialSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
    etna::Binding{2, roughnessAtlas.genBinding(materialSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
    etna::Binding{3, detailHeightAtlas.genBinding(materialSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
  }, BarrierBehavior::eSuppressBarriers);
  auto& pipeline = shadowPass ? shadowPipeline :
      (depthOnly ? depthPipeline : geometryPipelines[compactGBuffer ? 0 : 1]);
  cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline.getVkPipeline());
  cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, pipeline.getVkPipelineLayout(),
                         0, {set.getVkSet()}, {});
  vk::ShaderStageFlags stages = vk::ShaderStageFlagBits::eVertex;
  if (!depthOnly) stages |= vk::ShaderStageFlagBits::eFragment;
  cmd.pushConstants(pipeline.getVkPipelineLayout(), stages, 0, sizeof(settings), &settings);
  cmd.bindIndexBuffer(indices.get(), 0, vk::IndexType::eUint32);
  cmd.drawIndexed(kIndexCount, 1, 0, 0, 0);
}

void WorldRenderer::updateShadowSettings()
{
  // Terrain is 100 x 100. Include its maximum procedural height and the
  // maximum possible radius of the scaled rock meshes in the scene bounds.
  const float rockPadding = rocks.maxCasterRadius() + 1.f;
  const glm::vec3 lo(-50.f - rockPadding, -rockPadding, -50.f - rockPadding);
  const glm::vec3 hi(50.f + rockPadding, 24.f * std::max(noise.heightScale, 0.f) + rockPadding,
                     50.f + rockPadding);
  const glm::vec3 center = (lo + hi) * 0.5f;
  const glm::vec3 sun = sky.sunDirection(); // from surface toward the sun
  const glm::vec3 up = std::abs(sun.y) > 0.99f ? glm::vec3(0.f, 0.f, 1.f) : glm::vec3(0.f, 1.f, 0.f);
  const glm::mat4 lightView = glm::lookAtRH(center + sun * (glm::length(hi - lo) + 10.f), center, up);
  glm::vec3 lightMin(std::numeric_limits<float>::max());
  glm::vec3 lightMax(-std::numeric_limits<float>::max());
  for (int z : {0, 1})
    for (int y : {0, 1})
      for (int x : {0, 1})
      {
        const glm::vec3 corner(x ? hi.x : lo.x, y ? hi.y : lo.y, z ? hi.z : lo.z);
        const glm::vec3 q(lightView * glm::vec4(corner, 1.f));
        lightMin = glm::min(lightMin, q);
        lightMax = glm::max(lightMax, q);
      }
  const float nearDistance = std::max(0.01f, -lightMax.z - 2.f);
  const float farDistance = -lightMin.z + 2.f;
  // Explicit Vulkan [0,1] clip depth and reversed near/far. Positive viewport
  // in both passes: xy NDC maps directly to texture coordinates.
  const glm::mat4 projection = glm::orthoRH_ZO(lightMin.x - 1.f, lightMax.x + 1.f,
      lightMin.y - 1.f, lightMax.y + 1.f, farDistance, nearDistance);
  shadowSettings.lightViewProj = projection * lightView;
  shadowSettings.controls = glm::vec4(shadowMinBias, shadowSlopeBias,
                                     1.f / (farDistance - nearDistance), pcfEnabled ? 1.f : 0.f);
}

void WorldRenderer::renderShadowMap(vk::CommandBuffer cmd, uint32_t frameSlot)
{
  ETNA_PROFILE_GPU(cmd, SunShadowMap);
  // Upload the light matrix separately to keep the 112-byte lighting push
  // constants below Vulkan's guaranteed 128-byte limit. The shared UBO is
  // ordered against the previous frame's fragment read on the graphics queue.
  vk::BufferMemoryBarrier2 uniformBarrier{
    .srcStageMask = vk::PipelineStageFlagBits2::eFragmentShader,
    .srcAccessMask = vk::AccessFlagBits2::eUniformRead,
    .dstStageMask = vk::PipelineStageFlagBits2::eTransfer,
    .dstAccessMask = vk::AccessFlagBits2::eTransferWrite,
    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
    .buffer = shadowUniform.get(), .offset = 0, .size = sizeof(ShadowSettings),
  };
  cmd.pipelineBarrier2(vk::DependencyInfo{.bufferMemoryBarrierCount = 1, .pBufferMemoryBarriers = &uniformBarrier});
  cmd.updateBuffer(shadowUniform.get(), 0, sizeof(ShadowSettings), &shadowSettings);
  uniformBarrier.srcStageMask = vk::PipelineStageFlagBits2::eTransfer;
  uniformBarrier.srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
  uniformBarrier.dstStageMask = vk::PipelineStageFlagBits2::eFragmentShader;
  uniformBarrier.dstAccessMask = vk::AccessFlagBits2::eUniformRead;
  cmd.pipelineBarrier2(vk::DependencyInfo{.bufferMemoryBarrierCount = 1, .pBufferMemoryBarriers = &uniformBarrier});

  etna::set_state(cmd, shadowMap.get(), kDepthStages,
      kDepthRead | vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
      vk::ImageLayout::eDepthStencilAttachmentOptimal, vk::ImageAspectFlagBits::eDepth);
  etna::flush_barriers(cmd);
  beginRender(cmd, {kShadowSize, kShadowSize}, {}, false, shadowMap.getView({}),
              true, false, nullptr, 0.f);
  if (shadowsEnabled || gbufferDebug == 8 || gbufferDebug == 9)
  {
    DrawSettings lightDraw = draw;
    lightDraw.viewProj = shadowSettings.lightViewProj;
    drawTerrain(cmd, true, lightDraw, true);
    rocks.render(cmd, heightMap, sampler, lightDraw, frameSlot, true, 0, true);
  }
  cmd.endRendering();
  toSampled(cmd, shadowMap, vk::ImageAspectFlagBits::eDepth);
  etna::flush_barriers(cmd);
}

void WorldRenderer::renderWorld(vk::CommandBuffer cmd, vk::Image target, vk::ImageView view, uint32_t frameSlot)
{
  if (pendingTextureUpload) uploadTextures(cmd);
  rocks.uploadPendingTextures(cmd);
  if (pendingGeneration) generateMaps(cmd);
  rocks.update(draw, noise);
  if (pendingDecalTextures) generateDecalTextures(cmd);
  sky.bakeIfNeeded(cmd);
  tonemapper.prepare(cmd);
  frameSlot %= 2;
  writeDecalBuffer(frameSlot);
  const uint32_t fmt = compactGBuffer ? 0 : 1;
  const vk::ImageView depthView = depth.getView({});
  updateShadowSettings();
  renderShadowMap(cmd, frameSlot);
  grassField.generate(cmd, heightMap, sampler, draw, frameSlot);

  {
    ETNA_PROFILE_GPU(cmd, DepthPrepass);
    etna::set_state(cmd, depth.get(), kDepthStages, kDepthRead |
                    vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
                    vk::ImageLayout::eDepthStencilAttachmentOptimal, vk::ImageAspectFlagBits::eDepth);
    etna::flush_barriers(cmd);
    beginRender(cmd, resolution, {}, false, depthView, true);
    drawTerrain(cmd, true, draw);
    rocks.render(cmd, heightMap, sampler, draw, frameSlot, true, fmt);
    grassField.render(cmd, draw, frameSlot, true, fmt);
    cmd.endRendering();
  }

  const auto fillGBuffer = [&] {
    auto& gb = gBuffers[fmt][0];
    toColorAttachment(cmd, gb.albedo);
    toColorAttachment(cmd, gb.normal);
    toColorAttachment(cmd, gb.material);
    etna::set_state(cmd, depth.get(), kDepthStages | vk::PipelineStageFlagBits2::eFragmentShader,
                    kDepthRead | vk::AccessFlagBits2::eShaderSampledRead,
                    vk::ImageLayout::eDepthStencilReadOnlyOptimal, vk::ImageAspectFlagBits::eDepth);
    etna::flush_barriers(cmd);
    const std::array<vk::ImageView,3> colors{gb.albedo.getView({}), gb.normal.getView({}), gb.material.getView({})};
    beginRender(cmd, resolution, colors, true, depthView);
    drawTerrain(cmd, false, draw);
    rocks.render(cmd, heightMap, sampler, draw, frameSlot, false, fmt);
    grassField.render(cmd, draw, frameSlot, false, fmt);
    cmd.endRendering();
  };
  if (compactGBuffer)
  {
    ETNA_PROFILE_GPU(cmd, GBufferCompact);
    fillGBuffer();
  }
  else
  {
    ETNA_PROFILE_GPU(cmd, GBufferWide);
    fillGBuffer();
  }

  auto& gb = gBuffers[fmt][0];
  auto& snapshot = gBuffers[fmt][1];
  const std::array<etna::Image*, 3> liveImages{&gb.albedo, &gb.normal, &gb.material};
  const std::array<etna::Image*, 3> snapshotImages{&snapshot.albedo, &snapshot.normal, &snapshot.material};

  if (decalsEnabled && globalDecalOpacity > 0.f)
  {
    ETNA_PROFILE_GPU(cmd, DecalPass);
    auto shader = etna::get_shader_program("projective_decal");
    for (uint32_t i = 0; i < kDecalCount; ++i)
    {
      if (!decals[i].enabled || decals[i].opacity <= 0.f) continue;
      const vk::Rect2D bounds = decalBounds(decalClipTransforms[i], resolution);
      if (!bounds.extent.width || !bounds.extent.height) continue;

      // Snapshot just the projected rectangle. Reading a separate image avoids
      // attachment feedback loops and permits correct blending of decoded normals.
      // Each decal reads the result of previous decals, including overlaps.
      for (size_t j = 0; j < liveImages.size(); ++j)
      {
        etna::set_state(cmd, liveImages[j]->get(), vk::PipelineStageFlagBits2::eTransfer,
                        vk::AccessFlagBits2::eTransferRead, vk::ImageLayout::eTransferSrcOptimal,
                        vk::ImageAspectFlagBits::eColor);
        etna::set_state(cmd, snapshotImages[j]->get(), vk::PipelineStageFlagBits2::eTransfer,
                        vk::AccessFlagBits2::eTransferWrite, vk::ImageLayout::eTransferDstOptimal,
                        vk::ImageAspectFlagBits::eColor);
      }
      etna::flush_barriers(cmd);
      const vk::ImageSubresourceLayers layer{vk::ImageAspectFlagBits::eColor, 0, 0, 1};
      const vk::Offset3D offset{bounds.offset.x, bounds.offset.y, 0};
      const std::array<vk::ImageCopy, 1> regions{vk::ImageCopy{layer, offset, layer, offset,
                                vk::Extent3D{bounds.extent.width, bounds.extent.height, 1}}};
      for (size_t j = 0; j < liveImages.size(); ++j)
      {
        cmd.copyImage(liveImages[j]->get(), vk::ImageLayout::eTransferSrcOptimal,
                      snapshotImages[j]->get(), vk::ImageLayout::eTransferDstOptimal, regions);
        toSampled(cmd, *snapshotImages[j], vk::ImageAspectFlagBits::eColor);
        toColorAttachment(cmd, *liveImages[j], true);
      }
      etna::flush_barriers(cmd);
      const std::array<vk::ImageView,3> colors{
        gb.albedo.getView({}), gb.normal.getView({}), gb.material.getView({})};
      // LOAD preserves every pixel outside the actual decal volume.
      beginRender(cmd, resolution, colors, false, {}, false, true, &bounds);
      cmd.setScissor(0, {bounds});
      auto descriptor = etna::create_descriptor_set(shader.getDescriptorLayoutId(0), cmd, {
        etna::Binding{0, snapshot.albedo.genBinding(gbufferSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
        etna::Binding{1, snapshot.normal.genBinding(gbufferSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
        etna::Binding{2, snapshot.material.genBinding(gbufferSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
        etna::Binding{3, depth.genBinding(gbufferSampler.get(), vk::ImageLayout::eDepthStencilReadOnlyOptimal)},
        etna::Binding{4, decalAlbedo.genBinding(sampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
        etna::Binding{5, decalNormals.genBinding(sampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
        etna::Binding{6, decalRoughness.genBinding(sampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
        etna::Binding{7, decalGpuBuffers[frameSlot].genBinding()},
      });
      auto& p = decalPipelines[fmt];
      cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, p.getVkPipeline());
      cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, p.getVkPipelineLayout(),
                             0, {descriptor.getVkSet()}, {});
      const DecalPush push{lighting.invViewProj, draw.eye,
                           glm::vec4(float(i), globalDecalOpacity, globalDecalNormals, globalDecalRoughness)};
      cmd.pushConstants(p.getVkPipelineLayout(), vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment,
                        0, sizeof(push), &push);
      cmd.draw(36, 1, 0, 0); // 12 triangles forming the oriented decal box.
      cmd.endRendering();
    }
  }
  for (auto* image : liveImages) toSampled(cmd, *image, vk::ImageAspectFlagBits::eColor);
  etna::flush_barriers(cmd);

  {
    ETNA_PROFILE_GPU(cmd, DeferredLightPass);
    toColorAttachment(cmd, hdr);
    etna::flush_barriers(cmd);
    const std::array<vk::ImageView,1> colors{hdr.getView({})};
    beginRender(cmd, resolution, colors, true);
    auto shader = etna::get_shader_program("deferred_lighting");
    auto descriptor = etna::create_descriptor_set(shader.getDescriptorLayoutId(0), cmd, {
      etna::Binding{0, gb.albedo.genBinding(gbufferSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
      etna::Binding{1, gb.normal.genBinding(gbufferSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
      etna::Binding{2, gb.material.genBinding(gbufferSampler.get(), vk::ImageLayout::eShaderReadOnlyOptimal)},
      etna::Binding{3, depth.genBinding(gbufferSampler.get(), vk::ImageLayout::eDepthStencilReadOnlyOptimal)},
      etna::Binding{4, sky.getBinding()},
      etna::Binding{5, shadowMap.genBinding(gbufferSampler.get(), vk::ImageLayout::eDepthStencilReadOnlyOptimal)},
      etna::Binding{6, shadowUniform.genBinding(0, sizeof(ShadowSettings))},
    }, BarrierBehavior::eSuppressBarriers);
    cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, lightingPipeline.getVkPipeline());
    cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, lightingPipeline.getVkPipelineLayout(),
                           0, {descriptor.getVkSet()}, {});

    lighting.light = glm::vec4(sky.sunDirection(), draw.light.w);
    lighting.options = glm::vec4(draw.detail.w, draw.levels.w, float(gbufferDebug), shadowsEnabled ? 1.f : 0.f);
    cmd.pushConstants(lightingPipeline.getVkPipelineLayout(), vk::ShaderStageFlagBits::eFragment,
                      0, sizeof(lighting), &lighting);
    cmd.draw(3, 1, 0, 0);
    cmd.endRendering();
  }

  etna::set_state(cmd, hdr.get(), vk::PipelineStageFlagBits2::eComputeShader |
                  vk::PipelineStageFlagBits2::eFragmentShader,
                  vk::AccessFlagBits2::eShaderSampledRead,
                  vk::ImageLayout::eShaderReadOnlyOptimal, vk::ImageAspectFlagBits::eColor);
  etna::flush_barriers(cmd);

  if (gbufferDebug == 0) tonemapper.measure(cmd, hdr, frameSlot);

  {
    ETNA_PROFILE_GPU(cmd, TonePostProcess);
    etna::set_state(cmd, target, vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                    vk::AccessFlagBits2::eColorAttachmentWrite,
                    vk::ImageLayout::eColorAttachmentOptimal, vk::ImageAspectFlagBits::eColor);
    etna::flush_barriers(cmd);
    const std::array<vk::ImageView, 1> colors{view};
    beginRender(cmd, resolution, colors, true);
    tonemapper.draw(cmd, hdr, frameSlot, gbufferDebug != 0);
    cmd.endRendering();
  }
}

