#pragma once
#include <etna/GraphicsPipeline.hpp>
#include <array>

namespace gbuffer
{
// Albedo (linear RGB), octahedral world normal (RG), material (roughness, metallic, AO).
inline constexpr std::array<std::array<vk::Format, 3>, 2> formats{{
  {vk::Format::eR8G8B8A8Unorm, vk::Format::eR8G8Unorm, vk::Format::eR8G8B8A8Unorm},
  {vk::Format::eR16G16B16A16Sfloat, vk::Format::eR16G16B16A16Sfloat,
   vk::Format::eR16G16B16A16Sfloat},
}};
inline constexpr std::array<int, 2> bytesPerPixel{10, 24};
}
