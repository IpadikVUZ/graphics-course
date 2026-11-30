#pragma once
#include <etna/GraphicsPipeline.hpp>

namespace depth_pipeline
{
inline void configure(etna::GraphicsPipeline::CreateInfo& info, bool test, bool write, vk::CompareOp comparison)
{
  info.depthConfig.depthTestEnable = test ? vk::True : vk::False;
  info.depthConfig.depthWriteEnable = write ? vk::True : vk::False;
  info.depthConfig.depthCompareOp = comparison;

  // Etna defaults to one color blend attachment. Dynamic rendering requires
  // one state per color attachment (zero for a depth-only pipeline).
  vk::PipelineColorBlendAttachmentState colorState{};
  colorState.blendEnable = vk::False;
  colorState.colorWriteMask = vk::ColorComponentFlagBits::eR |
    vk::ColorComponentFlagBits::eG | vk::ColorComponentFlagBits::eB |
    vk::ColorComponentFlagBits::eA;
  info.blendingConfig.attachments.assign(
    info.fragmentShaderOutput.colorAttachmentFormats.size(), colorState);
}
}
