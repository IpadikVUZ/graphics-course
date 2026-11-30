set(SHADOWMAP_ASSETS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/assets")

add_executable(shadowmap
  main.cpp
  App.cpp
  Renderer.cpp
  WorldRenderer.cpp
  RockField.cpp
  Sky.cpp
  ToneMapper.cpp
)
target_compile_definitions(shadowmap PRIVATE
  SHADOWMAP_ASSETS_ROOT="${SHADOWMAP_ASSETS_DIR}/"
)
target_link_libraries(shadowmap PRIVATE glfw etna glm::glm wsi gui scene render_utils)

target_add_shaders(shadowmap
  shaders/terrain.vert
  shaders/terrain.frag
  shaders/generate.comp
  shaders/rocks.vert
  shaders/rocks.frag
  shaders/fullscreen.vert
  shaders/lighting.frag
  shaders/decal.vert
  shaders/decal.frag
  shaders/decal_generate.comp
  shaders/sky_bake.comp
  shaders/luma_tiles.comp
  shaders/luma_range.comp
  shaders/luma_histogram.comp
  shaders/auto_exposure.comp
  shaders/post.frag
)

target_compile_definitions(shadowmap PRIVATE SHADOWMAP_TEXTURES_ROOT=\"${CMAKE_CURRENT_SOURCE_DIR}/textures/\")

