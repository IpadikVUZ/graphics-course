set(GRASS_ASSETS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/assets")

add_executable(grass
  main.cpp
  App.cpp
  Renderer.cpp
  WorldRenderer.cpp
  RockField.cpp
  GrassField.cpp
  Sky.cpp
  ToneMapper.cpp
)
target_compile_definitions(grass PRIVATE
  GRASS_ASSETS_ROOT="${GRASS_ASSETS_DIR}/"
)
target_link_libraries(grass PRIVATE glfw etna glm::glm wsi gui scene render_utils)

target_add_shaders(grass
  shaders/terrain.vert
  shaders/terrain.frag
  shaders/generate.comp
  shaders/rocks.vert
  shaders/rocks.frag
  shaders/grass_generate.comp
  shaders/grass.vert
  shaders/grass.frag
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

target_compile_definitions(grass PRIVATE GRASS_TEXTURES_ROOT=\"${CMAKE_CURRENT_SOURCE_DIR}/textures/\")
