#version 450

struct Decal {
    mat4 worldToBox;
    mat4 boxToWorld;
    mat4 boxToClip;
    vec4 tint;
    vec4 controls;
};
layout(set=0, binding=7, std430) readonly buffer Decals { Decal items[]; } decals;
layout(push_constant) uniform DecalPush {
    mat4 invViewProj;
    vec4 eye;
    vec4 settings;
} params;

layout(location=0) flat out vec3 faceNormal;

const vec3 corners[8] = vec3[8](
    vec3(-1,-1,-1), vec3(1,-1,-1), vec3(1,1,-1), vec3(-1,1,-1),
    vec3(-1,-1, 1), vec3(1,-1, 1), vec3(1,1, 1), vec3(-1,1, 1));
const int indices[36] = int[36](
    0,3,2, 0,2,1, // -Z
    4,5,6, 4,6,7, // +Z
    0,4,7, 0,7,3, // -X
    1,2,6, 1,6,5, // +X
    0,1,5, 0,5,4, // -Y
    3,7,6, 3,6,2  // +Y
);
const vec3 normals[6] = vec3[6](vec3(0,0,-1), vec3(0,0,1), vec3(-1,0,0),
    vec3(1,0,0), vec3(0,-1,0), vec3(0,1,0));

void main() {
    vec3 localSurface = corners[indices[gl_VertexIndex]];
    faceNormal = normals[gl_VertexIndex / 6];
    gl_Position = decals.items[int(params.settings.x)].boxToClip * vec4(localSurface, 1.0);
    // The volume's exit can lie beyond the far plane even if the receiver is
    // visible. Retain its projected silhouette; scene depth is tested in frag.
    if (gl_Position.w > 0.0) gl_Position.z = min(gl_Position.z, gl_Position.w);
}
