#version 450

layout(set=0, binding=0) uniform sampler2D srcAlbedo;
layout(set=0, binding=1) uniform sampler2D srcNormal;
layout(set=0, binding=2) uniform sampler2D srcMaterial;
layout(set=0, binding=3) uniform sampler2D depthTexture;
layout(set=0, binding=4) uniform sampler2D decalAlbedo;
layout(set=0, binding=5) uniform sampler2D decalNormals;
layout(set=0, binding=6) uniform sampler2D decalRoughness;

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
layout(location=0) flat in vec3 faceNormal;
layout(location=0) out vec4 outAlbedo;
layout(location=1) out vec4 outNormal;
layout(location=2) out vec4 outMaterial;

vec3 octDecode(vec2 e) {
    vec2 f = e * 2.0 - 1.0;
    vec3 n = vec3(f, 1.0 - abs(f.x) - abs(f.y));
    if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * mix(vec2(-1.0), vec2(1.0), greaterThanEqual(n.xy, vec2(0.0)));
    return normalize(n);
}
vec2 octEncode(vec3 n) {
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    vec2 p = n.xy;
    if (n.z < 0.0) p = (1.0 - abs(p.yx)) * mix(vec2(-1.0), vec2(1.0), greaterThanEqual(p, vec2(0.0)));
    return p * 0.5 + 0.5;
}

void main() {
    Decal decal = decals.items[int(params.settings.x)];
    // Keep only exit faces of the convex box. This also works inside the volume
    // and does not depend on the projection's winding convention.
    vec3 localEye = (decal.worldToBox * vec4(params.eye.xyz, 1.0)).xyz;
    if (dot(faceNormal, localEye) >= 1.0) discard;

    ivec2 pixel = ivec2(gl_FragCoord.xy);
    float depth = texelFetch(depthTexture, pixel, 0).r;
    if (depth >= 1.0) discard;
    vec2 uv = gl_FragCoord.xy / vec2(textureSize(depthTexture, 0));
    vec4 h = params.invViewProj * vec4(uv * 2.0 - 1.0, depth, 1.0);
    vec3 world = h.xyz / h.w;
    vec3 local = (decal.worldToBox * vec4(world, 1.0)).xyz;
    if (any(greaterThan(abs(local), vec3(1.0)))) discard;

    vec2 localUV = clamp(local.xz * 0.5 + 0.5, vec2(0.002), vec2(0.998));
    vec2 atlasUV = vec2((decal.controls.w + localUV.x) * 0.25, localUV.y);
    // Atlas has a single mip level; explicit LOD avoids derivatives across discarded fragments.
    vec4 paint = textureLod(decalAlbedo, atlasUV, 0.0);
    float alpha = clamp(paint.a * decal.controls.x * params.settings.y, 0.0, 1.0);
    if (alpha <= 0.0001) discard;

    vec4 originalColor = texelFetch(srcAlbedo, pixel, 0);
    vec2 originalNormal = texelFetch(srcNormal, pixel, 0).rg;
    vec4 originalMaterial = texelFetch(srcMaterial, pixel, 0);
    vec4 bump = textureLod(decalNormals, atlasUV, 0.0);
    vec4 rough = textureLod(decalRoughness, atlasUV, 0.0);
    outAlbedo = vec4(mix(originalColor.rgb, paint.rgb * decal.tint.rgb, alpha), originalColor.a);
    outMaterial = originalMaterial;
    outNormal = vec4(originalNormal, 0.0, 1.0);

    float normalAlpha = clamp(alpha * bump.a * decal.controls.y * params.settings.z, 0.0, 1.0);
    vec3 N = octDecode(originalNormal);
    vec3 X = normalize(decal.boxToWorld[0].xyz);
    vec3 Z = normalize(decal.boxToWorld[2].xyz);
    // Project the decal's tangent axes onto the existing surface so a flat
    // normal map leaves the underlying terrain/rock normal unchanged.
    vec3 T = X - N * dot(X, N);
    if (dot(T, T) < 0.00001) T = Z - N * dot(Z, N);
    T = normalize(T);
    vec3 B = normalize(cross(N, T));
    if (dot(B, Z) < 0.0) B = -B;
    vec3 tang = normalize(bump.rgb * 2.0 - 1.0);
    vec3 projectedNormal = normalize(T * tang.x + B * tang.y + N * tang.z);
    if (normalAlpha > 0.0)
        outNormal.rg = octEncode(normalize(mix(N, projectedNormal, normalAlpha)));

    float roughAlpha = clamp(alpha * rough.a * decal.controls.z * params.settings.w, 0.0, 1.0);
    outMaterial.r = mix(originalMaterial.r, rough.r, roughAlpha);
    // Metalness and AO are intentionally preserved.
}
