#version 450
layout(early_fragment_tests) in;

layout(set = 0, binding = 0) uniform sampler2D heightMap;
layout(set = 0, binding = 1) uniform sampler2D albedoAtlas;
layout(set = 0, binding = 2) uniform sampler2D roughnessAtlas;
layout(set = 0, binding = 3) uniform sampler2D detailHeightAtlas;

layout(push_constant) uniform DrawSettings {
    mat4 viewProj;
    vec4 light;
    vec4 eye;
    vec4 detail;
    vec4 levels;
} params;

layout(location = 0) in vec2 iUV;
layout(location = 1) in vec3 iWorld;

layout(location = 0) out vec4 outAlbedo;
layout(location = 1) out vec4 outNormal;
layout(location = 2) out vec4 outMaterial;

vec2 octEncode(vec3 n) {
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    vec2 p = n.xy;
    if (n.z < 0.0) p = (1.0 - abs(p.yx)) * mix(vec2(-1.0), vec2(1.0), greaterThanEqual(p, vec2(0.0)));
    return p * 0.5 + 0.5;
}

vec2 materialUV(int m, vec2 localUV) {
    float scale = max(length(dFdx(localUV)), length(dFdy(localUV))) * 1024.0;
    float lod = clamp(ceil(log2(max(scale, 0.00001))), 0.0, 10.0);
    float inset = 0.5 * exp2(lod) / 1024.0;
    vec2 texelSafe = clamp(fract(localUV), vec2(inset), vec2(1.0 - inset));
    return vec2((float(m) + texelSafe.x) * 0.25, texelSafe.y);
}

struct Surface { vec3 albedo; float roughness; vec2 slope; };
Surface material(int m, vec2 uv) {
    vec2 localUV = uv * params.detail.x;
    vec2 a = materialUV(m, localUV);
    Surface r;
    vec2 ddxUV = dFdx(localUV) * vec2(0.25, 1.0);
    vec2 ddyUV = dFdy(localUV) * vec2(0.25, 1.0);
    r.albedo = textureGrad(albedoAtlas, a, ddxUV, ddyUV).rgb;
    r.roughness = textureGrad(roughnessAtlas, a, ddxUV, ddyUV).r;

    vec2 stepUV = vec2(1.0 / 1024.0);
    float dhdx = textureGrad(detailHeightAtlas, materialUV(m, localUV + vec2(stepUV.x, 0)), ddxUV, ddyUV).r
                - textureGrad(detailHeightAtlas, materialUV(m, localUV - vec2(stepUV.x, 0)), ddxUV, ddyUV).r;
    float dhdy = textureGrad(detailHeightAtlas, materialUV(m, localUV + vec2(0, stepUV.y)), ddxUV, ddyUV).r
                - textureGrad(detailHeightAtlas, materialUV(m, localUV - vec2(0, stepUV.y)), ddxUV, ddyUV).r;
    r.slope = vec2(dhdx, dhdy);
    return r;
}

void main() {
    const float pixelWorldStep = 100.0 / 1024.0;
    const vec2 stepUV = vec2(1.0 / 1024.0);
    float hL = max(textureLod(heightMap, clamp(iUV - vec2(stepUV.x,0), 0.0, 1.0), 0).r, 0.0);
    float hR = max(textureLod(heightMap, clamp(iUV + vec2(stepUV.x,0), 0.0, 1.0), 0).r, 0.0);
    float hD = max(textureLod(heightMap, clamp(iUV - vec2(0,stepUV.y), 0.0, 1.0), 0).r, 0.0);
    float hU = max(textureLod(heightMap, clamp(iUV + vec2(0,stepUV.y), 0.0, 1.0), 0).r, 0.0);
    vec2 geomSlope = vec2(hR - hL, hU - hD) / (2.0 * pixelWorldStep);
    float h = textureLod(heightMap, iUV, 0).r;

    if (h < 0.0) {
        float depth = smoothstep(0.02, 0.60, -h);
        vec3 water = mix(vec3(0.12, 0.62, 0.70), vec3(0.03, 0.19, 0.32), depth);
        outAlbedo = vec4(water, 1.0);
        outNormal = vec4(octEncode(vec3(0.0, 1.0, 0.0)), 0.0, 1.0);
        outMaterial = vec4(0.12, 0.0, 1.0, 1.0);
        return;
    }

    float t01 = smoothstep(params.levels.x - 1.5, params.levels.x + 1.5, h);
    float t12 = smoothstep(params.levels.y - 2.0, params.levels.y + 2.0, h);
    float t23 = smoothstep(params.levels.z - 2.5, params.levels.z + 2.5, h);
    float w0 = 1.0 - t01;
    float w1 = t01 * (1.0-t12);
    float w2 = t01 * t12 * (1.0-t23);
    float w3 = t01 * t12 * t23;
    Surface sand = material(0, iUV);
    Surface grass = material(1, iUV);
    Surface rock = material(2, iUV);
    Surface snow = material(3, iUV);
    sand.albedo *= vec3(1.10, 1.05, 0.96);
    grass.albedo = mix(grass.albedo * vec3(0.82, 1.14, 0.96),
                       vec3(0.10, 0.17, 0.040), 0.42);
    rock.albedo *= vec3(0.99, 1.05, 1.10);
    snow.albedo = mix(snow.albedo, vec3(0.93, 0.95, 0.98), 0.35);
    vec3 albedo = sand.albedo*w0 + grass.albedo*w1 + rock.albedo*w2 + snow.albedo*w3;
    albedo *= 1.06;
    float roughness = clamp(sand.roughness*w0 + grass.roughness*w1 +
                            rock.roughness*w2 + snow.roughness*w3 + params.detail.z, 0.08, 1.0);
    vec2 bump = sand.slope*w0 + grass.slope*w1 + rock.slope*w2 + snow.slope*w3;
    vec3 N = normalize(vec3(-(geomSlope.x + bump.x * params.detail.y), 1.0,
                             -(geomSlope.y + bump.y * params.detail.y)));
    outAlbedo = vec4(albedo, 1.0);
    outNormal = vec4(octEncode(N), 0.0, 1.0);
    outMaterial = vec4(roughness, 0.0, 1.0, 1.0);
}
