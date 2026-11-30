#version 450
layout(early_fragment_tests) in;
layout(location = 0) in vec3 iNormal;
layout(location = 1) in vec3 iColor;
layout(location = 0) out vec4 outAlbedo;
layout(location = 1) out vec4 outNormal;
layout(location = 2) out vec4 outMaterial;
vec2 octEncode(vec3 n) {
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    vec2 p = n.xy;
    if (n.z < 0.0) p = (1.0-abs(p.yx))*mix(vec2(-1),vec2(1),greaterThanEqual(p,vec2(0)));
    return p*0.5+0.5;
}
void main() {
    // Two-sided foliage shading, with a modest upward normal bias.
    vec3 n = normalize(gl_FrontFacing ? iNormal : -iNormal);
    n = normalize(n + vec3(0.0,0.65,0.0));
    outAlbedo = vec4(iColor,1.0);
    outNormal = vec4(octEncode(n),0.0,1.0);
    outMaterial = vec4(0.85,0.0,0.9,1.0);
}
