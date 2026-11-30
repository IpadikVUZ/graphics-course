#version 450
struct Blade { vec4 positionHeight; vec4 widthAngleColorPhase; };
layout(std430, set = 0, binding = 0) readonly buffer Visible { Blade blades[]; } visible;
layout(push_constant) uniform Settings {
    mat4 viewProj;
    vec4 wind;
} p;
layout(location = 0) out vec3 oNormal;
layout(location = 1) out vec3 oColor;
invariant gl_Position;
void main() {
    Blade blade = visible.blades[gl_InstanceIndex];
    vec3 base = blade.positionHeight.xyz;
    float h = blade.positionHeight.w;
    float width = blade.widthAngleColorPhase.x;
    float angle = blade.widthAngleColorPhase.y;
    float variant = blade.widthAngleColorPhase.z;
    float phase = blade.widthAngleColorPhase.w;
    int vertex = gl_VertexIndex;
    float t = float(vertex / 2) * 0.25;
    float side = vertex == 8 ? 0.0 : (vertex % 2 == 0 ? -0.5 : 0.5);
    vec3 right = vec3(cos(angle), 0.0, sin(angle));
    vec3 forward = vec3(-right.z, 0.0, right.x);
    vec3 windDir = vec3(p.wind.x, 0.0, p.wind.y);
    float wave = 0.55*sin(p.wind.w + dot(base.xz, p.wind.xy)*0.45 + phase) +
                 0.25*sin(p.wind.w*1.73 - dot(base.xz, vec2(0.21,0.33)) + phase*0.7);
    vec3 bend = h*(forward*0.25 + windDir*p.wind.z*wave);
    vec3 pos = base + vec3(0,h*t,0) + bend*t*t + right*side*width*(1.0-t);
    vec3 tangent = normalize(vec3(0,h,0) + 2.0*bend*t);
    oNormal = normalize(cross(right, tangent));
    vec3 root = mix(vec3(0.035,0.075,0.012), vec3(0.075,0.13,0.020), variant);
    vec3 tip = mix(vec3(0.105,0.23,0.025), vec3(0.22,0.29,0.045), variant);
    oColor = mix(root, tip, sqrt(t));
    gl_Position = p.viewProj * vec4(pos, 1.0);
}
