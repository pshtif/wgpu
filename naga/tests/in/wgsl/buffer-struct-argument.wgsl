// A struct loaded from a buffer and passed to a function by value: the
// SPIR-V backend rebuilds it member by member before the call (Adreno 830's
// Vulkan driver read the members of the loaded value from wrong offsets).
struct Inner {
    a: vec3<f32>,
    b: f32,
}

struct Light {
    position: vec3<f32>,
    kind: u32,
    color: vec3<f32>,
    intensity: f32,
    inner: Inner,
}

@group(0) @binding(0) var<storage, read> lights: array<Light>;
@group(0) @binding(1) var<uniform> main_light: Light;

fn radiance(l: Light) -> vec3<f32> {
    return l.color * l.intensity + l.inner.a * l.inner.b;
}

@fragment
fn main() -> @location(0) vec4<f32> {
    let local = Light(vec3(0.0), 0u, vec3(1.0), 1.0, Inner(vec3(0.0), 0.0));
    return vec4(radiance(lights[0]) + radiance(main_light) + radiance(local), 1.0);
}
