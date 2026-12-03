#version 460

// A light's stencil volume (`gfx/light_volumes.rs`), drawn for the depth test
// alone: `gfx/vulkan/deferred.rs` counts its faces' failures into the stencil.

layout(location = 0) in vec3 position;

layout(push_constant) uniform Push {
    // The frame's jittered view-projection times the volume's model, so the
    // faces are tested against the depth the basepass rasterised.
    mat4 clip_from_volume;
} push;

void main() {
    vec4 clip = push.clip_from_volume * vec4(position, 1.0);
    // Held on the far plane, reversed depth's zero, rather than clipped by
    // it: a back face cut away there would leave every surface in front of it
    // uncounted. Only a triangle crossing the plane is bent by this, toward
    // depths just in front of it, where few surfaces are. A vertex behind the
    // eye already has a positive z.
    clip.z = max(clip.z, 0.0);
    gl_Position = clip;
}
