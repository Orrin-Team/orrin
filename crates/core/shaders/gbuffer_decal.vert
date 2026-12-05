#version 460

// A decal's box, for `gbuffer_decal.frag`: the unit cube its decal projects
// through, from the vertex index alone, so the pass binds no vertex buffer.
// Each face winds counter-clockwise seen from outside, as every mesh does, and
// the pipeline culls the front ones: the back faces cover every pixel the box
// holds a surface at, the camera inside it included.

layout(push_constant) uniform Push {
    // The frame's jittered view-projection times the decal's box, which the
    // CPU keeps unmirrored so the faces stay wound as above.
    mat4 clip_from_decal;
} push;

const uint INDICES[36] = uint[](
    0, 6, 2, 0, 4, 6,
    1, 3, 7, 1, 7, 5,
    0, 1, 5, 0, 5, 4,
    2, 7, 3, 2, 6, 7,
    0, 3, 1, 0, 2, 3,
    4, 5, 7, 4, 7, 6
);

void main() {
    // Bit 0 of a corner is its x, bit 1 its y, bit 2 its z.
    uint corner = INDICES[gl_VertexIndex];
    vec3 position = vec3(uvec3(corner, corner >> 1, corner >> 2) & 1u) - 0.5;
    vec4 clip = push.clip_from_decal * vec4(position, 1.0);
    // Held on the far plane rather than clipped by it, as a light volume's
    // faces are: a back face cut away there would leave the surfaces in front
    // of it unstamped.
    clip.z = max(clip.z, 0.0);
    gl_Position = clip;
}
