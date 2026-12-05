#version 460

// The deferred path's motion prepass, the draft's prepass steps 2/3 and 3/3:
// flagged content's motion beside its depth, sampling nothing, so that
// `basepass_flagged` can draw it under an equal test with its own motion
// masked off (`gfx/vulkan/gbuffer.rs`). Written exactly as `gbuffer.frag`
// writes it for a surface that is not a cutout, from the same varyings, so the
// target holds what that draw would have left.

layout(location = 5) in vec4 v_clip;
layout(location = 6) in vec4 v_previous_clip;

layout(location = 0) out vec4 f_velocity;

void main() {
    if (v_previous_clip.w <= 0.0) {
        f_velocity = vec4(1e3, 1e3, 0.0, 0.0);
        return;
    }
    vec2 now = (v_clip.xy / v_clip.w) * 0.5 + 0.5;
    vec2 before = (v_previous_clip.xy / v_previous_clip.w) * 0.5 + 0.5;
    f_velocity = vec4(now - before, 0.0, 0.0);
}
