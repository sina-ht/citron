#ifndef ROPE_YARN_GLSL
#define ROPE_YARN_GLSL

float rope_yarn_ramp(float low, float high, uint pair) {
    float y = (float(pair) - low) / max(0.001, high - low);
    return 1.0 - min(1.0, max(0.0, y));
}

void rope_yarn_angle(float theta_extrap, uint pair, float freq_scale, float ext_factor, float attn_factor,
                     float corr_low, float corr_high, out float cos_theta, out float sin_theta) {
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0) {
        float ramp_mix = rope_yarn_ramp(corr_low, corr_high, pair) * ext_factor;
        theta = theta_interp * (1.0 - ramp_mix) + theta_extrap * ramp_mix;
    }
    cos_theta = cos(theta) * attn_factor;
    sin_theta = sin(theta) * attn_factor;
}

#endif
