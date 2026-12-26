#include "rope_yarn.glsl"
// Normalize the mean of a four-key pool, rotate it to the (t, h, w) position
// of its first member (rp, see rope_norm), and store it in slot pos/4.
void write_pool(float ss,uint pos,uvec3 rp,uint dest,uint norm,uint eps,uint rope,uint freq,
                uint freq_scale,uint ext_factor,uint attn_factor,uint corr_packed) {
    float inv=inversesqrt(sum64(ss)/128.0+uintBitsToFloat(eps));
    for(uint i=lane;i<128;i+=64) pooled_dims[i]*=inv*readf(norm+i);
    barrier();
    float freq_base=uintBitsToFloat(freq);
    float corr_low=float(corr_packed&255u), corr_high=float((corr_packed>>8)&255u);
    vec2 r;
    for(uint j=0;j<2;j++) {
        uint i=2*lane+j;
        r[j]=pooled_dims[i];
        if(i<rope) {
            uint pair=i%(rope/2), other=i<rope/2 ? i+rope/2 : i-rope/2;
            float theta_extrap=float(rp[pair%3])*pow(freq_base,-2.0*float(pair)/float(rope));
            float cos_theta, sin_theta;
            rope_yarn_angle(theta_extrap,pair,uintBitsToFloat(freq_scale),uintBitsToFloat(ext_factor),
                            uintBitsToFloat(attn_factor),corr_low,corr_high,cos_theta,sin_theta);
            r[j]=r[j]*cos_theta+(i<rope/2 ? -1 : 1)*pooled_dims[other]*sin_theta;
        }
    }
    w[dest+pos/4*64+lane]=packHalf2x16(r);
}
