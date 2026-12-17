// One workgroup handles four right hand sides of a single positive path.
// At width 512 these two arrays occupy 16 KiB. No global barrier is required.
threadgroup float4 coeff[512];
threadgroup float4 loadvec[512];
const uint size = threads_per_threadgroup.x;
const uint t = thread_position_in_threadgroup.x;
const uint system = threadgroup_position_in_grid.x / 3;
const uint start = 4 * (threadgroup_position_in_grid.x % 3);
const uint length = mass_shape[1];
const uint groups = mass_shape[2];
const uint slot = (system / groups * length + t) * groups + system % groups;
const uint pos = 12 * slot + start;
float4 v = float4(1, 0, 0, 0);
float4 f = float4(0);
if (t < length) {
    v = float4(mass[slot], t ? edge[slot-groups] : 0.0f, edge[slot], 0);
    f = v.x * float4(signal[pos], signal[pos+1], signal[pos+2], signal[pos+3]);
}
coeff[t] = v;
loadvec[t] = f;
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint step = 1; step < size; step *= 2) {
    const uint phase = t & (2 * step - 1);
    if (phase == step) {
        const float inv = 1.0f / (v.x + v.y + v.z);
        v *= inv;
        f *= inv;
    } else if (phase == 0) {
        const uint right = t + step;
        const float4 b = coeff[right];
        const float r = v.z / (b.x + b.y + b.z);
        v.x += r * b.x;
        v.z = r * b.z;
        f += r * loadvec[right];
        if (t >= step) {
            const uint left = t - step;
            const float4 a = coeff[left];
            const float l = v.y / (a.x + a.y + a.z);
            v.x += l * a.x;
            v.y = l * a.y;
            f += l * loadvec[left];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (phase == 0) {
        coeff[t] = v;
        loadvec[t] = f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
// The eliminated threads still have their normalized left and right coupling
// in v.y and v.z, and their own constant term in f.
if (t == 0) {
    f /= v.x;
    loadvec[t] = f;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint step = size / 2; step; step /= 2) {
    if ((t & (2 * step - 1)) == step) {
        f += v.y * loadvec[t-step];
        if (t+step < size) {
            f += v.z * loadvec[t+step];
        }
        loadvec[t] = f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (t < length) {
    result[pos] = f.x;
    result[pos+1] = f.y;
    result[pos+2] = f.z;
    result[pos+3] = f.w;
}
