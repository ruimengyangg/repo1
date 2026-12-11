// NVIDIA CUDA teaching examples. One full 32-lane block per reduction output.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

void check(cudaError_t code) {
    if (code != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(code));
        std::exit(1);
    }
}
template<bool ColumnFirst>
__global__ void visit(const float* x, float* y, int side) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= side * side) return;
    int addr = ColumnFirst ? (i % side) * side + i / side : i;
    y[addr] = x[addr] * 8;
}
__global__ void shared_sum(const float* x, float* sums) {
    __shared__ float values[32];
    int lane = threadIdx.x;
    values[lane] = x[32 * blockIdx.x + lane];
    __syncthreads();
    for (int offset = 16; offset; offset /= 2) {
        if (lane < offset) values[lane] += values[lane + offset];
        __syncthreads();
    }
    if (lane == 0) sums[blockIdx.x] = values[0];
}
__global__ void shuffle_sum(const float* x, float* sums) {
    float sum = x[32 * blockIdx.x + threadIdx.x];
    for (int offset = 16; offset; offset /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (threadIdx.x == 0) sums[blockIdx.x] = sum;
}
int main() {
    constexpr int side = 1024, n = side * side;
    std::vector<float> x(n), y(n);
    for (int i = 0; i < n; ++i) x[i] = i % 32 + 1;
    float *dx, *dy;
    check(cudaMalloc(&dx, n*sizeof(float)));
    check(cudaMalloc(&dy, n*sizeof(float)));
    check(cudaMemcpy(dx,x.data(),n*sizeof(float),cudaMemcpyHostToDevice));
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    for (int v = 0; v < 4; ++v) {
        std::vector<float> ms;
        for (int trial = -8; trial < 61; ++trial) {
            check(cudaEventRecord(start));
            if (v == 0) visit<true><<<n/256,256>>>(dx,dy,side);
            if (v == 1) visit<false><<<n/256,256>>>(dx,dy,side);
            if (v == 2) shared_sum<<<n/32,32>>>(dx,dy);
            if (v == 3) shuffle_sum<<<n/32,32>>>(dx,dy);
            check(cudaGetLastError());
            check(cudaEventRecord(stop));
            check(cudaEventSynchronize(stop));
            float elapsed;
            check(cudaEventElapsedTime(&elapsed,start,stop));
            if (trial >= 0) ms.push_back(elapsed);
        }
        int count = v < 2 ? n : n/32;
        check(cudaMemcpy(y.data(),dy,count*sizeof(float),cudaMemcpyDeviceToHost));
        for (int i=0; i<count; ++i) if (y[i] != (v < 2 ? 8*x[i] : 528)) return 2;
        std::sort(ms.begin(), ms.end());
        std::printf("variant=%d P50_ms=%g P95_ms=%g\n",v,ms[30],ms[57]);
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    check(cudaFree(dx));
    check(cudaFree(dy));
}
