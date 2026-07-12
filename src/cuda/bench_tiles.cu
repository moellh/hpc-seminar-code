#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

struct BenchResult {
    double mean;
    double std;
};
const int MAX_RUNS = 10;

template <int TILE>
__global__ void matmul_tiled(const double *A, const double *B, double *C,
                             int M, int N, int K) {
    __shared__ double As[TILE][TILE];
    __shared__ double Bs[TILE][TILE];
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    double sum = 0.0;
    for (int t = 0; t < (K + TILE - 1) / TILE; t++) {
        if (row < M && t * TILE + threadIdx.x < K)
            As[threadIdx.y][threadIdx.x] = A[row * K + t * TILE + threadIdx.x];
        else
            As[threadIdx.y][threadIdx.x] = 0.0;
        if (col < N && t * TILE + threadIdx.y < K)
            Bs[threadIdx.y][threadIdx.x] = B[(t * TILE + threadIdx.y) * N + col];
        else
            Bs[threadIdx.y][threadIdx.x] = 0.0;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < TILE; k++)
            sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N)
        C[row * N + col] = sum;
}

template <int TILE>
BenchResult bench_tiled(int M, int N, int K, const double *d_A, const double *d_B, double *d_C,
                        int warmup, int runs) {
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    dim3 block(TILE, TILE);
    for (int w = 0; w < warmup; w++)
        matmul_tiled<TILE><<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    cudaDeviceSynchronize();

    double times[MAX_RUNS];
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    for (int r = 0; r < runs && r < MAX_RUNS; r++) {
        float ms;
        cudaEventRecord(start);
        matmul_tiled<TILE><<<grid, block>>>(d_A, d_B, d_C, M, N, K);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&ms, start, stop);
        times[r] = ms;
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    int n = runs < MAX_RUNS ? runs : MAX_RUNS;
    double sum = 0.0, sum2 = 0.0;
    for (int r = 0; r < n; r++) {
        sum += times[r];
        sum2 += times[r] * times[r];
    }
    double mean = sum / n;
    double var = (n > 1) ? (sum2 - sum * mean) / (n - 1) : 0.0;
    return {mean, sqrt(var < 0 ? 0 : var)};
}

int main(int argc, char *argv[]) {
    int M = 1024, N = 1024, K = 1024;
    int warmup = 3, runs = 10;
    if (argc >= 4) {
        M = atoi(argv[1]);
        N = atoi(argv[2]);
        K = atoi(argv[3]);
    }
    if (argc >= 5)
        warmup = atoi(argv[4]);
    if (argc >= 6)
        runs = atoi(argv[5]);
    if (runs > MAX_RUNS)
        runs = MAX_RUNS;
    int filter_tile = -1; // -1 = run all
    if (argc >= 7)
        filter_tile = atoi(argv[6]);

    size_t ba = M * K * sizeof(double), bb = K * N * sizeof(double), bc = M * N * sizeof(double);
    double *h_A = (double *)malloc(ba), *h_B = (double *)malloc(bb), *h_C = (double *)malloc(bc);
    for (int i = 0; i < M * K; i++)
        h_A[i] = 1.0;
    for (int i = 0; i < K * N; i++)
        h_B[i] = 1.0;
    double *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, ba);
    cudaMalloc(&d_B, bb);
    cudaMalloc(&d_C, bc);
    cudaMemcpy(d_A, h_A, ba, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, bb, cudaMemcpyHostToDevice);

    double flops = 2.0 * M * N * K;
    printf("CUDA Bench %dx%dx%d  (%d warmup + %d timed runs)\n", M, N, K, warmup, runs);
    printf("Mode        Time(ms)  sdv_time  GFLOP/s   sdv_gflops\n");
    printf("----------  --------  --------  --------  ----------\n");

    // Tiled
    int tiles[] = {8, 12, 16, 24, 32};
    for (int tile_idx = 0; tile_idx < 5; tile_idx++) {
        int tile = tiles[tile_idx];
        if (filter_tile >= 0 && filter_tile != tile)
            continue;
        BenchResult result;
        switch (tile) {
        case 8:
            result = bench_tiled<8>(M, N, K, d_A, d_B, d_C, warmup, runs);
            break;
        case 12:
            result = bench_tiled<12>(M, N, K, d_A, d_B, d_C, warmup, runs);
            break;
        case 16:
            result = bench_tiled<16>(M, N, K, d_A, d_B, d_C, warmup, runs);
            break;
        case 24:
            result = bench_tiled<24>(M, N, K, d_A, d_B, d_C, warmup, runs);
            break;
        case 32:
            result = bench_tiled<32>(M, N, K, d_A, d_B, d_C, warmup, runs);
            break;
        default:
            continue;
        }
        double gflops = flops / (result.mean * 1e6);
        double gflops_sdv = result.std > 0 ? gflops * result.std / result.mean : 0;
        printf("TILE=%-5d %6.3f    %6.4f   %7.1f    %6.1f\n", tile, result.mean, result.std, gflops, gflops_sdv);
    }

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    free(h_A);
    free(h_B);
    free(h_C);
    return 0;
}
