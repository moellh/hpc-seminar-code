#undef __noinline__
#include <sycl/sycl.hpp>
#include <chrono>
#include <cstdio>
#include <cmath>

struct Timer {
    using clock = std::chrono::high_resolution_clock;
    clock::time_point start;
    void tick() { start = clock::now(); }
    double tock_ms() {
        auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            clock::now() - start).count();
        return ns / 1.0e6;
    }
};

struct BenchResult { double mean; double std; };
const int MAX_RUNS = 10;

template <typename F>
BenchResult timed_run_stats(F&& kernel, int runs) {
    double times[MAX_RUNS];
    int n = runs < MAX_RUNS ? runs : MAX_RUNS;
    for (int r = 0; r < n; r++) {
        Timer t;
        t.tick();
        kernel();
        times[r] = t.tock_ms();
    }
    double sum = 0.0, sum2 = 0.0;
    for (int r = 0; r < n; r++) { sum += times[r]; sum2 += times[r] * times[r]; }
    double mean = sum / n;
    double var = (n > 1) ? (sum2 - sum * mean) / (n - 1) : 0.0;
    return {mean, sqrt(var < 0 ? 0 : var)};
}

template <int TILE>
BenchResult bench_tiled(sycl::queue& q, int M, int N, int K,
                        double* A, double* B, double* C,
                        int warmup, int runs) {
    sycl::range<2> gws((M + TILE - 1) / TILE * TILE,
                       (N + TILE - 1) / TILE * TILE);
    sycl::range<2> lws(TILE, TILE);
    int tiles_k = (K + TILE - 1) / TILE;

    auto kernel = [&]() {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<double, 2> As(sycl::range<2>(TILE, TILE), h);
            sycl::local_accessor<double, 2> Bs(sycl::range<2>(TILE, TILE), h);
            h.parallel_for(
                sycl::nd_range<2>(gws, lws),
                [=](sycl::nd_item<2> item) {
                    int row = item.get_global_id(0);
                    int col = item.get_global_id(1);
                    int lr = item.get_local_id(0);
                    int lc = item.get_local_id(1);
                    double sum = 0.0;
                    for (int t = 0; t < tiles_k; t++) {
                        if (row < M && t * TILE + lc < K)
                            As[lr][lc] = A[row * K + t * TILE + lc];
                        else As[lr][lc] = 0.0;
                        if (col < N && t * TILE + lr < K)
                            Bs[lr][lc] = B[(t * TILE + lr) * N + col];
                        else Bs[lr][lc] = 0.0;
                        sycl::group_barrier(item.get_group());
                        #pragma unroll
                        for (int k = 0; k < TILE; k++)
                            sum += As[lr][k] * Bs[k][lc];
                        sycl::group_barrier(item.get_group());
                    }
                    if (row < M && col < N)
                        C[row * N + col] = sum;
                });
        }).wait();
    };
    for (int w = 0; w < warmup; w++) kernel();
    return timed_run_stats(kernel, runs);
}

int main(int argc, char* argv[]) {
    int M = 1024, N = 1024, K = 1024;
    int warmup = 3, runs = 10;
    if (argc >= 4) { M = atoi(argv[1]); N = atoi(argv[2]); K = atoi(argv[3]); }
    if (argc >= 5) warmup = atoi(argv[4]);
    if (argc >= 6) runs = atoi(argv[5]);
    if (runs > MAX_RUNS) runs = MAX_RUNS;
    int filter_tile = -1;
    if (argc >= 7) filter_tile = atoi(argv[6]);

    sycl::queue q{sycl::default_selector_v};
    double *A = sycl::malloc_device<double>(M * K, q);
    double *B = sycl::malloc_device<double>(K * N, q);
    double *C = sycl::malloc_device<double>(M * N, q);
    double *h_A = new double[M * K];
    double *h_B = new double[K * N];
    for (int i = 0; i < M * K; i++) h_A[i] = 1.0;
    for (int i = 0; i < K * N; i++) h_B[i] = 1.0;
    q.memcpy(A, h_A, M * K * sizeof(double)).wait();
    q.memcpy(B, h_B, K * N * sizeof(double)).wait();
    delete[] h_A; delete[] h_B;

    double flops = 2.0 * M * N * K;
    printf("SYCL Bench %dx%dx%d  (%d warmup + %d timed runs)\n", M, N, K, warmup, runs);
    printf("Mode        Time(ms)  sdv_time  GFLOP/s   sdv_gflops\n");
    printf("----------  --------  --------  --------  ----------\n");

    int tiles[] = {8, 12, 16, 24, 32};
    for (int tile_idx = 0; tile_idx < 5; tile_idx++) {
        int tile = tiles[tile_idx];
        if (filter_tile >= 0 && filter_tile != tile) continue;
        BenchResult result;
        switch (tile) {
            case 8:  result = bench_tiled<8>(q, M, N, K, A, B, C, warmup, runs); break;
            case 12: result = bench_tiled<12>(q, M, N, K, A, B, C, warmup, runs); break;
            case 16: result = bench_tiled<16>(q, M, N, K, A, B, C, warmup, runs); break;
            case 24: result = bench_tiled<24>(q, M, N, K, A, B, C, warmup, runs); break;
            case 32: result = bench_tiled<32>(q, M, N, K, A, B, C, warmup, runs); break;
            default: continue;
        }
        double gflops = flops / (result.mean * 1e6);
        double gflops_sdv = result.std > 0 ? gflops * result.std / result.mean : 0;
        printf("TILE=%-5d %6.3f    %6.4f   %7.1f    %6.1f\n", tile, result.mean, result.std, gflops, gflops_sdv);
    }

    sycl::free(A, q); sycl::free(B, q); sycl::free(C, q);
    return 0;
}
