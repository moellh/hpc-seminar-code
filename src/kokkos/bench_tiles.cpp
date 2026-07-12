#include <Kokkos_Core.hpp>
#include <cstdio>
#include <cmath>

struct BenchResult { double mean; double std; };
const int MAX_RUNS = 10;

template <int TILE>
struct TiledFunctor {
    Kokkos::View<double**, Kokkos::LayoutRight> A, B, C;
    int M, N, K, tiles_m, tiles_n, tiles_k;
    KOKKOS_INLINE_FUNCTION
    void operator()(const Kokkos::TeamPolicy<>::member_type& team) const {
        int tid = team.league_rank();
        int trow = tid / tiles_n;
        int tcol = tid % tiles_n;
        int row = trow * TILE + team.team_rank() / TILE;
        int col = tcol * TILE + team.team_rank() % TILE;
        int i = team.team_rank() / TILE;
        int j = team.team_rank() % TILE;
        double* scratch = (double*)team.team_shmem().get_shmem(2 * TILE * TILE * sizeof(double));
        double* As = scratch;
        double* Bs = scratch + TILE * TILE;
        double sum = 0.0;
        for (int t = 0; t < tiles_k; t++) {
            int ks = t * TILE;
            As[i * TILE + j] = (row < M && ks + j < K) ? A(row, ks + j) : 0.0;
            Bs[i * TILE + j] = (col < N && ks + i < K) ? B(ks + i, col) : 0.0;
            team.team_barrier();
            #pragma unroll
            for (int k = 0; k < TILE; k++)
                sum += As[i * TILE + k] * Bs[k * TILE + j];
            team.team_barrier();
        }
        if (row < M && col < N) C(row, col) = sum;
    }
};

template <int TILE>
BenchResult bench_tiled_kokkos(int M, int N, int K,
    Kokkos::View<double**, Kokkos::LayoutRight>& A,
    Kokkos::View<double**, Kokkos::LayoutRight>& B,
    Kokkos::View<double**, Kokkos::LayoutRight>& C,
    int warmup, int runs) {
    int tiles_m = (M + TILE - 1) / TILE;
    int tiles_n = (N + TILE - 1) / TILE;
    int tiles_k = (K + TILE - 1) / TILE;
    int team_size = TILE * TILE;
    size_t scratch_bytes = 2 * TILE * TILE * sizeof(double);
    TiledFunctor<TILE> f{A, B, C, M, N, K, tiles_m, tiles_n, tiles_k};
    auto policy = Kokkos::TeamPolicy<>(tiles_m * tiles_n, team_size)
        .set_scratch_size(0, Kokkos::PerTeam(scratch_bytes));
    for (int w = 0; w < warmup; w++) {
        Kokkos::parallel_for("warmup", policy, f);
        Kokkos::fence();
    }
    double times[MAX_RUNS];
    int n = runs < MAX_RUNS ? runs : MAX_RUNS;
    for (int r = 0; r < n; r++) {
        Kokkos::Timer timer;
        Kokkos::parallel_for("run", policy, f);
        Kokkos::fence();
        times[r] = timer.seconds() * 1000.0;
    }
    double sum = 0.0, sum2 = 0.0;
    for (int r = 0; r < n; r++) { sum += times[r]; sum2 += times[r] * times[r]; }
    double mean = sum / n;
    double var = (n > 1) ? (sum2 - sum * mean) / (n - 1) : 0.0;
    return {mean, sqrt(var < 0 ? 0 : var)};
}

int main(int argc, char* argv[]) {
    Kokkos::initialize(argc, argv);
    {
        int M = 1024, N = 1024, K = 1024;
        int warmup = 3, runs = 10;
        if (argc >= 4) { M = atoi(argv[1]); N = atoi(argv[2]); K = atoi(argv[3]); }
        if (argc >= 5) warmup = atoi(argv[4]);
        if (argc >= 6) runs = atoi(argv[5]);
        if (runs > MAX_RUNS) runs = MAX_RUNS;
        int filter_tile = -1;
        if (argc >= 7) filter_tile = atoi(argv[6]);

        Kokkos::View<double**, Kokkos::LayoutRight> A("A", M, K);
        Kokkos::View<double**, Kokkos::LayoutRight> B("B", K, N);
        Kokkos::View<double**, Kokkos::LayoutRight> C("C", M, N);
        Kokkos::parallel_for(M * K, KOKKOS_LAMBDA(int i) {
            int r = i / K, c = i % K; A(r, c) = 1.0;
        });
        Kokkos::parallel_for(K * N, KOKKOS_LAMBDA(int i) {
            int r = i / N, c = i % N; B(r, c) = 1.0;
        });
        Kokkos::fence();

        double flops = 2.0 * M * N * K;
        printf("Kokkos Bench %dx%dx%d  (%d warmup + %d timed runs)\n", M, N, K, warmup, runs);
        printf("Mode        Time(ms)  sdv_time  GFLOP/s   sdv_gflops\n");
        printf("----------  --------  --------  --------  ----------\n");

        int tiles[] = {8, 12, 16, 24, 32};
        for (int tile_idx = 0; tile_idx < 5; tile_idx++) {
            int tile = tiles[tile_idx];
            if (filter_tile >= 0 && filter_tile != tile) continue;
            BenchResult result;
            switch (tile) {
                case 8:  result = bench_tiled_kokkos<8>(M,N,K,A,B,C, warmup, runs); break;
                case 12: result = bench_tiled_kokkos<12>(M,N,K,A,B,C, warmup, runs); break;
                case 16: result = bench_tiled_kokkos<16>(M,N,K,A,B,C, warmup, runs); break;
                case 24: result = bench_tiled_kokkos<24>(M,N,K,A,B,C, warmup, runs); break;
                case 32: result = bench_tiled_kokkos<32>(M,N,K,A,B,C, warmup, runs); break;
                default: continue;
            }
            double gflops = flops / (result.mean * 1e6);
            double gflops_sdv = result.std > 0 ? gflops * result.std / result.mean : 0;
            printf("TILE=%-5d %6.3f    %6.4f   %7.1f    %6.1f\n", tile, result.mean, result.std, gflops, gflops_sdv);
        }
    }
    Kokkos::finalize();
    return 0;
}
