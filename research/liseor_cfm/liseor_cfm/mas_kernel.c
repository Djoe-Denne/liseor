/* Fast C implementation of Monotonic Alignment Search (MAS) for Liseor-CFM (Matcha-TTS style).
 * Compile on Linux/RunPod:
 *     gcc -O3 -fopenmp -shared -fPIC mas_kernel.c -o libmas.so
 */
#include <math.h>
#include <stdint.h>

void maximum_path_batch(
    int32_t *paths,        /* [B, L_max, T_max], zero-initialized output */
    const float *values,   /* [B, L_max, T_max], log-likelihood matrix */
    const int32_t *t_ys,   /* [B], valid phoneme lengths L_b */
    const int32_t *t_xs,   /* [B], valid mel frame lengths T_b */
    int32_t B,
    int32_t L_max,
    int32_t T_max,
    float *q_buf           /* [B, L_max, T_max] scratch buffer */
) {
    const float NEG_INF = -1e9f;
    #pragma omp parallel for schedule(dynamic)
    for (int32_t b = 0; b < B; ++b) {
        int32_t L = t_ys[b];
        int32_t T = t_xs[b];
        if (L <= 0 || T <= 0 || L > T) {
            continue;
        }
        int64_t base = (int64_t)b * L_max * T_max;
        const float *val = values + base;
        float *Q = q_buf + base;
        int32_t *path = paths + base;

        for (int32_t y = 0; y < L; ++y) {
            int32_t t_min = y;
            int32_t t_max = T - L + y;
            for (int32_t x = t_min; x <= t_max; ++x) {
                float v_cur = NEG_INF;
                float v_prev = NEG_INF;
                if (x == 0 && y == 0) {
                    v_cur = 0.0f;
                } else {
                    if (x > y) {
                        v_cur = Q[(int64_t)y * T_max + (x - 1)];
                    }
                    if (y > 0 && x > 0) {
                        v_prev = Q[(int64_t)(y - 1) * T_max + (x - 1)];
                    }
                }
                float best = (v_cur >= v_prev) ? v_cur : v_prev;
                Q[(int64_t)y * T_max + x] = val[(int64_t)y * T_max + x] + best;
            }
        }

        int32_t idx = L - 1;
        for (int32_t x = T - 1; x >= 0; --x) {
            path[(int64_t)idx * T_max + x] = 1;
            if (x == 0) {
                break;
            }
            if (idx > 0) {
                if (idx == x) {
                    idx -= 1;
                } else {
                    float stay = Q[(int64_t)idx * T_max + (x - 1)];
                    float step = Q[(int64_t)(idx - 1) * T_max + (x - 1)];
                    if (step > stay) {
                        idx -= 1;
                    }
                }
            }
        }
    }
}
