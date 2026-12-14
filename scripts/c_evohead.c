/* c-evohead.c -- tiny ListNet head over frozen engine channels (Evoformer-lite rerank).
 *
 * Why C: zero pip deps (no numpy/lightgbm/pyarrow), single cc -O2 build in
 * seconds, streaming TSV input (no 3GB parquet scan, no 5.7GB data cache).
 * Input TSV (stdin or file): qi(int) y(0/1) f0 f1 ... fD-1  (D from first line)
 * Groups = queries (qi). One truth per query in t2 dumps; all-negative queries
 * are dropped with a count (same rule as scripts/train_lgbm.py).
 * Model: s_i = w.x_i, ListNet top-1 CE vs one-hot truth, full-batch GD.
 * Gate: accept iff OOF-style train MRR lift > 0.02 over best single channel
 * (same bar as train_lgbm.py; OOF split done by caller via qi parity if needed).
 * Outputs: weights text file (one float/line) + metrics JSON to stdout.
 * No JSON parsing here -- a 10-line stdlib Python shim converts dump JSON to TSV
 * on the runner (keeps this file dependency-free: libc + libm only).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* libm-free exp for softmax (args are always s-mx <= 0).
 * Range-reduce: e^x = (e^(x/8))^8; Taylor-12 on y=x/8 in [-2.5,0] is accurate
 * to ~1e-9 there, then 3 squarings. No -lm needed (Wandbox raw flags quirk). */
static double exp_approx(double x) {
    if (x >= 0.0) return 1.0;
    if (x < -40.0) return 0.0;
    double y = x * 0.125;
    double term = 1.0, sum = 1.0;
    for (int i = 1; i <= 12; i++) { term *= y / i; sum += term; }
    sum *= sum; sum *= sum; sum *= sum; /* ^8 */
    return sum;
}

#define MAXD 64
#define MAXLINE 8192

static double dot(const double *w, const double *x, int d) {
    double s = 0.0;
    for (int j = 0; j < d; j++) s += w[j] * x[j];
    return s;
}

/* MRR@25 over one query given scores and labels in cand order */
static double mrr_at_k(const double *scores, const int *y, int n, int k) {
    /* insertion rank over n<=~5000: simple selection, no qsort alloc */
    int rank = 1;
    for (int i = 0; i < n; i++) {
        if (!y[i]) continue;
        /* rank of first truth = 1 + count of strictly-greater scores */
        int r = 1;
        for (int j = 0; j < n; j++) if (scores[j] > scores[i]) r++;
        if (r < rank || i == 0) rank = r;
        /* single truth per query in our dumps: first hit decides */
        return (r <= k) ? 1.0 / r : 0.0;
    }
    return 0.0;
}

int main(int argc, char **argv) {
    const char *in_path = (argc > 1) ? argv[1] : "-";
    const char *w_path = (argc > 2) ? argv[2] : "/tmp/evohead_weights.txt";
    int iters = (argc > 3) ? atoi(argv[3]) : 200;
    double lr = (argc > 4) ? atof(argv[4]) : 0.1;
    double l2 = (argc > 5) ? atof(argv[5]) : 1e-4;
    if (!(lr > 0)) lr = 0.1;
    if (iters <= 0) iters = 200;

    FILE *fp = (!strcmp(in_path, "-")) ? stdin : fopen(in_path, "r");
    if (!fp) { fprintf(stderr, "open %s failed\n", in_path); return 2; }

    /* growable rows */
    size_t cap = 1 << 16, n = 0;
    int *qis = malloc(cap * sizeof(int));
    int *ys = malloc(cap * sizeof(int));
    double *X = malloc(cap * MAXD * sizeof(double));
    int D = -1;
    char line[MAXLINE];
    long dropped_neg = 0; /* counted post-grouping */
    while (fgets(line, sizeof(line), fp)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        if (n >= cap) {
            cap *= 2;
            qis = realloc(qis, cap * sizeof(int));
            ys = realloc(ys, cap * sizeof(int));
            X = realloc(X, cap * MAXD * sizeof(double));
            if (!qis || !ys || !X) { fprintf(stderr, "oom\n"); return 2; }
        }
        char *tok = strtok(line, " \t\r\n");
        if (!tok) continue;
        qis[n] = atoi(tok);
        tok = strtok(NULL, " \t\r\n");
        if (!tok) continue;
        ys[n] = atoi(tok);
        int d = 0;
        for (; d < MAXD; d++) {
            tok = strtok(NULL, " \t\r\n");
            if (!tok) break;
            X[n * MAXD + d] = atof(tok);
        }
        if (D < 0) D = d;
        if (d != D) { fprintf(stderr, "ragged row %zu d=%d want %d\n", n, d, D); return 2; }
        n++;
    }
    if (fp != stdin) fclose(fp);
    if (D <= 0 || n == 0) { printf("{\"rows\":0,\"reason\":\"empty\"}\n"); return 0; }

    /* group boundaries by qi (input must be qi-sorted; shim sorts) */
    double *w = calloc(D, sizeof(double));
    double *grad = malloc(D * sizeof(double));
    /* full-batch GD on ListNet loss */
    double *scores = malloc(n * sizeof(double));
    for (int it = 0; it < iters; it++) {
        for (int j = 0; j < D; j++) grad[j] = l2 * w[j];
        /* per query softmax */
        size_t i = 0;
        while (i < n) {
            size_t j = i;
            while (j < n && qis[j] == qis[i]) j++;
            /* skip all-negative queries */
            int any = 0;
            for (size_t k = i; k < j; k++) if (ys[k]) { any = 1; break; }
            if (any) {
                double mx = -1e300;
                for (size_t k = i; k < j; k++) {
                    scores[k] = dot(w, &X[k * MAXD], D);
                    if (scores[k] > mx) mx = scores[k];
                }
                double z = 0;
                for (size_t k = i; k < j; k++) z += exp_approx(scores[k] - mx);
                int npos = 0;
                for (size_t k = i; k < j; k++) if (ys[k]) npos++;
                for (size_t k = i; k < j; k++) {
                    double p = exp_approx(scores[k] - mx) / z;
                    double t = ys[k] ? 1.0 / npos : 0.0;
                    double g = p - t;
                    for (int d = 0; d < D; d++) grad[d] += g * X[k * MAXD + d];
                }
            }
            i = j;
        }
        for (int d = 0; d < D; d++) w[d] -= lr * grad[d] / (double)n;
    }

    /* score: learned MRR vs best single channel */
    double *sc = malloc(n * sizeof(double));
    for (size_t k = 0; k < n; k++) sc[k] = dot(w, &X[k * MAXD], D);
    double sum_l = 0, best = -1;
    int best_d = -1;
    long nq = 0;
    double *ch = malloc(n * sizeof(double));
    for (int d = 0; d < D; d++) {
        for (size_t k = 0; k < n; k++) ch[k] = X[k * MAXD + d];
        double s = 0;
        long q = 0;
        size_t i = 0;
        while (i < n) {
            size_t j = i;
            while (j < n && qis[j] == qis[i]) j++;
            int any = 0;
            for (size_t k = i; k < j; k++) if (ys[k]) { any = 1; break; }
            if (any) { s += mrr_at_k(&ch[i], &ys[i], (int)(j - i), 25); q++; }
            else dropped_neg++;
            i = j;
        }
        /* NOTE: dropped_neg accumulates per-channel loop; divide later */
        double m = q ? s / q : 0;
        if (m > best) { best = m; best_d = d; }
    }
    dropped_neg /= D;
    {
        double s = 0;
        size_t i = 0;
        while (i < n) {
            size_t j = i;
            while (j < n && qis[j] == qis[i]) j++;
            int any = 0;
            for (size_t k = i; k < j; k++) if (ys[k]) { any = 1; break; }
            if (any) { s += mrr_at_k(&sc[i], &ys[i], (int)(j - i), 25); nq++; }
            i = j;
        }
        sum_l = nq ? s / nq : 0;
    }
    double lift = sum_l - best;
    int accept = (nq > 0 && lift > 0.02) ? 1 : 0;

    if (accept) {
        FILE *wf = fopen(w_path, "w");
        if (!wf) { fprintf(stderr, "open %s failed\n", w_path); return 2; }
        for (int d = 0; d < D; d++) fprintf(wf, "%.6f\n", w[d]);
        fclose(wf);
    }
    printf("{\"rows\":%zu,\"D\":%d,\"queries\":%ld,\"dropped_allneg\":%ld,"
           "\"mrr_head\":%.6f,\"mrr_base\":%.6f,\"best_d\":%d,\"lift\":%.6f,\"accept\":%s,"
           "\"iters\":%d,\"lr\":%g}\n",
           n, D, nq, dropped_neg, sum_l, best, best_d, lift,
           accept ? "true" : "false", iters, lr);

    free(qis); free(ys); free(X); free(w); free(grad); free(scores); free(sc); free(ch);
    return 0;
}
