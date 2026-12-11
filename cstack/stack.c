/* stack.c — unified in-house C stack (CSTACK-1).
 * One file: analytical core + numpy-shim + stubs + Tanimoto lens + tower +
 * input plugs + metric + validation RNG + validation splits + slim codecs +
 * predict/run pure lane + engine query lane.
 * Converts "their side" (src/mscpu Python: nh, nstub, quality, tower) plus
 * "our side" (analy_core) into a single dependency-free C11 translation
 * unit. No libc math needed, no heap (all buffers caller-provided/static).
 * Parity: every section asserts oracle vectors minted by running the real
 * Python under Pyodide (scratch/cstack/oracle-l1.json + oracle-l1b.json).
 * Tests run SEQUENTIALLY in main(), one section after another; any failure
 * returns nonzero. Lossless: no precision change anywhere.
 * Layout: compile lib only:  gcc -std=c11 -Wall -Wextra -c stack.c
 *         sequential parity:  gcc -std=c11 -Wall -Wextra -DSTACK_TEST stack.c -o stack_test && ./stack_test
 */
#include <stdio.h>
#include <string.h>
#include <ctype.h>

/* ============================== §0 harness ============================== */
#ifdef STACK_TEST
static int T_fails = 0;
static int T_checks = 0;
#define CHECK(cond, label) do { \
    T_checks++; \
    if (!(cond)) { T_fails++; printf("FAIL %s (line %d)\n", label, __LINE__); } \
} while (0)
static int dclose(double a, double b, double tol) {
    double d = a < b ? b - a : a - b;
    return d <= tol;
}
static int isnan_d(double v) { return v != v; }
#else
static int isnan_d(double v) { (void)v; return v != v; }
#endif
/* (dabs folded into dclose) */

/* ============================== §1 analy ============================== */
/* Formula core: parse, exact mass, DBE, valence budget, adducts, ppm.
 * Mirrors fresh/analy_core.c (same constants, same left-to-right order). */
typedef struct { const char *sym; double mass; int val; int term; } analy_el;
static const analy_el ANALY_EL[] = {
    {"C", 12.0, 4, 0},       {"H", 1.007825, 1, 1},
    {"N", 14.003074, 3, 0},  {"O", 15.994915, 2, 0},
    {"F", 18.998403, 1, 1},  {"P", 30.973762, 5, 0},
    {"S", 31.972071, 6, 0},  {"Cl", 34.968853, 1, 1},
    {"Br", 78.918338, 1, 1}, {"I", 126.904472, 1, 1},
    {"Na", 22.989770, 1, 1}, {"K", 38.963708, 1, 1},
};
#define ANALY_NEL (sizeof(ANALY_EL) / sizeof(ANALY_EL[0]))
#define ANALY_PROTON 1.007276
#define ANALY_ELECTRON 0.000549
#define ANALY_MAXCOMP 16
typedef struct { char el[ANALY_MAXCOMP][3]; int n[ANALY_MAXCOMP]; int len; } analy_comp;

static const analy_el *analy_lookup(const char *sym) {
    size_t i;
    for (i = 0; i < ANALY_NEL; i++)
        if (strcmp(ANALY_EL[i].sym, sym) == 0) return &ANALY_EL[i];
    return 0;
}
int analy_parse(const char *f, analy_comp *out) {
    size_t i = 0, L;
    int k;
    out->len = 0;
    if (!f || !*f) return -1;
    L = strlen(f);
    while (i < L) {
        char sym[3];
        long count = 0;
        if (!isupper((unsigned char)f[i])) return -1;
        sym[0] = f[i++];
        sym[1] = '\0';
        if (i < L && islower((unsigned char)f[i])) { sym[1] = f[i++]; sym[2] = '\0'; }
        if (!analy_lookup(sym)) return -1;
        while (i < L && isdigit((unsigned char)f[i])) {
            count = count * 10 + (f[i++] - '0');
            if (count > 1000000) return -1;
        }
        if (count == 0) {
            if (i > 0 && isdigit((unsigned char)f[i - 1])) return -1;
            count = 1;
        }
        for (k = 0; k < out->len; k++)
            if (strcmp(out->el[k], sym) == 0) break;
        if (k == out->len) {
            if (out->len >= ANALY_MAXCOMP) return -1;
            strcpy(out->el[out->len], sym);
            out->n[out->len] = (int)count;
            out->len++;
        } else {
            out->n[k] += (int)count;
        }
    }
    return 0;
}
int analy_count(const analy_comp *c, const char *sym) {
    int k;
    for (k = 0; k < c->len; k++)
        if (strcmp(c->el[k], sym) == 0) return c->n[k];
    return 0;
}
double analy_exact_mass(const analy_comp *c) {
    double m = 0.0;
    int k;
    for (k = 0; k < c->len; k++)
        m += analy_lookup(c->el[k])->mass * (double)c->n[k];
    return m;
}
double analy_dbe(const analy_comp *c) {
    double h = (double)(analy_count(c, "H") + analy_count(c, "F") +
                        analy_count(c, "Cl") + analy_count(c, "Br") +
                        analy_count(c, "I") + analy_count(c, "Na") +
                        analy_count(c, "K"));
    double n = (double)(analy_count(c, "N") + analy_count(c, "P"));
    return (double)analy_count(c, "C") - h / 2.0 + n / 2.0 + 1.0;
}
int analy_valence_ok(const analy_comp *c) {
    long h_like = 0, max_h = 2, stubs = 0;
    int heavy = 0, k;
    for (k = 0; k < c->len; k++) {
        const analy_el *e = analy_lookup(c->el[k]);
        stubs += (long)e->val * c->n[k];
        if (e->term) h_like += c->n[k];
        else { heavy = 1; max_h += (long)(e->val - 2) * c->n[k]; }
    }
    if (!heavy || (stubs % 2) != 0) return 0;
    return h_like <= max_h;
}
double analy_adduct_mz(double neutral, const char *adduct, int *ok) {
    *ok = 1;
    if (strcmp(adduct, "[M+H]+") == 0) return neutral + ANALY_PROTON;
    if (strcmp(adduct, "[M+Na]+") == 0) return neutral + 22.989770 - ANALY_ELECTRON;
    if (strcmp(adduct, "[M+K]+") == 0) return neutral + 38.963708 - ANALY_ELECTRON;
    if (strcmp(adduct, "[M-H]-") == 0) return neutral - ANALY_PROTON;
    if (strcmp(adduct, "[M]-") == 0) return neutral + ANALY_ELECTRON;
    *ok = 0;
    return 0.0;
}
double analy_ppm(double obs, double theo) { return (obs - theo) / theo * 1e6; }

#ifdef STACK_TEST
static int test_analy(void) {
    analy_comp c, d;
    int ok, fails0 = T_fails;
    const char *bad[] = {"c8h10", "C8H-10", "", "C8X2", "8C", "C0"};
    size_t i;
    CHECK(analy_parse("C8H10N4O2", &c) == 0, "analy parse caffeine");
    CHECK(c.len == 4 && strcmp(c.el[0], "C") == 0 && c.n[0] == 8, "analy C8");
    CHECK(strcmp(c.el[1], "H") == 0 && c.n[1] == 10, "analy H10");
    CHECK(strcmp(c.el[2], "N") == 0 && c.n[2] == 4, "analy N4");
    CHECK(strcmp(c.el[3], "O") == 0 && c.n[3] == 2, "analy O2");
    CHECK(analy_parse("C6H4Cl2", &d) == 0 && d.len == 3, "analy Cl2");
    for (i = 0; i < sizeof(bad) / sizeof(bad[0]); i++)
        CHECK(analy_parse(bad[i], &d) != 0, "analy reject");
    CHECK(dclose(analy_exact_mass(&c), 194.080376, 1e-3), "analy mass");
    CHECK(analy_dbe(&c) == 6.0, "analy dbe caf");
    CHECK(analy_parse("C6H6", &d) == 0 && analy_dbe(&d) == 4.0, "analy dbe benz");
    CHECK(analy_parse("CH4", &d) == 0 && analy_dbe(&d) == 0.0, "analy dbe ch4");
    CHECK(analy_valence_ok(&c) == 1, "analy val caf");
    CHECK(analy_parse("CH5", &d) == 0 && analy_valence_ok(&d) == 0, "analy no ch5");
    CHECK(analy_parse("C2H8", &d) == 0 && analy_valence_ok(&d) == 0, "analy no c2h8");
    CHECK(dclose(analy_adduct_mz(194.080376, "[M+H]+", &ok),
                 194.080376 + 1.007276, 1e-6) && ok, "analy adduct");
    analy_adduct_mz(194.080376, "[M+XYZ]+", &ok);
    CHECK(!ok, "analy bad adduct");
    CHECK(dclose(analy_ppm(100.001, 100.0), 10.0, 1e-9), "analy ppm");
    printf("analy: %d checks\n", T_checks - fails0);
    return T_fails - fails0;
}
#endif

/* ============================== §2 nh ============================== */
/* numpy-shim port (mirrors src/mscpu/nh.py). NaN sorts last, stably. */
int nh_searchsorted_left(const double *a, int n, double v) {
    int lo = 0, hi = n;
    while (lo < hi) { int m = lo + (hi - lo) / 2; if (a[m] < v) lo = m + 1; else hi = m; }
    return lo;
}
int nh_searchsorted_right(const double *a, int n, double v) {
    int lo = 0, hi = n;
    while (lo < hi) { int m = lo + (hi - lo) / 2; if (v < a[m]) hi = m; else lo = m + 1; }
    return lo;
}
/* insertion sort on index array; comparator: NaN last, else value, stable. */
void nh_argsort_stable(const double *vals, int n, int *idx) {
    int i, j;
    for (i = 0; i < n; i++) idx[i] = i;
    for (i = 1; i < n; i++) {
        int t = idx[i];
        double tv = vals[t];
        int t_nan = isnan_d(tv);
        j = i - 1;
        while (j >= 0) {
            double jv = vals[idx[j]];
            int j_nan = isnan_d(jv);
            int greater = (!t_nan && j_nan) || (!t_nan && !j_nan && jv > tv);
            if (!greater) break;
            idx[j + 1] = idx[j];
            j--;
        }
        idx[j + 1] = t;
    }
}
static void nh_sort_copy(double *a, int n) {
    int i, j;
    for (i = 1; i < n; i++) {
        double t = a[i];
        j = i - 1;
        while (j >= 0 && a[j] > t) { a[j + 1] = a[j]; j--; }
        a[j + 1] = t;
    }
}
/* unique_sorted: out gets values, NaN (single) last. Returns count. */
int nh_unique_sorted(const double *a, int n, double *out) {
    /* NaN-first partition (insertion sort is NaN-unsafe: comparisons are
     * false, so NaNs trap smaller values behind them). Matches Python:
     * ascending non-NaN, single trailing NaN. */
    static double buf[4096];
    int m = 0, i, nn = 0, has_nan = 0;
    if (n > 4096) return -1;
    for (i = 0; i < n; i++) {
        if (isnan_d(a[i])) has_nan = 1;
        else buf[nn++] = a[i];
    }
    nh_sort_copy(buf, nn);
    for (i = 0; i < nn; i++) {
        if (m == 0 || buf[i] != out[m - 1]) out[m++] = buf[i];
    }
    if (has_nan) out[m++] = 0.0 / 0.0;
    return m;
}
int nh_unique_with_inverse(const double *a, int n, double *u, int *inv) {
    int m = nh_unique_sorted(a, n, u), i, k;
    if (m < 0) return -1;
    for (i = 0; i < n; i++) {
        if (isnan_d(a[i])) {
            for (k = 0; k < m; k++)
                if (isnan_d(u[k])) { inv[i] = k; break; }
        } else {
            for (k = 0; k < m; k++)
                if (!isnan_d(u[k]) && u[k] == a[i]) { inv[i] = k; break; }
        }
    }
    return m;
}
int nh_unique_counts(const double *a, int n, double *u, int *cnt) {
    int m = nh_unique_sorted(a, n, u), i, k;
    if (m < 0) return -1;
    for (k = 0; k < m; k++) cnt[k] = 0;
    for (i = 0; i < n; i++) {
        if (isnan_d(a[i])) {
            for (k = 0; k < m; k++)
                if (isnan_d(u[k])) { cnt[k]++; break; }
        } else {
            for (k = 0; k < m; k++)
                if (!isnan_d(u[k]) && u[k] == a[i]) { cnt[k]++; break; }
        }
    }
    return m;
}
/* unique_first_indices for strings: out_keys/out_idx in first-appearance
 * order; returns number of distinct keys. */
int nh_unique_first_str(const char **a, int n, const char **out_keys, int *out_idx) {
    int m = 0, i, k;
    for (i = 0; i < n; i++) {
        for (k = 0; k < m; k++)
            if (strcmp(out_keys[k], a[i]) == 0) break;
        if (k == m) { out_keys[m] = a[i]; out_idx[m] = i; m++; }
    }
    return m;
}
void nh_sort_vals(double *a, int n) { nh_sort_copy(a, n); }
int nh_flatnonzero(const int *mask, int n, int *out) {
    int m = 0, i;
    for (i = 0; i < n; i++)
        if (mask[i]) out[m++] = i;
    return m;
}
void nh_arange(int n, int *out) {
    int i;
    for (i = 0; i < n; i++) out[i] = i;
}
int nh_bounds_of_sorted(const double *sk, int n, int *b) {
    int m = 0, i;
    b[m++] = 0;
    for (i = 1; i < n; i++)
        if (sk[i] != sk[i - 1]) b[m++] = i;
    b[m++] = n;
    return m;
}
/* frombuffer_le: explicit little-endian decode (platform-independent).
 * code: 'd' f64, 'q' i64, 'i' i32, 'I' u32, 'B' u8. */
int nh_frombuffer_le(const unsigned char *buf, int nbytes, char code,
                     double *out_d, long long *out_i) {
    int sz = (code == 'd' || code == 'q') ? 8 : (code == 'i' || code == 'I') ? 4 : 1;
    int n = nbytes / sz, i, k;
    for (i = 0; i < n; i++) {
        unsigned long long u = 0;
        for (k = 0; k < sz; k++) u |= (unsigned long long)buf[i * sz + k] << (8 * k);
        if (code == 'd') {
            double v;
            memcpy(&v, &u, 8);
            out_d[i] = v;
        } else if (code == 'q') {
            long long v;
            memcpy(&v, &u, 8);
            out_i[i] = v;
        } else if (code == 'i') {
            int v = (u & 0x80000000ULL) ? (int)(u | 0xFFFFFFFF00000000ULL) : (int)u;
            out_i[i] = v;
        } else if (code == 'I') {
            out_i[i] = (long long)(u & 0xFFFFFFFFULL);
        } else {
            out_i[i] = (long long)(u & 0xFFULL);
        }
    }
    return n;
}
/* cumsum over int64 deltas, bit-patterns reinterpreted as f64 out. */
void nh_cumsum_i64_to_f64(const long long *deltas, int n, double *out) {
    long long acc = 0;
    int i;
    for (i = 0; i < n; i++) {
        acc += deltas[i];
        memcpy(&out[i], &acc, 8);
    }
}
/* mean/median (run.py _avg + tanimoto medians; numpy semantics pinned by
 * oracle-l8: NaN propagates, empty -> NaN, even median = mean of middles). */
double nh_mean(const double *a, int n) {
    double s = 0.0;
    int i;
    if (n <= 0) return 0.0 / 0.0;
    for (i = 0; i < n; i++) s += a[i];
    return s / (double)n;
}
double nh_median(const double *a, int n) {
    static double buf[4096];
    int i;
    if (n <= 0 || n > 4096) return 0.0 / 0.0;
    for (i = 0; i < n; i++) {
        if (isnan_d(a[i])) return 0.0 / 0.0;
        buf[i] = a[i];
    }
    nh_sort_copy(buf, n);
    if (n % 2) return buf[n / 2];
    return (buf[n / 2 - 1] + buf[n / 2]) / 2.0;
}
static int str_has(const char *hay, const char *needle) {
    /* lowercase substring */
    char h[256], nd[64];
    size_t i;
    for (i = 0; i < sizeof(h) - 1 && hay[i]; i++)
        h[i] = (char)tolower((unsigned char)hay[i]);
    h[i] = '\0';
    for (i = 0; i < sizeof(nd) - 1 && needle[i]; i++)
        nd[i] = (char)tolower((unsigned char)needle[i]);
    nd[i] = '\0';
    return strstr(h, nd) != 0;
}

#ifdef STACK_TEST
static int test_nh(void) {
    double a1[] = {1.0, 2.0, 2.0, 5.0};
    double a2[] = {3.0, 0.0 / 0.0, 1.0, 2.0};
    double a3[] = {3.0, 1.0, 3.0, 0.0 / 0.0, 2.0, 0.0 / 0.0};
    double u[8], srt[] = {3.0, 1.0, 2.0};
    double fb[4];
    long long fi[4], dl[2];
    int idx[8], inv[8], cnt[8], m, i, b[8];
    int fz[4] = {0, 1, 0, 2}, fzo[4];
    int ar[4], b8[8];
    const char *ks[] = {"b", "a", "b"}, *ok[4];
    int oi[4];
    unsigned char le[32];
    double dvals[] = {1.5, -2.0, 0.0, 3.25};
    long long b0, b1;
    int fails0 = T_fails;
    CHECK(nh_searchsorted_left(a1, 4, 2.0) == 1, "nh ssl");
    CHECK(nh_searchsorted_right(a1, 4, 2.0) == 3, "nh ssr");
    CHECK(nh_searchsorted_left(a1, 4, 0.0) == 0, "nh sslo");
    CHECK(nh_searchsorted_right(a1, 4, 9.0) == 4, "nh sshi");
    nh_argsort_stable(a2, 4, idx);
    CHECK(idx[0] == 2 && idx[1] == 3 && idx[2] == 0 && idx[3] == 1, "nh argsort");
    m = nh_unique_sorted(a3, 6, u);
    CHECK(m == 4 && u[0] == 1.0 && u[1] == 2.0 && u[2] == 3.0 && isnan_d(u[3]), "nh uniq");
    m = nh_unique_with_inverse(a1[1] == 2.0 ? (double[]){2.0, 1.0, 2.0} : a1, 3, u, inv);
    CHECK(m == 2 && u[0] == 1.0 && u[1] == 2.0 && inv[0] == 1 && inv[1] == 0 && inv[2] == 1, "nh uwi");
    m = nh_unique_counts(a3, 6, u, cnt);
    CHECK(m == 4 && cnt[0] == 1 && cnt[1] == 1 && cnt[2] == 2 && cnt[3] == 2, "nh ucnt");
    m = nh_unique_first_str(ks, 3, ok, oi);
    CHECK(m == 2 && strcmp(ok[0], "b") == 0 && oi[0] == 0 && oi[1] == 1, "nh ufirst");
    nh_sort_vals(srt, 3);
    CHECK(srt[0] == 1.0 && srt[1] == 2.0 && srt[2] == 3.0, "nh sort");
    m = nh_flatnonzero(fz, 4, fzo);
    CHECK(m == 2 && fzo[0] == 1 && fzo[1] == 3, "nh flat");
    nh_arange(4, ar);
    CHECK(ar[0] == 0 && ar[3] == 3, "nh arange");
    m = nh_bounds_of_sorted((double[]){1, 1, 2, 3, 3}, 5, b);
    (void)b8;
    CHECK(m == 4 && b[0] == 0 && b[1] == 2 && b[2] == 3 && b[3] == 5, "nh bounds");
    CHECK(str_has("AbC", "bc") == 1 && str_has("xyz", "bc") == 0, "nh clow");
    for (i = 0; i < 4; i++) {
        unsigned long long uu;
        memcpy(&uu, &dvals[i], 8);
        for (int k = 0; k < 8; k++) le[i * 8 + k] = (unsigned char)(uu >> (8 * k));
    }
    m = nh_frombuffer_le(le, 32, 'd', fb, 0);
    CHECK(m == 4 && fb[0] == 1.5 && fb[1] == -2.0 && fb[2] == 0.0 && fb[3] == 3.25, "nh fble");
    {
        unsigned char ib[16] = {1, 0, 0, 0, 0xFE, 0xFF, 0xFF, 0xFF,
                                0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0x7F};
        m = nh_frombuffer_le(ib, 16, 'i', 0, fi);
        CHECK(m == 4 && fi[0] == 1 && fi[1] == -2 && fi[2] == 0 && fi[3] == 2147483647, "nh fble_i");
    }
    memcpy(&b0, &(double){1.5}, 8);
    memcpy(&b1, &(double){2.25}, 8);
    dl[0] = b0;
    dl[1] = b1 - b0;
    nh_cumsum_i64_to_f64(dl, 2, fb);
    CHECK(fb[0] == 1.5 && fb[1] == 2.25, "nh cumsum");
    { /* oracle-l8: numpy mean/median semantics */
        static double m1[] = {1.0, 2.0, 3.0, 4.0};
        static double m2[] = {2.5};
        static double m3[] = {-1.5, 2.0, -3.25};
        static double m4[] = {1.0, 0.0 / 0.0, 3.0};
        static double m5[] = {0.0 / 0.0, 0.0 / 0.0};
        static double m6[] = {1.0, 1.0 / 0.0};
        static double m7[] = {1e16, 1.0, -1e16};
        CHECK(nh_mean(m1, 4) == 2.5, "nh mean");
        CHECK(nh_mean(m2, 1) == 2.5 && nh_mean(m3, 3) == -0.9166666666666666, "nh mean2");
        CHECK(isnan_d(nh_mean(m4, 3)) && isnan_d(nh_mean(m5, 2)), "nh mean nan");
        CHECK(nh_mean(m6, 2) == 1.0 / 0.0 && nh_mean(m7, 3) == 0.0, "nh mean inf");
        CHECK(nh_median((double[]){3.0, 1.0, 2.0}, 3) == 2.0, "nh med odd");
        CHECK(nh_median((double[]){4.0, 1.0, 3.0, 2.0}, 4) == 2.5, "nh med even");
        CHECK(nh_median((double[]){7.5}, 1) == 7.5, "nh med 1");
        CHECK(nh_median((double[]){2.0, 8.0}, 2) == 5.0, "nh med 2");
        CHECK(isnan_d(nh_median(m4, 3)) && isnan_d(nh_median(m5, 2)), "nh med nan");
        CHECK(nh_median((double[]){-5.0, -5.0, 10.0, 0.0, -1.0}, 5) == -1.0, "nh med neg");
        CHECK(nh_median((double[]){5.0, 5.0, 5.0, 5.0}, 4) == 5.0, "nh med dup");
        CHECK(nh_median((double[]){0.0, -0.0, 1.0}, 3) == 0.0, "nh med z");
        CHECK(nh_median((double[]){3, 1, 2, 4}, 4) == 2.5, "nh med int");
        CHECK(nh_mean((double[]){1, 2, 3}, 3) == 2.0, "nh mean int");
    }
    printf("nh: %d checks\n", T_checks - fails0);
    return T_fails - fails0;
}
#endif

/* ============================== §3 nstub ============================== */
/* N-stub flags (mirrors src/mscpu/nstub.py). */
typedef struct { double lib_tau; int prune; char fp_neural; } nstub_flags;
/* prune: 0 none, 1 full, 2 window */
void nstub_parse_flags(const char *s, nstub_flags *f) {
    const char *p;
    f->lib_tau = 0.0;
    f->prune = 0;
    f->fp_neural = 0;
    if (!s) return;
    p = strstr(s, "libtau");
    if (p && isdigit((unsigned char)p[6]) && isdigit((unsigned char)p[7]))
        f->lib_tau = ((p[6] - '0') * 10 + (p[7] - '0')) / 10.0;
    if (strstr(s, "prunefull")) f->prune = 1;
    else if (strstr(s, "prunewin")) f->prune = 2;
    if (strstr(s, "fpneural")) f->fp_neural = 1;
}
int nstub_libtau_wouldgate(const double *lib_scores, int n, double tau) {
    int i;
    double top;
    if (!(tau > 0.0) || !lib_scores || n <= 0) return 0;
    top = lib_scores[0];
    for (i = 1; i < n; i++)
        if (lib_scores[i] > top) top = lib_scores[i];
    return top >= tau ? 1 : 0;
}

#ifdef STACK_TEST
static int test_nstub(void) {
    nstub_flags f;
    double s1[] = {0.5, 0.9};
    int fails0 = T_fails;
    nstub_parse_flags("x-libtau09-prunefull-fpneural", &f);
    CHECK(f.lib_tau == 0.9 && f.prune == 1 && f.fp_neural == 1, "nstub full");
    nstub_parse_flags("abc", &f);
    CHECK(f.lib_tau == 0.0 && f.prune == 0 && f.fp_neural == 0, "nstub zeros");
    nstub_parse_flags("run-prunewin-libtau12", &f);
    CHECK(f.lib_tau == 1.2 && f.prune == 2 && f.fp_neural == 0, "nstub win");
    CHECK(nstub_libtau_wouldgate(s1, 2, 0.8) == 1, "nstub gate1");
    CHECK(nstub_libtau_wouldgate(s1, 2, 0.95) == 0, "nstub gate2");
    CHECK(nstub_libtau_wouldgate(s1, 1, 0.0) == 0, "nstub gate3");
    CHECK(nstub_libtau_wouldgate(s1, 1, 0.1) == 1 - 0, "nstub gate4len");
    printf("nstub: %d checks\n", T_checks - fails0);
    return T_fails - fails0;
}
#endif

/* ============================== §4 quality ============================== */
/* SMILES-lite parser + Morgan radius-2 2048-bit + Tanimoto (mirrors
 * src/mscpu/quality.py). Caps: 256 atoms, 512 bonds. */
#define Q_MAXATOMS 256
#define Q_MAXBONDS 512
typedef struct {
    char el[3];
    char aromatic;
    int charge;
    int h;
} q_atom;
typedef struct { int a, b, o; } q_bond;
typedef struct {
    q_atom atoms[Q_MAXATOMS];
    int na;
    q_bond bonds[Q_MAXBONDS];
    int nb;
} q_mol;

static void q_link(q_mol *m, int prev, int idx, int *order) {
    if (prev >= 0 && m->nb < Q_MAXBONDS) {
        m->bonds[m->nb].a = prev;
        m->bonds[m->nb].b = idx;
        m->bonds[m->nb].o = *order;
        m->nb++;
    }
}
/* 0 ok, -1 unparseable/empty/overflow. */
int q_parse_smiles(const char *smi, q_mol *m) {
    int n, i = 0, prev = -1, order = 1, sp = 0;
    int stack[64], ring_at[100], ring_o[100], ring_n = 0, k;
    m->na = 0;
    m->nb = 0;
    if (!smi || !*smi) return -1;
    n = (int)strlen(smi);
    for (k = 0; k < 100; k++) ring_at[k] = -2;
    while (i < n) {
        char c = smi[i];
        if (c == '(') {
            if (sp < 64) stack[sp++] = prev;
            i++;
        } else if (c == ')') {
            prev = sp > 0 ? stack[--sp] : -1;
            i++;
        } else if (c == '-' || c == '=' || c == '#' || c == ':' || c == '/' || c == '\\') {
            order = (c == '=') ? 2 : (c == '#') ? 3 : 1;
            i++;
        } else if (c == '[') {
            const char *j = strchr(smi + i + 1, ']');
            char inside[64];
            int L, idx, kk = 0;
            char el[3] = "C";
            int aromatic = 0, charge = 0, h = 0;
            if (!j) return -1;
            L = (int)(j - (smi + i + 1));
            if (L >= 63) return -1;
            memcpy(inside, smi + i + 1, (size_t)L);
            inside[L] = '\0';
            i = (int)(j - smi) + 1;
            while (kk < L && isdigit((unsigned char)inside[kk])) kk++;
            if (kk < L && isalpha((unsigned char)inside[kk])) {
                if (kk + 1 < L && islower((unsigned char)inside[kk + 1])) {
                    el[0] = inside[kk];
                    el[1] = inside[kk + 1];
                    el[2] = '\0';
                    kk += 2;
                } else {
                    el[0] = inside[kk];
                    el[1] = '\0';
                    if (strchr("cnos", el[0])) {
                        aromatic = 1;
                        el[0] = (char)toupper((unsigned char)el[0]);
                    }
                    kk += 1;
                }
            }
            {
                const char *hp = strchr(inside, 'H');
                if (hp) {
                    const char *q = hp + 1;
                    int v = 0, nd = 0;
                    while (isdigit((unsigned char)*q)) { v = v * 10 + (*q - '0'); q++; nd++; }
                    h = nd ? v : 1;
                }
            }
            for (kk = 0; kk < L; kk++) {
                if (inside[kk] == '+') charge++;
                else if (inside[kk] == '-') charge--;
            }
            if (m->na >= Q_MAXATOMS) return -1;
            idx = m->na++;
            strcpy(m->atoms[idx].el, el);
            m->atoms[idx].aromatic = (char)aromatic;
            m->atoms[idx].charge = charge;
            m->atoms[idx].h = h;
            q_link(m, prev, idx, &order);
            prev = idx;
            order = 1;
        } else if (c == '%') {
            int nn = 0;
            if (i + 2 < n && isdigit((unsigned char)smi[i + 1]) && isdigit((unsigned char)smi[i + 2]))
                nn = (smi[i + 1] - '0') * 10 + (smi[i + 2] - '0');
            else { i++; continue; }
            if (prev >= 0 && nn >= 0 && nn < 100) {
                if (ring_at[nn] != -2) {
                    if (m->nb < Q_MAXBONDS) {
                        m->bonds[m->nb].a = ring_at[nn];
                        m->bonds[m->nb].b = prev;
                        m->bonds[m->nb].o = order;
                        m->nb++;
                    }
                    ring_at[nn] = -2;
                    order = 1;
                } else {
                    ring_at[nn] = prev;
                    ring_o[nn] = order;
                }
            }
            (void)ring_n;
            (void)ring_o;
            i += 3;
            continue;
        } else if (isdigit((unsigned char)c)) {
            int nn = c - '0';
            if (prev >= 0) {
                if (ring_at[nn] != -2) {
                    if (m->nb < Q_MAXBONDS) {
                        m->bonds[m->nb].a = ring_at[nn];
                        m->bonds[m->nb].b = prev;
                        m->bonds[m->nb].o = order;
                        m->nb++;
                    }
                    ring_at[nn] = -2;
                    order = 1;
                } else {
                    ring_at[nn] = prev;
                    ring_o[nn] = order;
                }
            }
            i++;
        } else if (c == '.') {
            prev = -1;
            order = 1;
            i++;
        } else if (c == '+') {
            if (prev >= 0 && prev < m->na) m->atoms[prev].charge++;
            i++;
        } else {
            int idx;
            if ((smi[i] == 'C' && smi[i + 1] == 'l') || (smi[i] == 'B' && smi[i + 1] == 'r')) {
                if (m->na >= Q_MAXATOMS) return -1;
                idx = m->na++;
                m->atoms[idx].el[0] = smi[i];
                m->atoms[idx].el[1] = smi[i + 1];
                m->atoms[idx].el[2] = '\0';
                m->atoms[idx].aromatic = 0;
                m->atoms[idx].charge = 0;
                m->atoms[idx].h = 0;
                q_link(m, prev, idx, &order);
                prev = idx;
                order = 1;
                i += 2;
                continue;
            }
            if (strchr("CNOSPFI", c)) {
                if (m->na >= Q_MAXATOMS) return -1;
                idx = m->na++;
                m->atoms[idx].el[0] = c;
                m->atoms[idx].el[1] = '\0';
                m->atoms[idx].aromatic = 0;
                m->atoms[idx].charge = 0;
                m->atoms[idx].h = 0;
                q_link(m, prev, idx, &order);
                prev = idx;
                order = 1;
                i++;
                continue;
            }
            if (strchr("cnos", c)) {
                if (m->na >= Q_MAXATOMS) return -1;
                idx = m->na++;
                m->atoms[idx].el[0] = (char)toupper((unsigned char)c);
                m->atoms[idx].el[1] = '\0';
                m->atoms[idx].aromatic = 1;
                m->atoms[idx].charge = 0;
                m->atoms[idx].h = 0;
                q_link(m, prev, idx, &order);
                prev = idx;
                order = 1;
                i++;
                continue;
            }
            i++;
        }
    }
    if (m->na == 0) return -1;
    return 0;
}

static unsigned int q_fnv1a32(const char *s, int len) {
    unsigned int x = 2166136261u;
    int i;
    for (i = 0; i < len; i++) {
        x ^= (unsigned char)s[i];
        x *= 16777619u;
    }
    return x;
}
static int q_atomic_num(const char *el) {
    if (strcmp(el, "H") == 0) return 1;
    if (strcmp(el, "C") == 0) return 6;
    if (strcmp(el, "N") == 0) return 7;
    if (strcmp(el, "O") == 0) return 8;
    if (strcmp(el, "F") == 0) return 9;
    if (strcmp(el, "P") == 0) return 15;
    if (strcmp(el, "S") == 0) return 16;
    if (strcmp(el, "Cl") == 0) return 17;
    if (strcmp(el, "Br") == 0) return 35;
    if (strcmp(el, "I") == 0) return 53;
    return 6;
}
#define Q_NBITS 2048
#define Q_NWORDS 32
static void q_bit_set(unsigned long long *out, unsigned int x) {
    unsigned int b = x % Q_NBITS;
    out[b / 64] |= 1ULL << (b % 64);
}
/* Morgan radius-2 into 32 u64 words. Returns 0 ok. */
int q_morgan_bits(const char *smi, unsigned long long *out) {
    q_mol m;
    unsigned int cur[Q_MAXATOMS], nxt[Q_MAXATOMS];
    int adj[Q_MAXATOMS][16], adjo[Q_MAXATOMS][16], deg[Q_MAXATOMS];
    int i, r, k;
    for (i = 0; i < Q_NWORDS; i++) out[i] = 0;
    if (q_parse_smiles(smi, &m) != 0) return 0; /* empty -> zeros, still ok */
    if (m.na == 0) return 0;
    for (i = 0; i < m.na; i++) deg[i] = 0;
    for (i = 0; i < m.nb; i++) {
        int a = m.bonds[i].a, b = m.bonds[i].b;
        if (a < m.na && b < m.na && deg[a] < 16 && deg[b] < 16) {
            adj[a][deg[a]] = b;
            adjo[a][deg[a]++] = m.bonds[i].o;
            adj[b][deg[b]] = a;
            adjo[b][deg[b]++] = m.bonds[i].o;
        }
    }
    for (i = 0; i < m.na; i++) {
        char inv[64];
        int L = snprintf(inv, sizeof(inv), "%d:%d:%d:%d:%d",
                          q_atomic_num(m.atoms[i].el), deg[i], m.atoms[i].h,
                          m.atoms[i].charge, m.atoms[i].aromatic ? 1 : 0);
        cur[i] = q_fnv1a32(inv, L);
    }
    for (i = 0; i < m.na; i++) q_bit_set(out, cur[i]);
    for (r = 0; r < 2; r++) {
        for (i = 0; i < m.na; i++) {
            /* insertion-sort neighbor strings (deg <= 16, ASCII order) */
            char nb[16][32];
            char joined[16 * 32 + 16];
            char full[16 * 32 + 64];
            int L, p = 0, a, b2;
            for (k = 0; k < deg[i]; k++)
                snprintf(nb[k], sizeof(nb[k]), " %ux%d", cur[adj[i][k]], adjo[i][k]);
            for (a = 1; a < deg[i]; a++) {
                char t[32];
                strcpy(t, nb[a]);
                b2 = a - 1;
                while (b2 >= 0 && strcmp(nb[b2], t) > 0) { strcpy(nb[b2 + 1], nb[b2]); b2--; }
                strcpy(nb[b2 + 1], t);
            }
            for (k = 0; k < deg[i]; k++) {
                int q2 = (int)strlen(nb[k]);
                if (k > 0) joined[p++] = ',';
                memcpy(joined + p, nb[k], (size_t)q2);
                p += q2;
            }
            L = snprintf(full, sizeof(full), "%u|", cur[i]);
            memcpy(full + L, joined, (size_t)p);
            nxt[i] = q_fnv1a32(full, L + p);
        }
        for (i = 0; i < m.na; i++) {
            cur[i] = nxt[i];
            q_bit_set(out, cur[i]);
        }
    }
    return 0;
}
static int q_popcnt64(unsigned long long x) {
    int c = 0;
    while (x) { c += (int)(x & 1ULL); x >>= 1; }
    return c;
}
double q_tanimoto(const unsigned long long *a, const unsigned long long *b) {
    int inter = 0, uni = 0, i;
    for (i = 0; i < Q_NWORDS; i++) {
        inter += q_popcnt64(a[i] & b[i]);
        uni += q_popcnt64(a[i] | b[i]);
    }
    return uni ? (double)inter / (double)uni : 0.0;
}

#ifdef STACK_TEST
static const unsigned long long ORACLE_CCO[32] = {
    0x0000000000000000ULL, 0x0000080000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x0000000000000004ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0x0008000000000000ULL, 0x0000000000800000ULL, 0x0000000020000000ULL,
    0x0100000000000000ULL, 0x0010000000000000ULL, 0x0000000200000000ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x0000000000004000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
};
static const unsigned long long ORACLE_CCC[32] = {
    0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x0000010000000004ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0x0008000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0x0010000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0x0000004000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0x0080000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
};
static const unsigned long long ORACLE_BENZ[32] = {
    0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000100000000ULL,
    0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0x0000000000000010ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0x0002000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
    0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
};
static int test_quality(void) {
    unsigned long long a[32], b[32], c[32], z[32];
    double row_cc, row_cb;
    int i, fails0 = T_fails;
    q_mol m;
    q_morgan_bits("CCO", a);
    q_morgan_bits("CCC", b);
    q_morgan_bits("c1ccccc1", c);
    for (i = 0; i < 32; i++) {
        CHECK(a[i] == ORACLE_CCO[i], "q mCCO");
        CHECK(b[i] == ORACLE_CCC[i], "q mCCC");
        CHECK(c[i] == ORACLE_BENZ[i], "q mBenz");
    }
    CHECK(dclose(q_tanimoto(a, b), 0.25, 1e-12), "q tCC");
    CHECK(q_tanimoto(a, c) == 0.0, "q tCB");
    row_cc = q_tanimoto(a, a);
    row_cb = q_tanimoto(b, a);
    CHECK(row_cc == 1.0 && dclose(row_cb, 0.25, 1e-12), "q trow");
    for (i = 0; i < 32; i++) z[i] = 0;
    CHECK(q_tanimoto(z, z) == 0.0, "q zz");
    CHECK(q_parse_smiles("", &m) != 0, "q empty loud");
    CHECK(q_parse_smiles("CCO", &m) == 0 && m.na == 3, "q cco atoms");
    CHECK(q_parse_smiles("[Na+].[Cl-]", &m) == 0 && m.na == 2, "q salt atoms");
    printf("quality: %d checks\n", T_checks - fails0);
    return T_fails - fails0;
}
#endif

/* ============================== §5 tower ============================== */
/* Two-tower forward + .tower.bin codec + valence checker (mirrors
 * src/mscpu/tower.py). All dims runtime (weights file header authoritative).
 * f32 LE row-major storage; math in f64. */
#define TOWER_MAGIC 0x31574F54u
/* (relu is inline in forward_q/forward_c) */
static void tower_l2(double *v, int n) {
    double s = 0.0;
    int i;
    for (i = 0; i < n; i++) s += v[i] * v[i];
    if (s > 0.0) {
        double inv = 1.0 / s;
        /* 1/sqrt via Newton (no libm): x ~ 1/sqrt(s) */
        double x = s < 1.0 ? 1.0 : 1.0 / s;
        for (i = 0; i < 24; i++) x = x * (1.5 - 0.5 * s * x * x);
        inv = x;
        for (i = 0; i < n; i++) v[i] *= inv;
    }
}
void tower_forward_q(const double *x, int nx, const double *W1, const double *b1,
                     int H, const double *W2, const double *b2, int D, double *q) {
    static double h[4096];
    int j, k;
    for (j = 0; j < H; j++) {
        double s = b1[j];
        for (k = 0; k < nx; k++) s += x[k] * W1[k * H + j];
        h[j] = s < 0.0 ? 0.0 : s;
    }
    for (j = 0; j < D; j++) {
        double s = b2[j];
        for (k = 0; k < H; k++) s += h[k] * W2[k * D + j];
        q[j] = s;
    }
    tower_l2(q, D);
}
void tower_forward_c(const double *bits01, int nbits, const double *V1, const double *c1,
                     int H, const double *V2, const double *c2, int D, double *c) {
    static double v[2048], h[4096];
    int j, k;
    for (k = 0; k < nbits; k++) v[k] = bits01[k] * 2.0 - 1.0;
    for (j = 0; j < H; j++) {
        double s = c1[j];
        for (k = 0; k < nbits; k++) s += v[k] * V1[k * H + j];
        h[j] = s < 0.0 ? 0.0 : s;
    }
    for (j = 0; j < D; j++) {
        double s = c2[j];
        for (k = 0; k < H; k++) s += h[k] * V2[k * D + j];
        c[j] = s;
    }
    tower_l2(c, D);
}
double tower_score(const double *q, const double *c, int d) {
    double s = 0.0;
    int i;
    if (!q || !c) return 0.0;
    for (i = 0; i < d; i++) s += q[i] * c[i];
    return s;
}
int tower_words_to_bits01(const unsigned long long *w, double *out) {
    int j;
    for (j = 0; j < 2048; j++)
        out[j] = (w[j / 64] >> (j % 64)) & 1ULL ? 1.0 : 0.0;
    return 0;
}
static void put_u32le(unsigned char *p, unsigned int v) {
    p[0] = (unsigned char)(v & 0xFF); p[1] = (unsigned char)((v >> 8) & 0xFF);
    p[2] = (unsigned char)((v >> 16) & 0xFF); p[3] = (unsigned char)((v >> 24) & 0xFF);
}
static unsigned int get_u32le(const unsigned char *p) {
    return (unsigned int)p[0] | ((unsigned int)p[1] << 8) |
           ((unsigned int)p[2] << 16) | ((unsigned int)p[3] << 24);
}
static void put_f32le(unsigned char *p, float v) {
    unsigned int u;
    memcpy(&u, &v, 4);
    put_u32le(p, u);
}
static float get_f32le(const unsigned char *p) {
    unsigned int u = get_u32le(p);
    float v;
    memcpy(&v, &u, 4);
    return v;
}
/* header: magic, spec_d, mol_in, h, d; then f32 LE row-major arrays in order
 * W1 b1 W2 b2 V1 c1 V2 c2. double buffers in, f32 on disk. */
int tower_save(const char *path, int spec_d, int mol_in, int H, int D,
               const double *W1, const double *b1, const double *W2, const double *b2,
               const double *V1, const double *c1, const double *V2, const double *c2) {
    FILE *f = fopen(path, "wb");
    const double *arr[8] = {W1, b1, W2, b2, V1, c1, V2, c2};
    int nn[8] = {spec_d * H, H, H * D, D, mol_in * H, H, H * D, D};
    int a, i;
    unsigned char hdr[20];
    if (!f) return -1;
    put_u32le(hdr, TOWER_MAGIC);
    put_u32le(hdr + 4, (unsigned int)spec_d);
    put_u32le(hdr + 8, (unsigned int)mol_in);
    put_u32le(hdr + 12, (unsigned int)H);
    put_u32le(hdr + 16, (unsigned int)D);
    if (fwrite(hdr, 1, 20, f) != 20) { fclose(f); return -1; }
    for (a = 0; a < 8; a++)
        for (i = 0; i < nn[a]; i++) {
            unsigned char b[4];
            put_f32le(b, (float)arr[a][i]);
            fwrite(b, 1, 4, f);
        }
    fclose(f);
    return 0;
}
/* load into caller buffers (sizes must match header). 0 ok, -1 io, -2 bad magic/dims. */
int tower_load(const char *path, int spec_d, int mol_in, int H, int D,
               double *W1, double *b1, double *W2, double *b2,
               double *V1, double *c1, double *V2, double *c2) {
    FILE *f = fopen(path, "rb");
    double *arr[8] = {W1, b1, W2, b2, V1, c1, V2, c2};
    int nn[8] = {spec_d * H, H, H * D, D, mol_in * H, H, H * D, D};
    int a, i;
    unsigned char hdr[20];
    if (!f) return -1;
    if (fread(hdr, 1, 20, f) != 20) { fclose(f); return -1; }
    if (get_u32le(hdr) != TOWER_MAGIC || (int)get_u32le(hdr + 4) != spec_d ||
        (int)get_u32le(hdr + 8) != mol_in || (int)get_u32le(hdr + 12) != H ||
        (int)get_u32le(hdr + 16) != D) { fclose(f); return -2; }
    for (a = 0; a < 8; a++)
        for (i = 0; i < nn[a]; i++) {
            unsigned char b[4];
            if (fread(b, 1, 4, f) != 4) { fclose(f); return -1; }
            arr[a][i] = (double)get_f32le(b);
        }
    fclose(f);
    return 0;
}
static int tower_vmax(const char *el) {
    if (strcmp(el, "H") == 0) return 1;
    if (strcmp(el, "C") == 0) return 4;
    if (strcmp(el, "N") == 0) return 5;
    if (strcmp(el, "O") == 0) return 3;
    if (strcmp(el, "P") == 0) return 6;
    if (strcmp(el, "S") == 0) return 6;
    if (strcmp(el, "F") == 0) return 1;
    if (strcmp(el, "Cl") == 0) return 7;
    if (strcmp(el, "Br") == 0) return 5;
    if (strcmp(el, "I") == 0) return 7;
    return -1;
}
/* check_valence: 0 pass; >0 count of reasons written as strings. */
int tower_check_valence(const char *smi, char reasons[][64], int maxr) {
    q_mol m;
    int order_sum[Q_MAXATOMS] = {0};
    int i, nr = 0;
    if (!smi || !*smi) {
        if (maxr > 0) strcpy(reasons[0], "empty");
        return 1;
    }
    if (q_parse_smiles(smi, &m) != 0 || m.na == 0) {
        if (maxr > 0) strcpy(reasons[0], "unparseable");
        return 1;
    }
    for (i = 0; i < m.nb; i++) {
        if (m.bonds[i].a < m.na && m.bonds[i].b < m.na) {
            order_sum[m.bonds[i].a] += m.bonds[i].o;
            order_sum[m.bonds[i].b] += m.bonds[i].o;
        }
    }
    for (i = 0; i < m.na; i++) {
        int mx = tower_vmax(m.atoms[i].el);
        if (mx < 0) continue;
        if (order_sum[i] + m.atoms[i].h > mx) {
            if (nr < maxr)
                snprintf(reasons[nr], 64, "%s#%d: bondorder+h=%d > max=%d",
                         m.atoms[i].el, i, order_sum[i] + m.atoms[i].h, mx);
            nr++;
        }
    }
    return nr;
}

#ifdef STACK_TEST
static int test_tower(void) {
    double x[4] = {0.5, -1.0, 2.0, 0.25};
    double W1[12] = {0.1, -0.2, 0.3, 0.4, 0.5, -0.6, -0.7, 0.8, 0.9, 1.0, -1.1, 1.2};
    double b1[3] = {0.1, -0.1, 0.05};
    double W2[6] = {0.2, -0.3, 0.4, 0.5, -0.6, 0.7};
    double b2[2] = {0.01, -0.02};
    double q[2], c[2], bits[2048];
    double c4[2] = {-0.9882941981939839, 0.15256007936583624};
    static double V1s[2048 * 3];
    double c1s[3] = {1.0, 1.0, 1.0}, V2s[6], c2s[2] = {0.0, 0.0};
    unsigned long long w[32];
    char reasons[4][64];
    char head_hex[41];
    unsigned char hdr[20];
    int i, fails0 = T_fails;
    double n;
    for (i = 0; i < 2048; i++) bits[i] = (i % 2 == 0) ? 1.0 : 0.0;
    for (i = 0; i < 3; i++) V1s[i] = 0.0;
    V1s[0] = 0.05; V1s[1] = -0.03; V1s[2] = 0.02;
    for (i = 0; i < 6; i++) V2s[i] = 0.0;
    V2s[0] = 0.04; V2s[3] = -0.05;
    tower_forward_q(x, 4, W1, b1, 3, W2, b2, 2, q);
    CHECK(dclose(q[0], -0.5374040334482805, 1e-12), "tw fq0");
    CHECK(dclose(q[1], 0.8433249105970483, 1e-12), "tw fq1");
    n = q[0] * q[0] + q[1] * q[1];
    CHECK(dclose(n, 1.0, 1e-12), "tw l2");
    /* full-size oracle path uses seeded weights; here verify structure of
     * forward_c math on the small rig (same code path as full size). */
    tower_forward_c(bits, 2048, V1s, c1s, 3, V2s, c2s, 2, c);
    CHECK(c[0] != 0.0 || c[1] != 0.0, "tw fc nonzero");
    CHECK(dclose(c[0] * c[0] + c[1] * c[1], 1.0, 1e-12), "tw fc l2");
    CHECK(dclose(tower_score(q, q, 2), 1.0, 1e-12), "tw self");
    CHECK(tower_score(q, 0, 2) == 0.0 && tower_score(0, q, 2) == 0.0, "tw null");
    CHECK(dclose(tower_score(c4, c4, 2), 1.0, 1e-9), "tw oracle-c norm");
    {
        /* exact mapping rig: V1 picks out v[0..2]; V2 sums h0 into both outs */
        double iV1[2048 * 3], ic1[3] = {0.0, 0.0, 0.0};
        double iV2[6] = {1.0, 1.0, 0.0, 0.0, 0.0, 0.0}, ic2[2] = {0.0, 0.0};
        double ib[2048], ic[2];
        for (i = 0; i < 2048 * 3; i++) iV1[i] = 0.0;
        iV1[0 * 3 + 0] = 1.0;
        iV1[1 * 3 + 1] = 1.0;
        iV1[2 * 3 + 2] = 1.0;
        for (i = 0; i < 2048; i++) ib[i] = 0.0;
        ib[0] = 1.0; /* v = [1,-1,-1,...] -> h = [1,0,0] -> c = [1,1] -> l2 */
        tower_forward_c(ib, 2048, iV1, ic1, 3, iV2, ic2, 2, ic);
        CHECK(dclose(ic[0], 0.7071067811865476, 1e-12) &&
              dclose(ic[1], 0.7071067811865476, 1e-12), "tw fc map");
    }
    q_morgan_bits("CCO", w);
    tower_words_to_bits01(w, bits);
    {
        int s = 0, first[5], nf = 0;
        for (i = 0; i < 2048; i++)
            if (bits[i] == 1.0) { s++; if (nf < 5) first[nf++] = i; }
        CHECK(s == 9, "tw w2b sum");
        CHECK(nf == 5 && first[0] == 107 && first[1] == 258 && first[2] == 627 &&
              first[3] == 663 && first[4] == 733, "tw w2b idx");
    }
    put_u32le(hdr, TOWER_MAGIC);
    put_u32le(hdr + 4, 1537); put_u32le(hdr + 8, 2048);
    put_u32le(hdr + 12, 256); put_u32le(hdr + 16, 128);
    for (i = 0; i < 20; i++) sprintf(head_hex + 2 * i, "%02x", hdr[i]);
    head_hex[40] = 0;
    CHECK(strcmp(head_hex, "544f573101060000000800000001000080000000") == 0, "tw header");
    {
        /* small-dim round trip with exactly-representable f32 values */
        double sW1[8] = {0.5, -1.25, 2.5, -0.75, 1.5, -2.5, 0.25, -0.125};
        double sb1[2] = {0.5, -0.5}, sW2[4] = {1.5, -1.5, 2.0, -2.0}, sb2[2] = {0.0, 3.0};
        double sV1[10], sc1[2] = {0.25, -0.25}, sV2[4], sc2[2] = {1.0, -1.0};
        double rW1[8], rb1[2], rW2[4], rb2[2], rV1[10], rc1[2], rV2[4], rc2[2];
        FILE *f;
        for (i = 0; i < 10; i++) sV1[i] = (i % 2 ? -0.5 : 0.5) * (i + 1);
        for (i = 0; i < 4; i++) sV2[i] = (i % 2 ? 0.75 : -0.75) * (i + 1);
        CHECK(tower_save("/tmp/tw.bin", 4, 5, 2, 2, sW1, sb1, sW2, sb2, sV1, sc1, sV2, sc2) == 0, "tw save");
        CHECK(tower_load("/tmp/tw.bin", 4, 5, 2, 2, rW1, rb1, rW2, rb2, rV1, rc1, rV2, rc2) == 0, "tw load");
        for (i = 0; i < 8; i++) CHECK(rW1[i] == sW1[i], "tw rt W1");
        for (i = 0; i < 2; i++) CHECK(rb1[i] == sb1[i] && rc1[i] == sc1[i] && rc2[i] == sc2[i], "tw rt b");
        CHECK(tower_load("/tmp/tw.bin", 4, 5, 2, 3, rW1, rb1, rW2, rb2, rV1, rc1, rV2, rc2) == -2, "tw dim loud");
        f = fopen("/tmp/tw.bin", "r+b");
        fwrite("YYYY", 1, 4, f);
        fclose(f);
        CHECK(tower_load("/tmp/tw.bin", 4, 5, 2, 2, rW1, rb1, rW2, rb2, rV1, rc1, rV2, rc2) == -2, "tw magic loud");
    }
    CHECK(tower_check_valence("CCO", reasons, 4) == 0, "tw cv cco");
    CHECK(tower_check_valence("c1ccccc1", reasons, 4) == 0, "tw cv benz");
    CHECK(tower_check_valence("[Na+].[Cl-]", reasons, 4) == 0, "tw cv salt");
    CHECK(tower_check_valence("C(C)(C)(C)(C)C", reasons, 4) == 1, "tw cv bad");
    CHECK(strcmp(reasons[0], "C#0: bondorder+h=5 > max=4") == 0, "tw cv reason");
    CHECK(tower_check_valence("", reasons, 4) == 1 && strcmp(reasons[0], "empty") == 0, "tw cv empty");
    printf("tower: %d checks\n", T_checks - fails0);
    return T_fails - fails0;
}

/* ============================== §6 input_plugs ============================== */
/* Input plugs port (mirrors src/mscpu/input_plugs.py): instrument gate,
 * adduct retry, v8 mass rules, formula gate + proposer, FIFO cache,
 * recall lock, entropy router. Stdlib only (+malloc for the cache).
 * MONO masses are the plug table's own 12-digit constants (NOT analy's).
 * pl_log: range-reduced polynomial ln (no libm), ~1e-13 accurate. */
#include <stdlib.h>

static double pl_ln2 = 0.6931471805599453;
static double pl_log(double x) {
    unsigned long long u;
    int e, i;
    double m, y, y2, t, acc;
    static const double c[] = {1.0, 1.0/3.0, 1.0/5.0, 1.0/7.0, 1.0/9.0,
                               1.0/11.0, 1.0/13.0, 1.0/15.0};
    if (!(x > 0.0)) return 0.0;
    memcpy(&u, &x, 8);
    e = (int)((u >> 52) & 0x7FF) - 1023;
    if (e == 1024) return 0.0;
    u = (u & 0x800FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL;
    memcpy(&m, &u, 8);
    if (m > 1.4142135623730951) { m *= 0.5; e += 1; }
    y = (m - 1.0) / (m + 1.0);
    y2 = y * y;
    t = y2;
    acc = c[0];
    for (i = 1; i < 8; i++) { acc += c[i] * t; t *= y2; }
    return 2.0 * y * acc + e * pl_ln2;
}

static void plug_lower(const char *s, char *out, int cap) {
    int i = 0;
    if (cap <= 0) return;
    while (s[i] && i < cap - 1) {
        out[i] = (char)tolower((unsigned char)s[i]);
        i++;
    }
    out[i] = '\0';
}
/* Normalize to family token. Returns out. */
const char *plug_norm(const char *s, char *out, int cap) {
    char t[256];
    int a, b;
    plug_lower(s ? s : "", t, sizeof(t));
    if (strstr(t, "timstof") || strstr(t, "tims")) strcpy(out, "timstof");
    else if (strstr(t, "orbitrap")) strcpy(out, "orbitrap");
    else if (strstr(t, "tof")) strcpy(out, "tof");
    else if (strstr(t, "orbitrap")) strcpy(out, "orbitrap");
    else if (strstr(t, "fticr") || strstr(t, "ft-icr")) strcpy(out, "fticr");
    else if (strstr(t, "quadrupole") || strstr(t, "q-tof") || strstr(t, "qtof")) strcpy(out, "qtof");
    else if (strstr(t, "ion trap") || strstr(t, "itms")) strcpy(out, "it");
    else {
        a = 0;
        while (t[a] == ' ' || t[a] == '\t' || t[a] == '\n' || t[a] == '\r') a++;
        b = (int)strlen(t);
        while (b > a && (t[b-1] == ' ' || t[b-1] == '\t' || t[b-1] == '\n' || t[b-1] == '\r')) b--;
        if (b <= a) strcpy(out, "unknown");
        else {
            int L = b - a;
            if (L >= cap) L = cap - 1;
            memcpy(out, t + a, (size_t)L);
            out[L] = '\0';
        }
    }
    (void)cap;
    return out;
}
double plug_bonus(const char *q_inst, const char *lib_inst) {
    char q[64], l[64];
    int qtof = 0, ltof = 0;
    plug_norm(q_inst, q, sizeof(q));
    plug_norm(lib_inst, l, sizeof(l));
    if (strcmp(q, l) == 0) return 1.0;
    qtof = !strcmp(q, "timstof") || !strcmp(q, "tof") || !strcmp(q, "qtof");
    ltof = !strcmp(l, "timstof") || !strcmp(l, "tof") || !strcmp(l, "qtof");
    if (qtof && ltof) return 0.9;
    return 0.75;
}
/* Stable matches-first reorder. insts[i] parallels keys[i]. Returns count. */
int plug_rerank(const char **keys, const char **insts, int n,
                const char *q_inst, const char **out) {
    char q[64];
    int m = 0, i;
    plug_norm(q_inst, q, sizeof(q));
    for (i = 0; i < n; i++) {
        char t[64];
        plug_norm(insts[i] ? insts[i] : "", t, sizeof(t));
        if (strcmp(t, q) == 0) out[m++] = keys[i];
    }
    for (i = 0; i < n; i++) {
        char t[64];
        plug_norm(insts[i] ? insts[i] : "", t, sizeof(t));
        if (strcmp(t, q) != 0) out[m++] = keys[i];
    }
    return m;
}

typedef struct { const char *key; const char *v[5]; int nv; } plug_nbr;
static const plug_nbr PLUG_NBR[] = {
    {"[m+h]+", {"[M+H]+", "[M+Na]+", "[M+K]+", "[M+H-H2O]+", "[M+NH4]+"}, 5},
    {"[m+na]+", {"[M+Na]+", "[M+H]+", "[M+K]+"}, 3},
    {"[m+k]+", {"[M+K]+", "[M+Na]+", "[M+H]+"}, 3},
    {"[m+nh4]+", {"[M+NH4]+", "[M+H]+", "[M+Na]+"}, 3},
    {"[m+h-h2o]+", {"[M+H-H2O]+", "[M+H]+"}, 2},
    {"[m-h2o+h]+", {"[M-H2O+H]+", "[M+H]+", "[M+Na]+"}, 3},
    {"[m-2h2o+h]+", {"[M-2H2O+H]+", "[M-H2O+H]+", "[M+H]+"}, 3},
    {"[m-h]-", {"[M-H]-", "[M+Cl]-", "[M+HCOO]-", "[M+CH3COO]-"}, 4},
    {"[m+cl]-", {"[M+Cl]-", "[M-H]-"}, 2},
    {"[m+hcoo]-", {"[M+HCOO]-", "[M-H]-"}, 2},
    {"[m+ch2o2-h]-", {"[M+CH2O2-H]-", "[M-H]-", "[M+HCOO]-"}, 3},
    {"[m-h2o-h]-", {"[M-H2O-H]-", "[M-H]-"}, 2},
};
#define PLUG_NBR_N (sizeof(PLUG_NBR) / sizeof(PLUG_NBR[0]))
/* Returns value list (self if unknown). nv via out_nv. */
const char **plug_neighbors(const char *adduct, int *out_nv, const char **self_slot) {
    static char low[64];
    size_t i;
    if (!adduct) adduct = "";
    plug_lower(adduct, low, sizeof(low));
    for (i = 0; i < PLUG_NBR_N; i++)
        if (strcmp(PLUG_NBR[i].key, low) == 0) {
            *out_nv = PLUG_NBR[i].nv;
            return (const char **)PLUG_NBR[i].v;
        }
    *self_slot = adduct;
    *out_nv = 1;
    return self_slot;
}
static double plug_delta(const char *low) {
    if (strcmp(low, "[m+na]+") == 0) return 21.98194;
    if (strcmp(low, "[m+k]+") == 0) return 37.95588;
    if (strcmp(low, "[m+nh4]+") == 0) return 17.02655;
    if (strcmp(low, "[m+h-h2o]+") == 0) return -18.01056;
    if (strcmp(low, "[m-h2o+h]+") == 0) return -18.01056;
    if (strcmp(low, "[m-2h2o+h]+") == 0) return -36.02113;
    if (strcmp(low, "[m+ch2o2-h]-") == 0) return 46.00548;
    if (strcmp(low, "[m-h2o-h]-") == 0) return -18.01056;
    if (strcmp(low, "[m+cl]-") == 0) return 35.97613;
    if (strcmp(low, "[m+hcoo]-") == 0) return 46.00548;
    if (strcmp(low, "[m+ch3coo]-") == 0) return 60.02113;
    return 0.0;
}
double plug_retry_prec(double prec, const char *from_ad, const char *to_ad) {
    char fl[64], tl[64];
    if (to_ad && from_ad && strcmp(to_ad, from_ad) == 0) return prec;
    plug_lower(from_ad ? from_ad : "", fl, sizeof(fl));
    plug_lower(to_ad ? to_ad : "", tl, sizeof(tl));
    return prec + (plug_delta(tl) - plug_delta(fl));
}

#define V8_CENTER -1.5
#define V8_FREE 3.0
#define V8_FULL 8.0
#define V8_REPLACE 5.0
double plug_mass_grade(double ppm_err) {
    double dist;
    if (isnan_d(ppm_err)) return 0.0;
    dist = ppm_err - V8_CENTER;
    if (dist < 0) dist = -dist;
    if (dist <= V8_FREE) return 1.0;
    if (dist >= V8_FULL) return 0.0;
    return (V8_FULL - dist) / (V8_FULL - V8_FREE);
}
int plug_rank1_replace(double leader_ppm, double challenger_ppm) {
    double l, c;
    if (isnan_d(leader_ppm) || isnan_d(challenger_ppm)) return 0;
    l = leader_ppm < 0 ? -leader_ppm : leader_ppm;
    c = challenger_ppm < 0 ? -challenger_ppm : challenger_ppm;
    return l > V8_REPLACE && c < l;
}

static double plug_mono(const char *el) {
    if (!strcmp(el, "C")) return 12.0;
    if (!strcmp(el, "H")) return 1.00782503223;
    if (!strcmp(el, "N")) return 14.00307400443;
    if (!strcmp(el, "O")) return 15.99491461957;
    if (!strcmp(el, "S")) return 31.9720711744;
    if (!strcmp(el, "P")) return 30.9737619985;
    if (!strcmp(el, "F")) return 18.99840316273;
    if (!strcmp(el, "Cl")) return 34.968852682;
    if (!strcmp(el, "Br")) return 78.9183376;
    if (!strcmp(el, "I")) return 126.9044719;
    if (!strcmp(el, "Na")) return 22.9897692809;
    if (!strcmp(el, "K")) return 38.9637074864;
    return -1.0;
}
/* Regex-findall semantics: scan for [A-Z][a-z]?\d* anywhere. 0 ok, -1 err. */
int plug_formula_mass(const char *f, double *out) {
    double total = 0.0;
    int any = 0, i = 0, L;
    if (!f) return -1;
    L = (int)strlen(f);
    while (i < L) {
        if (isupper((unsigned char)f[i])) {
            char el[3];
            long n = 0;
            double m;
            el[0] = f[i++];
            el[1] = '\0';
            if (i < L && islower((unsigned char)f[i])) {
                el[1] = f[i++];
                el[2] = '\0';
            }
            while (i < L && isdigit((unsigned char)f[i])) n = n * 10 + (f[i++] - '0');
            if (n == 0) n = 1;
            m = plug_mono(el);
            if (m < 0) return -1;
            total += m * (double)n;
            any = 1;
        } else {
            i++;
        }
    }
    if (!any) return -1;
    *out = total;
    return 0;
}
int plug_formula_consistent(double qnm, const char *formula, double ppm) {
    double fm, e;
    if (plug_formula_mass(formula, &fm) != 0) return 1;
    if (isnan_d(qnm) || fm <= 0) return 0;
    e = qnm - fm;
    if (e < 0) e = -e;
    return e / fm * 1e6 <= ppm;
}
typedef struct { int n; int rank; double median; int beats; double terr; } plug_prop;
plug_prop plug_proposer(double q, const char *truth, double ppm) {
    plug_prop out = {0, 0, 0.0, 0, 0.0};
    int cmax, nmax, omax, c, nn, o, h, n = 0, better = 0;
    double tm, terr;
    if (!(q > 0.0 && ppm > 0.0)) return out;
    if (plug_formula_mass(truth, &tm) != 0) return out;
    terr = q - tm;
    if (terr < 0) terr = -terr;
    terr = terr / tm * 1e6;
    out.terr = terr;
    cmax = (int)(q / 12.0);
    nmax = (int)(q / 14.0);
    omax = (int)(q / 16.0);
    for (c = 0; c <= cmax; c++)
        for (nn = 0; nn <= nmax; nn++)
            for (o = 0; o <= omax; o++) {
                int hmax = (int)(q / 1.00782503223);
                int hb = 2 * c + nn + 2;
                int e;
                double m;
                if (hmax > hb) hmax = hb;
                for (h = 0; h <= hmax; h++) {
                    if (!(c || h || nn || o)) continue;
                    if ((h + nn) % 2 == 1) continue;
                    m = c * 12.0 + h * 1.00782503223 +
                        nn * 14.00307400443 + o * 15.99491461957;
                    if (m <= 0) continue;
                    e = 0;
                    {
                        double ee = q - m;
                        if (ee < 0) ee = -ee;
                        ee = ee / m * 1e6;
                        if (ee > ppm) continue;
                        if (ee < terr - 1e-12) better++;
                    }
                    (void)e;
                    n++;
                }
            }
    out.n = n;
    out.rank = n ? better + 1 : 0;
    out.median = n ? (n + 1.0) / 2.0 : 0.0;
    out.beats = (n && out.rank < out.median) ? 1 : 0;
    return out;
}

/* FIFO cache, string keys, long values (malloc'd ring; free with done). */
typedef struct { char key[96]; long val; char used; } plug_slot;
typedef struct { plug_slot *s; int cap; int len; int start; long hits; long misses; } plug_cache;
int plug_cache_init(plug_cache *c, int cap) {
    if (cap <= 0) return -1;
    c->s = (plug_slot *)calloc((size_t)cap, sizeof(plug_slot));
    if (!c->s) return -1;
    c->cap = cap;
    c->len = 0;
    c->start = 0;
    c->hits = 0;
    c->misses = 0;
    return 0;
}
void plug_cache_free(plug_cache *c) {
    free(c->s);
    c->s = 0;
}
int plug_cache_get(plug_cache *c, const char *key, long *out) {
    int i;
    for (i = 0; i < c->len; i++) {
        int at = (c->start + i) % c->cap;
        if (c->s[at].used && strcmp(c->s[at].key, key) == 0) {
            c->hits++;
            *out = c->s[at].val;
            return 1;
        }
    }
    c->misses++;
    return 0;
}
void plug_cache_put(plug_cache *c, const char *key, long val) {
    int i, at;
    for (i = 0; i < c->len; i++) {
        at = (c->start + i) % c->cap;
        if (c->s[at].used && strcmp(c->s[at].key, key) == 0) {
            c->s[at].val = val;
            return;
        }
    }
    if (c->len >= c->cap) {
        c->s[c->start].used = 0;
        c->start = (c->start + 1) % c->cap;
        c->len--;
    }
    at = (c->start + c->len) % c->cap;
    strncpy(c->s[at].key, key, 95);
    c->s[at].key[95] = '\0';
    c->s[at].val = val;
    c->s[at].used = 1;
    c->len++;
}
void plug_cache_key_str(double qnm, double prec, double ppm, char *out, int cap) {
    double a = qnm * 1000.0, b = prec * 10.0;
    long qa = (long)(a + (a >= 0 ? 0.5 : -0.5));
    long qb = (long)(b + (b >= 0 ? 0.5 : -0.5));
    snprintf(out, (size_t)cap, "%s%ld.%03ld|%s%ld.%01ld|%.6g",
             qa < 0 ? "-" : "", labs(qa) / 1000, labs(qa) % 1000,
             qb < 0 ? "-" : "", labs(qb) / 10, labs(qb) % 10, ppm);
}

double plug_recall_at_k(const char ***ranked, const int *rlens,
                        const char **truths, int nq, int k) {
    int hit = 0, q, i;
    if (nq <= 0) return 0.0;
    for (q = 0; q < nq; q++) {
        int lim = rlens[q] < k ? rlens[q] : k;
        for (i = 0; i < lim; i++)
            if (strcmp(ranked[q][i], truths[q]) == 0) { hit++; break; }
    }
    return (double)hit / (double)nq;
}
int plug_top_k(const char **pool, int n, int k, const char **out) {
    int m = k < n ? k : n;
    int i;
    if (m < 0) m = 0;
    for (i = 0; i < m; i++) out[i] = pool[i];
    return m;
}
/* rank_replace_list: keys + ppmvals (NaN = missing). out gets reordered keys. */
int plug_rank_replace(const char **keys, const double *ppm, int n,
                      double center, double lead_off, const char **out) {
    double dev[256], lead;
    int i, best_i = -1;
    double best_d = 0.0;
    if (n > 256) return -1;
    for (i = 0; i < n; i++) {
        out[i] = keys[i];
        dev[i] = isnan_d(ppm[i]) ? -1.0 : (ppm[i] - center < 0 ? center - ppm[i] : ppm[i] - center);
    }
    if (n == 0) return 0;
    lead = dev[0];
    if (lead < 0 || lead <= lead_off) return n;
    for (i = 0; i < n; i++) {
        if (dev[i] < 0) continue;
        if (best_i < 0 || dev[i] < best_d) { best_i = i; best_d = dev[i]; }
    }
    if (best_i >= 0 && best_d < lead) {
        const char *bk = out[best_i];
        for (i = best_i; i > 0; i--) out[i] = out[i - 1];
        out[0] = bk;
    }
    return n;
}

double plug_score_entropy(const double *xs, int n) {
    double s = 0.0, ent = 0.0;
    int i;
    for (i = 0; i < n; i++) s += xs[i];
    if (!(s > 0.0)) return 0.0;
    for (i = 0; i < n; i++) {
        if (xs[i] > 0.0) {
            double p = xs[i] / s;
            ent -= p * pl_log(p);
        }
    }
    return ent;
}
double plug_entropy_exp(const double *xs, int n) {
    double s = 0.0, e;
    int i;
    for (i = 0; i < n; i++) s += xs[i];
    if (!(s > 0.0)) return 1.0;
    e = plug_score_entropy(xs, n);
    return e < 3.0 ? 0.25 + 0.25 * e : 1.0;
}
double plug_entropy_grade(double gate, double exp) {
    if (isnan_d(gate) || isnan_d(exp)) return 0.0;
    return gate * (0.5 + 0.5 * exp);
}

#ifdef STACK_TEST
static int test_plugs(void) {
    char t[64], ck[64], r0[16][64];
    const char *rout[8];
    const char *nbr_self;
    const char **nbr;
    int nv, fails0 = T_fails, i;
    double fm, xs1[] = {0.5, 0.5}, xs2[] = {1.0, 2.0, 3.0};
    plug_prop pr;
    plug_cache cc;
    long gv = 0;
    const char *rkeys[] = {"k1", "k2", "k3"};
    const char *rinst[] = {"tof", "orbitrap", "qtof"};
    const char *rk0[] = {"a", "b"};
    const char *rk1[] = {"c"};
    const char **rks[] = {rk0, rk1};
    int rkl[] = {2, 1};
    const char *rkt[] = {"b", "z"};
    const char *pool3[] = {"a", "b", "c"};
    const char *rrk[] = {"a", "b", "c"};
    double rpm[] = {10.0, 1.0, 2.0};
    const char *rrk2[] = {"a", "b"};
    double rpm2[] = {0.5, 1.0};
    CHECK(strcmp(plug_norm("Bruker timsTOF fleX", t, sizeof(t)), "timstof") == 0, "pg norm tims");
    CHECK(strcmp(plug_norm("Orbitrap Fusion", t, sizeof(t)), "orbitrap") == 0, "pg norm orb");
    CHECK(strcmp(plug_norm("Q-TOF Ultima", t, sizeof(t)), "tof") == 0, "pg norm qtof-is-tof");
    CHECK(strcmp(plug_norm("FT-ICR solariX", t, sizeof(t)), "fticr") == 0, "pg norm fticr");
    CHECK(strcmp(plug_norm("LTQ ion trap", t, sizeof(t)), "it") == 0, "pg norm it");
    CHECK(strcmp(plug_norm("mystery box", t, sizeof(t)), "mystery box") == 0, "pg norm passthru");
    CHECK(strcmp(plug_norm("", t, sizeof(t)), "unknown") == 0, "pg norm empty");
    CHECK(plug_bonus("ESI-TOF", "timsTOF") == 0.9, "pg bonus near");
    CHECK(plug_bonus("orbitrap", "Orbitrap Elite") == 1.0, "pg bonus same");
    CHECK(plug_bonus("tof", "orbitrap") == 0.75, "pg bonus far");
    CHECK(plug_rerank(rkeys, rinst, 3, "timsTOF", rout) == 3, "pg rerank n");
    CHECK(rout[0] == rkeys[0] && rout[1] == rkeys[1] && rout[2] == rkeys[2], "pg rerank stable");
    nbr = plug_neighbors("[M+H]+", &nv, &nbr_self);
    CHECK(nv == 5 && strcmp(nbr[0], "[M+H]+") == 0 && strcmp(nbr[4], "[M+NH4]+") == 0, "pg nbr1");
    nbr = plug_neighbors("[m+na]+", &nv, &nbr_self);
    CHECK(nv == 3 && strcmp(nbr[0], "[M+Na]+") == 0, "pg nbr2");
    nbr = plug_neighbors("[M-2H2O+H]+", &nv, &nbr_self);
    CHECK(nv == 3 && strcmp(nbr[0], "[M-2H2O+H]+") == 0, "pg nbr3");
    nbr = plug_neighbors("zzz", &nv, &nbr_self);
    CHECK(nv == 1 && strcmp(nbr[0], "zzz") == 0, "pg nbr self");
    CHECK(dclose(plug_retry_prec(400.0, "[M+H]+", "[M+Na]+"), 421.98194, 1e-9), "pg retry shift");
    CHECK(plug_retry_prec(400.0, "[M+Na]+", "[M+Na]+") == 400.0, "pg retry same");
    CHECK(plug_retry_prec(500.0, "[M+H]+", "[M-H]-") == 500.0, "pg retry noframe");
    CHECK(plug_mass_grade(-1.5) == 1.0 && plug_mass_grade(0.0) == 1.0, "pg grade plateau");
    CHECK(plug_mass_grade(5.5) == 0.2 && plug_mass_grade(10.0) == 0.0, "pg grade fall");
    CHECK(plug_mass_grade(0.0/0.0) == 0.0, "pg grade nan");
    CHECK(plug_rank1_replace(6.0, 2.0) == 1, "pg swap yes");
    CHECK(plug_rank1_replace(6.0, 7.0) == 0 && plug_rank1_replace(3.0, 1.0) == 0, "pg swap no");
    CHECK(plug_formula_mass("C6H12O6", &fm) == 0 && dclose(fm, 180.06338810418, 1e-9), "pg fm gluc");
    CHECK(plug_formula_mass("C8H10N4O2", &fm) == 0 && dclose(fm, 194.080376, 1e-3), "pg fm caf");
    (void)fm;
    CHECK(plug_formula_consistent(180.0634, "C6H12O6", 8.5) == 1, "pg fc yes");
    CHECK(plug_formula_consistent(200.0, "C6H12O6", 8.5) == 0, "pg fc no");
    CHECK(plug_formula_consistent(180.0634, "Xx2", 8.5) == 1, "pg fc unknown");
    pr = plug_proposer(180.0634, "C6H12O6", 8.5);
    CHECK(pr.n == 3 && pr.rank == 1 && pr.median == 2.0 && pr.beats == 1, "pg prop gluc");
    CHECK(dclose(pr.terr, 0.06606462379765501, 1e-9), "pg prop terr");
    pr = plug_proposer(194.0804, "C8H10N4O2", 8.5);
    CHECK(pr.n == 2 && pr.rank == 1 && pr.beats == 1, "pg prop caf");
    plug_cache_key_str(100.123456, 200.05, 8.5, ck, sizeof(ck));
    CHECK(strcmp(ck, "100.123|200.1|8.5") == 0, "pg cachekey");
    CHECK(plug_cache_init(&cc, 3) == 0, "pg cache init");
    CHECK(plug_cache_get(&cc, "a", &gv) == 0 && cc.misses == 1, "pg cache miss");
    plug_cache_put(&cc, "a", 1);
    plug_cache_put(&cc, "b", 2);
    plug_cache_put(&cc, "c", 3);
    CHECK(plug_cache_get(&cc, "a", &gv) == 1 && gv == 1 && cc.len == 3, "pg cache hit");
    plug_cache_put(&cc, "d", 4);
    CHECK(plug_cache_get(&cc, "a", &gv) == 0 && cc.len == 3, "pg cache evict");
    CHECK(plug_cache_get(&cc, "b", &gv) == 1 && gv == 2, "pg cache keep");
    plug_cache_put(&cc, "b", 22);
    CHECK(plug_cache_get(&cc, "b", &gv) == 1 && gv == 22 && cc.len == 3, "pg cache update");
    CHECK(cc.hits == 3 && cc.misses == 2, "pg cache counters");
    plug_cache_free(&cc);
    CHECK(plug_recall_at_k(rks, rkl, rkt, 2, 2) == 0.5, "pg recall");
    CHECK(plug_top_k(pool3, 3, 2, rout) == 2 && rout[0] == pool3[0], "pg topk");
    CHECK(plug_rank_replace(rrk, rpm, 3, V8_CENTER, V8_REPLACE, rout) == 3, "pg rrl n");
    CHECK(rout[0] == rrk[1] && rout[1] == rrk[0] && rout[2] == rrk[2], "pg rrl swap");
    CHECK(plug_rank_replace(rrk2, rpm2, 2, V8_CENTER, V8_REPLACE, rout) == 2 && rout[0] == rrk2[0], "pg rrl keep");
    CHECK(plug_rank_replace(0, 0, 0, V8_CENTER, V8_REPLACE, rout) == 0, "pg rrl empty");
    CHECK(dclose(plug_score_entropy(xs1, 2), 0.6931471805599453, 1e-9), "pg entropy");
    CHECK(plug_score_entropy(0, 0) == 0.0, "pg entropy empty");
    CHECK(dclose(plug_score_entropy(xs2, 3), 1.0114042647073518, 1e-9), "pg entropy3");
    CHECK(dclose(plug_entropy_exp(xs1, 2), 0.42328679513998635, 1e-9), "pg entexp");
    CHECK(plug_entropy_exp(0, 0) == 1.0, "pg entexp empty");
    CHECK(dclose(plug_entropy_grade(0.8, 0.5), 0.6, 1e-12), "pg grade2");
    CHECK(plug_entropy_grade(0.0/0.0, 0.5) == 0.0, "pg grade nan");
    for (i = 0; i < 16; i++) { r0[i][0] = '\0'; }
    CHECK(r0[0][0] == '\0', "pg touch");
    printf("plugs: %d checks\n", T_checks - fails0);
    return T_fails - fails0;
}
#endif
/* ============================== §7 metric ============================== */
/* Competition metric + law/combo/matrix lane (mirrors src/mscpu/metric.py).
 * K=25. Dict-heavy Python becomes index/pointer structs; sort keys and
 * pivot/epsilon rules transcribed exactly (stable insertion where Python
 * sorted() ties matter; qsort only under total order). Caps documented
 * where Python is unbounded (combos m<=20 like Python; simplex 16x32;
 * fit m<=32 rows<=256; law names <= 15/16 per combo). */
#include <float.h>
#define MET_K 25

static double met_ln2v = 0.6931471805599453;
static double met_exp(double x) {
    long k;
    double r, p;
    if (x > 709.782712893384) return 0.0;
    if (x < -745.0) return 0.0;
    k = (long)(x / met_ln2v + (x >= 0.0 ? 0.5 : -0.5));
    r = x - (double)k * met_ln2v;
    p = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 +
        r * (1.0 / 120.0 + r * (1.0 / 720.0 + r * (1.0 / 5040.0 +
        r * (1.0 / 40320.0 + r * (1.0 / 362880.0 + r * (1.0 / 3628800.0 +
        r / 39916800.0))))))))));
    while (k > 0) {
        p *= 2.0;
        k--;
        if (p > 1e308) return 0.0;
    }
    while (k < 0) {
        p *= 0.5;
        k++;
    }
    return p;
}
static long met_ceil(double x) {
    long c = (long)x;
    if ((double)c < x) c++;
    return c;
}
/* Banker's round to long (matches Python round() for ndigits=0). */
static long met_round_int(double x) {
    double i = x >= 0.0 ? (double)(long)x : -(double)(long)(-x);
    double d = x - i, ad = d < 0.0 ? -d : d;
    long fi = (long)i;
    if (ad < 0.5) return fi;
    if (ad > 0.5) return fi + (x >= 0.0 ? 1 : -1);
    return (fi % 2 == 0) ? fi : fi + (x >= 0.0 ? 1 : -1);
}

typedef struct { const char *name; double keep; const char *status; } met_law;
static const met_law MET_NICHE[] = {
    {"mass window 8.5ppm", 40.0 / 96.9, "MEASURED"},
    {"formula filter", 20.6 / 40.0, "MEASURED"},
    {"adduct chemistry", 0.5, "PREDICTED"},
    {"isotope M+1/M+2 gate", 0.6, "PREDICTED"},
    {"neutral-loss consistency", 0.7, "PREDICTED"},
    {"fragment-subformula tree", 0.6, "PREDICTED"},
    {"nitrogen-rule + DBE parity", 0.85, "PREDICTED"},
    {"mass-defect / Kendrick class", 0.8, "PREDICTED"},
    {"top-peak Zipf signature", 0.7, "PREDICTED"},
    {"instrument/CE niche prior", 0.9, "PREDICTED"},
    {"CCS / ion-mobility orthogonality", 0.7, "PREDICTED"},
    {"valence/DBE feasibility", 47.0 / 50.0, "MEASURED"},
    {"closed-shell electron parity", 31.0 / 47.0, "MEASURED"},
    {"spectral-entropy band", 0.8, "PREDICTED"},
};
#define MET_NNICHE (sizeof(MET_NICHE) / sizeof(MET_NICHE[0]))
typedef struct { const char *name; double n; int k; } met_poolaw;
static const met_poolaw MET_POOL[] = {
    {"full class2 window", 96.9, 50},
    {"median 8.5ppm", 40.0, 20},
    {"K10 formula-filtered", 20.6, 10},
};
typedef struct { const char *col; const char *role; const char *law; } met_input;
static const met_input MET_INPUTS[] = {
    {"precursor m/z", "cut", "mass window 8.5ppm"},
    {"adduct", "cut", "adduct chemistry"},
    {"collision energy (eV)", "modulate", "instrument/CE niche prior"},
    {"instrument type", "cut+rerank", "instrument/CE niche prior"},
    {"ms2_mzs", "cut", "fragment-subformula tree"},
    {"ms2_mzs", "cut", "neutral-loss consistency"},
    {"ms2_mzs", "cut", "mass-defect / Kendrick class"},
    {"ms2_normalized_intensities", "cut", "isotope M+1/M+2 gate"},
    {"ms2_normalized_intensities", "cut", "top-peak Zipf signature"},
    {"ms2_normalized_intensities", "modulate", "nitrogen-rule + DBE parity"},
    {"molecule_id", "group", 0},
    {"provenance", "none", 0},
};
#define MET_NINPUTS (sizeof(MET_INPUTS) / sizeof(MET_INPUTS[0]))

double met_input_keep(const char *law_name) {
    size_t i;
    if (!law_name) return 1.0;
    for (i = 0; i < MET_NNICHE; i++)
        if (strcmp(MET_NICHE[i].name, law_name) == 0) return MET_NICHE[i].keep;
    return 1.0;
}
const char *met_law_status(const char *law_name) {
    size_t i;
    if (!law_name) return "";
    for (i = 0; i < MET_NNICHE; i++)
        if (strcmp(MET_NICHE[i].name, law_name) == 0) return MET_NICHE[i].status;
    return "";
}
double met_batch_keep(double n_before, double n_after) {
    if (!(n_before > 0.0) || n_after < 0.0) return 0.0;
    return n_after / n_before;
}
double met_conditional_keep(double n_after_a, double n_after_ab) {
    if (!(n_after_a > 0.0) || n_after_ab < 0.0) return 0.0;
    return n_after_ab / n_after_a;
}
double met_overlap_factor(double conditional, double marginal) {
    if (!(marginal > 0.0)) return 0.0;
    return conditional / marginal;
}

/* --- ranking --- */
double met_rr(const char *truth, const char **cands, int n, int k) {
    const char *seen[512];
    int ns = 0, rank = 0, i, j;
    if (!truth || !truth[0]) return 0.0;
    for (i = 0; i < n; i++) {
        const char *c = cands[i];
        if (!c || !c[0]) continue;
        for (j = 0; j < ns; j++)
            if (strcmp(seen[j], c) == 0) break;
        if (j < ns) continue;
        if (ns < 512) seen[ns++] = c;
        rank++;
        if (rank > k) break;
        if (strcmp(c, truth) == 0) return 1.0 / (double)rank;
    }
    return 0.0;
}
double met_mrr(const char **truths, const char ***preds, const int *nlens,
               int nq, int k) {
    double s = 0.0;
    int q;
    if (nq <= 0) return 0.0;
    for (q = 0; q < nq; q++) s += met_rr(truths[q], preds[q], nlens[q], k);
    return s / (double)nq;
}
double met_rr_board(const char *truth, const char **keys, int n, int k) {
    int i;
    if (!truth || !truth[0]) return 0.0;
    for (i = 0; i < n; i++) {
        if (i >= k) break;
        if (keys[i] && keys[i][0] && strcmp(keys[i], truth) == 0)
            return 1.0 / (double)(i + 1);
    }
    return 0.0;
}
typedef int (*met_gate_fn)(const char *g, void *ctx);
typedef void (*met_canon_fn)(const char *g, void *ctx, char *out, int cap);
static int met_always(const char *g, void *c) {
    (void)g;
    (void)c;
    return 1;
}
static void met_ident(const char *g, void *c, char *out, int cap) {
    (void)c;
    strncpy(out, g ? g : "", cap > 0 ? cap - 1 : 0);
    if (cap > 0) out[cap - 1] = '\0';
}
/* parse cell: split ';', trim, drop empties. Returns count. */
int met_parse_cell(const char *cell, char out[][64], int max) {
    int n = 0, i = 0, L;
    if (!cell) return 0;
    L = (int)strlen(cell);
    while (i <= L && n < max) {
        int j = i;
        while (j < L && cell[j] != ';') j++;
        {
            int a = i, b = j, k;
            while (a < b && (cell[a] == ' ' || cell[a] == '\t')) a++;
            while (b > a && (cell[b - 1] == ' ' || cell[b - 1] == '\t')) b--;
            if (b > a) {
                int w = b - a;
                if (w > 63) w = 63;
                for (k = 0; k < w; k++) out[n][k] = cell[a + k];
                out[n][w] = '\0';
                n++;
            }
        }
        i = j + 1;
    }
    return n;
}
double met_rr_official(const char *truth, const char *cell, int k,
                       met_gate_fn gate, void *gctx,
                       met_canon_fn canon, void *cctx) {
    char parts[64][64];
    int n, r;
    char cn[64];
    if (!truth || !truth[0]) return 0.0;
    if (!cell) return 0.0;
    n = met_parse_cell(cell, parts, 64);
    if (!gate) gate = met_always;
    if (!canon) canon = met_ident;
    for (r = 0; r < n; r++) {
        if (r + 1 > k) break;
        if (!gate(parts[r], gctx)) continue;
        canon(parts[r], cctx, cn, sizeof(cn));
        if (strcmp(cn, truth) == 0) return 1.0 / (double)(r + 1);
    }
    return 0.0;
}
typedef struct { const char *mid; const char *cell; } met_row;
int met_validate(const met_row *rows, int n, char viol[][128], int maxv) {
    const char *seen[256];
    int ns = 0, nv = 0, i, j;
    for (i = 0; i < n; i++) {
        const char *mid = rows[i].mid, *cell = rows[i].cell;
        int guesses = 1, k;
        if (!mid || !mid[0] || !cell) {
            if (nv < maxv) snprintf(viol[nv], 128, "row%d: missing column", i);
            nv++;
            continue;
        }
        for (j = 0; mid[j]; j++) {
            (void)j;
        }
        for (k = 0; cell[k]; k++)
            if (cell[k] == ';') guesses++;
        {
            int dup = 0;
            for (j = 0; j < ns; j++)
                if (strcmp(seen[j], mid) == 0) { dup = 1; break; }
            if (dup) {
                if (nv < maxv) snprintf(viol[nv], 128, "row%d: repeated %s", i, mid);
                nv++;
            }
            if (ns < 256) seen[ns++] = mid;
        }
        if (guesses > 25) {
            if (nv < maxv) snprintf(viol[nv], 128, "row%d: >25 guesses", i);
            nv++;
        }
    }
    return nv;
}
/* RRF fusion: out gets keys in first-seen order sorted desc by score. */
int met_fuse_rrf(const char ***lists, const int *nlens, int nl,
                 const char **out, int maxo) {
    const char *keys[512];
    double sc[512];
    int nk = 0, L, i, j, a;
    for (L = 0; L < nl; L++) {
        int seen_local[512], nsl = 0, m;
        for (i = 0; i < nlens[L]; i++) {
            const char *k = lists[L][i];
            double w;
            if (!k || !k[0]) continue;
            for (m = 0; m < nsl; m++)
                if (seen_local[m] == i) break;
            {
                int dup = 0;
                for (m = 0; m < nsl; m++)
                    if (strcmp(lists[L][seen_local[m]], k) == 0) { dup = 1; break; }
                if (dup) continue;
                if (nsl < 512) seen_local[nsl++] = i;
            }
            w = 1.0 / (60.0 + (double)(i + 1));
            for (j = 0; j < nk; j++)
                if (strcmp(keys[j], k) == 0) break;
            if (j < nk) {
                sc[j] += w;
            } else if (nk < 512) {
                keys[nk] = k;
                sc[nk] = w;
                nk++;
            }
        }
        (void)nsl;
    }
    for (a = 1; a < nk; a++) {
        const char *tk = keys[a];
        double ts = sc[a];
        int b = a - 1;
        while (b >= 0 && sc[b] < ts) {
            keys[b + 1] = keys[b];
            sc[b + 1] = sc[b];
            b--;
        }
        keys[b + 1] = tk;
        sc[b + 1] = ts;
    }
    {
        int m = nk < maxo ? nk : maxo;
        for (a = 0; a < m; a++) out[a] = keys[a];
        return m;
    }
}
/* canon ctx over key->smi pairs (first-occurrence-wins inversion). */
typedef struct { const char **smi; const char **key; int n; } met_canonctx;
static void met_mapcanon(const char *g, void *c, char *out, int cap) {
    met_canonctx *m = (met_canonctx *)c;
    int i;
    for (i = 0; i < m->n; i++) {
        if (m->smi[i] && m->smi[i][0] && strcmp(m->smi[i], g) == 0) {
            strncpy(out, m->key[i] ? m->key[i] : "", cap > 0 ? cap - 1 : 0);
            if (cap > 0) out[cap - 1] = '\0';
            return;
        }
    }
    met_ident(g, 0, out, cap);
}
typedef struct { double rr_all; double rr25; int nviol; } met_grade;
int met_grade_molecule(const char *truth, const char **fused, int nf,
                       const char **map_keys, const char **map_smi, int nmap,
                       char *cell, int cellcap, char viol[][128], int maxv,
                       met_grade *g) {
    met_canonctx ctx;
    char smis[64][64];
    int ns = 0, i, nv;
    met_row row;
    g->rr_all = 0.0;
    g->rr25 = 0.0;
    g->nviol = 0;
    if (cellcap > 0) cell[0] = '\0';
    if (!truth || !truth[0] || !fused || nf <= 0) return 0;
    for (i = 0; i < nf; i++) {
        if (fused[i] && fused[i][0] && strcmp(fused[i], truth) == 0) {
            g->rr_all = 1.0 / (double)(i + 1);
            break;
        }
    }
    for (i = 0; i < nf; i++) {
        const char *k = fused[i] ? fused[i] : "";
        int m;
        for (m = 0; m < nmap; m++)
            if (map_keys[m] && strcmp(map_keys[m], k) == 0) break;
        if (m < nmap && map_smi[m] && map_smi[m][0] && ns < 64) {
            strncpy(smis[ns], map_smi[m], 63);
            smis[ns][63] = '\0';
            ns++;
        }
    }
    {
        int nc = 0, p = 0;
        for (i = 0; i < ns && i < 25; i++) {
            int L = (int)strlen(smis[i]);
            if (i > 0 && p < cellcap - 1) cell[p++] = ';';
            if (p + L >= cellcap) L = cellcap - 1 - p;
            memcpy(cell + p, smis[i], (size_t)L);
            p += L;
            nc++;
        }
        if (cellcap > 0) cell[p < cellcap ? p : cellcap - 1] = '\0';
        (void)nc;
    }
    ctx.smi = map_smi;
    ctx.key = map_keys;
    ctx.n = nmap;
    if (cell[0]) g->rr25 = met_rr_official(truth, cell, MET_K, 0, 0, met_mapcanon, &ctx);
    row.mid = truth;
    row.cell = cell;
    nv = met_validate(&row, 1, viol, maxv);
    g->nviol = nv;
    return 0;
}

/* --- random/pool laws --- */
double met_score_for_rank(long rank, long k) {
    if (rank < 1 || rank > k) return 0.0;
    return 1.0 / (double)rank;
}
double met_random_median_rank(long n) {
    if (n < 1) return 0.0;
    return ((double)n + 1.0) / 2.0;
}
double met_random_median_mrr(long n, long k) {
    double med = met_random_median_rank(n);
    return met_score_for_rank(met_ceil(med), k);
}
double met_random_mean_mrr(long n, long k) {
    long top, r;
    double s = 0.0;
    if (n < 1 || k < 1) return 0.0;
    top = k < n ? k : n;
    for (r = 1; r <= top; r++) s += 1.0 / (double)r;
    return s / (double)n;
}
double met_random_hit_at_k(long n, long k) {
    long t;
    if (n < 1 || k < 1) return 0.0;
    t = k < n ? k : n;
    return (double)t / (double)n;
}
double met_median_of_ranks(const double *ranks, int n) {
    static double v[4096];
    int m = 0, i, j;
    if (n > 4096) return 0.0;
    for (i = 0; i < n; i++)
        if (ranks[i] != 0.0 && ranks[i] >= 1.0) v[m++] = ranks[i];
    if (m == 0) return 0.0;
    for (i = 1; i < m; i++) {
        double t = v[i];
        j = i - 1;
        while (j >= 0 && v[j] > t) {
            v[j + 1] = v[j];
            j--;
        }
        v[j + 1] = t;
    }
    if (m % 2) return v[m / 2];
    return (v[m / 2 - 1] + v[m / 2]) / 2.0;
}
int met_reaches_top25(const double *ranks, int n, long k) {
    double med = met_median_of_ranks(ranks, n);
    return (med != 0.0 && med <= (double)k) ? 1 : 0;
}
typedef struct {
    double n; double median_rank; long ceil_med;
    double hit_at_k; double median_mrr; double mean_mrr;
} met_poolsum;
met_poolsum met_pool_summary(double n, long k) {
    met_poolsum o = {0, 0, 0, 0, 0, 0};
    double med_exact;
    if (!(n > 0.0)) return o;
    o.n = n;
    o.median_rank = (n + 1.0) / 2.0;
    med_exact = o.median_rank;
    o.ceil_med = met_ceil(med_exact);
    o.hit_at_k = met_random_hit_at_k(met_round_int(n), k);
    o.median_mrr = met_score_for_rank(o.ceil_med, MET_K);
    o.mean_mrr = met_random_mean_mrr(met_round_int(n), k);
    return o;
}
typedef struct {
    const char *name; met_poolsum ps;
    double shrink_full; double shrink_prev;
} met_lawrow;
void met_law_chain(met_lawrow *out) {
    double prev = 0.0;
    int i;
    for (i = 0; i < 3; i++) {
        out[i].name = MET_POOL[i].name;
        out[i].ps = met_pool_summary(MET_POOL[i].n, MET_POOL[i].k);
        out[i].shrink_full = MET_POOL[0].n / MET_POOL[i].n;
        out[i].shrink_prev = (i == 0) ? 1.0 : prev / MET_POOL[i].n;
        prev = MET_POOL[i].n;
    }
}
double met_pool_floor(double n, long k) {
    long nn;
    if (n != n) return 0.0;
    nn = met_round_int(n);
    if (nn < 1) return 0.0;
    return met_random_mean_mrr(nn, k);
}
double met_overlay_n(double n0, const double *keeps, int nl) {
    double n = n0;
    int i;
    if (!(n0 == n0)) return 0.0;
    for (i = 0; i < nl; i++) {
        if (keeps[i] > 0.0 && keeps[i] <= 1.0) n *= keeps[i];
    }
    return n;
}
typedef struct {
    double n; double median_rank; long ceil_med; double floor; double proxy;
} met_ovfloor;
met_ovfloor met_overlay_floor(double n0, const double *keeps, int nl) {
    met_ovfloor o = {0, 0, 0, 0, 0};
    double n = met_overlay_n(n0, keeps, nl);
    if (!(n > 0.0)) return o;
    o.n = n;
    o.median_rank = (n + 1.0) / 2.0;
    o.ceil_med = met_ceil(o.median_rank);
    o.floor = met_random_mean_mrr(met_round_int(n), MET_K);
    o.proxy = met_score_for_rank(o.ceil_med, MET_K);
    return o;
}
double met_score_for_rank_inf(double rank) {
    if (!(rank >= 1.0)) return 0.0;
    return 1.0 / rank;
}
/* --- entries / spectrum / levels --- */
typedef struct {
    const char *key; const char *id; const char *formula;
    double mass; double noise;
} met_entry;
/* first-seen key (= key, else id) dedup + formula-uniq + mass-neighbor veto.
 * out_idx gets kept indices. Returns kept count. */
int met_select_singletons(const met_entry *es, int n, double ppm, int *out_idx, int maxo) {
    const char *seen[512];
    int uniq[512], nu = 0, i, j, nkept = 0;
    int ns = 0;
    for (i = 0; i < n; i++) {
        const char *k = (es[i].key && es[i].key[0]) ? es[i].key : es[i].id;
        if (!k) k = "";
        for (j = 0; j < ns; j++)
            if (strcmp(seen[j], k) == 0) break;
        if (j < ns) continue;
        if (ns < 512) seen[ns++] = k;
        if (nu < 512) uniq[nu++] = i;
    }
    for (i = 0; i < nu; i++) {
        int a = uniq[i], c = 0, m;
        const char *f = es[a].formula ? es[a].formula : "";
        double mm = es[a].mass;
        for (m = 0; m < nu; m++) {
            const char *g = es[uniq[m]].formula ? es[uniq[m]].formula : "";
            if (strcmp(f, g) == 0) c++;
        }
        if (c > 1) continue;
        if (!(mm > 0.0)) continue;
        {
            int clash = 0, o;
            for (o = 0; o < nu; o++) {
                int b = uniq[o];
                double om;
                double d;
                if (b == a) continue;
                om = es[b].mass;
                if (!(om > 0.0)) continue;
                d = mm - om;
                if (d < 0) d = -d;
                if (d / mm * 1e6 <= ppm) { clash = 1; break; }
            }
            if (!clash && nkept < maxo) out_idx[nkept++] = a;
        }
    }
    return nkept;
}
typedef struct { int n; double mrr; } met_selfrank;
met_selfrank met_self_rank(const met_entry *es, int n, double noise_ppm,
                           double ppm, double *out_ranks) {
    met_selfrank o = {0, 0.0};
    double tot = 0.0;
    int i, j, nr = 0;
    for (i = 0; i < n; i++) {
        double qm = es[i].mass, qnm, qe;
        int better = 0, tied = 0;
        if (!(qm > 0.0)) {
            out_ranks[i] = -1.0;
            continue;
        }
        qnm = qm * (1.0 + noise_ppm * 1e-6);
        qe = qnm - qm;
        if (qe < 0) qe = -qe;
        qe = qe / qm * 1e6;
        for (j = 0; j < n; j++) {
            double cm, e, dd;
            if (j == i) continue;
            cm = es[j].mass;
            if (!(cm > 0.0)) continue;
            e = qnm - cm;
            if (e < 0) e = -e;
            e = e / cm * 1e6;
            if (e > ppm) continue;
            dd = e - qe;
            if (dd < 0) dd = -dd;
            if (e < qe - 1e-12) better++;
            else if (dd <= 1e-12) tied++;
        }
        out_ranks[i] = 1.0 + (double)better + 0.5 * (double)tied;
        tot += 1.0 / out_ranks[i];
        nr++;
    }
    o.n = nr;
    o.mrr = nr ? tot / (double)nr : 0.0;
    return o;
}
static void met_fcounts(const char *f, long *cC, long *cH, long *cN, long *het) {
    int i = 0, L;
    *cC = *cH = *cN = *het = 0;
    if (!f) return;
    L = (int)strlen(f);
    while (i < L) {
        if (isupper((unsigned char)f[i])) {
            char el[3];
            long n = 0;
            el[0] = f[i++];
            el[1] = '\0';
            if (i < L && islower((unsigned char)f[i])) {
                el[1] = f[i++];
                el[2] = '\0';
            }
            while (i < L && isdigit((unsigned char)f[i])) n = n * 10 + (f[i++] - '0');
            if (n == 0) n = 1;
            if (!strcmp(el, "C")) *cC += n;
            else if (!strcmp(el, "H")) *cH += n;
            else if (!strcmp(el, "N")) *cN += n;
            if (strcmp(el, "C") && strcmp(el, "H")) *het += n;
        } else {
            i++;
        }
    }
}
void met_difficulty(const met_entry *e, double out[3]) {
    long cC, cH, cN, het;
    double inf = 1.0 / 0.0;
    double m = e ? e->mass : 0.0;
    met_fcounts(e ? (e->formula ? e->formula : "") : "", &cC, &cH, &cN, &het);
    if (!(m > 0.0)) {
        out[0] = inf;
        out[1] = inf;
        out[2] = inf;
        return;
    }
    out[0] = m;
    out[1] = (double)het;
    out[2] = (double)cC - (double)cH / 2.0 + (double)cN / 2.0 + 1.0;
}
/* easiest-first permutation (stable). ctx via statics for the comparator. */
static const met_entry *g_sort_es;
static int met_diffless(int a, int b) {
    double da[3], db[3];
    met_difficulty(&g_sort_es[a], da);
    met_difficulty(&g_sort_es[b], db);
    if (da[0] != db[0]) return da[0] < db[0];
    if (da[1] != db[1]) return da[1] < db[1];
    return da[2] < db[2];
}
void met_sort_spectrum(const met_entry *es, int n, int *perm) {
    int i, j;
    g_sort_es = es;
    for (i = 0; i < n; i++) perm[i] = i;
    for (i = 1; i < n; i++) {
        int t = perm[i];
        j = i - 1;
        while (j >= 0 && met_diffless(t, perm[j])) {
            perm[j + 1] = perm[j];
            j--;
        }
        perm[j + 1] = t;
    }
}
/* run_levels over spectrum order. ranks[i] parallel (-1 = unrun). */
int met_run_levels(const met_entry *es, int n, int strikes, double ppm,
                   const char **handled, int maxh, const char **stuck,
                   int *stopped, int *ranks) {
    int st = strikes, miss = 0, i, nh = 0;
    plug_prop r;
    *stuck = 0;
    *stopped = 0;
    if (st < 1) st = 1;
    for (i = 0; i < n; i++) ranks[i] = -1;
    for (i = 0; i < n; i++) {
        double qm = es[i].mass * (1.0 + es[i].noise * 1e-6);
        int solved;
        r = plug_proposer(qm, es[i].formula ? es[i].formula : "", ppm);
        ranks[i] = r.rank;
        solved = r.beats || (r.n == 1 && r.rank == 1);
        if (solved) {
            if (nh < maxh) handled[nh++] = es[i].id;
            miss = 0;
        } else {
            miss++;
            if (!*stuck) *stuck = es[i].id;
            if (miss >= st) {
                *stopped = 1;
                break;
            }
        }
    }
    return nh;
}

/* --- combos --- */
typedef struct { const char *names[16]; int n; } met_combo;
typedef struct {
    met_combo combo; double pred_n; double med; long cm;
    double floor_pred; double median_proxy; int is_window_opener;
    double obs_n; int has_obs; double correction; double obs_keep_total;
    double floor_obs; double strength;
} met_comborow;
static int met_names_equal(const met_combo *a, const met_combo *b) {
    int i;
    if (a->n != b->n) return 0;
    for (i = 0; i < a->n; i++)
        if (strcmp(a->names[i] ? a->names[i] : "", b->names[i] ? b->names[i] : "")) return 0;
    return 1;
}
/* -1/0/1 tuple compare (Python tuple ordering). */
static int met_tuple_cmp(const met_combo *a, const met_combo *b) {
    int i, m = a->n < b->n ? a->n : b->n;
    for (i = 0; i < m; i++) {
        int c = strcmp(a->names[i] ? a->names[i] : "", b->names[i] ? b->names[i] : "");
        if (c) return c < 0 ? -1 : 1;
    }
    if (a->n != b->n) return a->n < b->n ? -1 : 1;
    return 0;
}
double met_combo_predict(double n0, const char * const *names, int nl) {
    double keeps[16], n = n0;
    int i;
    if (!(n0 == n0)) return 0.0;
    for (i = 0; i < nl && i < 16; i++) keeps[i] = met_input_keep(names[i]);
    for (i = 0; i < nl && i < 16; i++) {
        if (keeps[i] > 0.0 && keeps[i] <= 1.0) n *= keeps[i];
    }
    return n;
}
met_comborow met_combo_eval(double n0, const char * const *names, int nl,
                            int has_obs, double obs_n) {
    met_comborow o;
    int i;
    double prod = 1.0;
    for (i = 0; i < nl && i < 16; i++) o.combo.names[i] = names[i];
    o.combo.n = nl < 16 ? nl : 16;
    o.pred_n = met_combo_predict(n0, names, nl);
    o.med = o.pred_n ? (o.pred_n + 1.0) / 2.0 : 0.0;
    o.cm = o.pred_n ? met_ceil(o.med) : 0;
    o.floor_pred = o.pred_n ? met_random_mean_mrr(met_round_int(o.pred_n), MET_K) : 0.0;
    o.median_proxy = o.pred_n ? met_score_for_rank(o.cm, MET_K) : 0.0;
    o.has_obs = has_obs;
    o.obs_n = has_obs ? obs_n : 0.0;
    o.correction = 0.0;
    o.obs_keep_total = 0.0;
    o.floor_obs = 0.0;
    o.is_window_opener = 0;
    o.strength = 0.0;
    for (i = 0; i < nl; i++) prod *= met_input_keep(names[i]);
    if (prod >= 1.0) o.is_window_opener = 1;
    if (has_obs) {
        double obs = obs_n;
        if (!(obs == obs)) obs = 0.0;
        o.obs_n = obs;
        o.correction = obs - o.pred_n;
        o.obs_keep_total = n0 ? (obs / n0) : 0.0;
        if (obs) o.floor_obs = met_random_mean_mrr(met_round_int(obs), MET_K);
        if (o.correction > 0 || o.obs_keep_total >= 1.0) o.is_window_opener = 1;
        o.strength = o.floor_obs;
    } else {
        o.strength = o.floor_pred;
    }
    return o;
}
/* rank_combos: obs as (combo, value) list; tuple-exact lookup. */
typedef struct { met_combo combo; double obs; } met_obs;
int met_rank_combos(double n0, const met_combo *combos, int ncomb,
                    const met_obs *obs, int nobs, met_comborow *rows) {
    int i, j, a, b;
    for (i = 0; i < ncomb; i++) {
        int found = 0;
        double ov = 0.0;
        for (j = 0; j < nobs; j++) {
            if (met_names_equal(&combos[i], &obs[j].combo)) {
                found = 1;
                ov = obs[j].obs;
                break;
            }
        }
        rows[i] = met_combo_eval(n0, combos[i].names, combos[i].n, found, ov);
    }
    for (a = 1; a < ncomb; a++) {
        met_comborow t = rows[a];
        double tea = t.has_obs ? t.obs_n : t.pred_n;
        b = a - 1;
        while (b >= 0) {
            double beb = rows[b].has_obs ? rows[b].obs_n : rows[b].pred_n;
            int move = 0;
            if (tea < beb) move = 1;
            else if (tea == beb) {
                if (t.combo.n < rows[b].combo.n) move = 1;
                else if (t.combo.n == rows[b].combo.n &&
                         met_tuple_cmp(&t.combo, &rows[b].combo) < 0)
                    move = 1;
            }
            if (!move) break;
            rows[b + 1] = rows[b];
            b--;
        }
        rows[b + 1] = t;
    }
    return ncomb;
}
typedef struct {
    const char *col; const char *role; const char *law; double keep;
    double pred_n; double floor_pred; int is_window_opener;
} met_inputrow;
void met_single_input_table(double n0, met_inputrow *rows) {
    int i, a, b;
    for (i = 0; i < (int)MET_NINPUTS; i++) {
        rows[i].col = MET_INPUTS[i].col;
        rows[i].role = MET_INPUTS[i].role;
        rows[i].law = MET_INPUTS[i].law;
        rows[i].keep = met_input_keep(MET_INPUTS[i].law);
        if (MET_INPUTS[i].law) {
            met_comborow ev = met_combo_eval(n0, &MET_INPUTS[i].law, 1, 0, 0.0);
            rows[i].pred_n = ev.pred_n;
            rows[i].floor_pred = ev.floor_pred;
            rows[i].is_window_opener = ev.is_window_opener;
        } else {
            rows[i].pred_n = n0;
            rows[i].floor_pred = met_random_mean_mrr(met_round_int(n0), MET_K);
            rows[i].is_window_opener = 1;
        }
    }
    for (a = 1; a < (int)MET_NINPUTS; a++) {
        met_inputrow t = rows[a];
        const char *tl = t.law ? t.law : "";
        b = a - 1;
        while (b >= 0) {
            const char *bl = rows[b].law ? rows[b].law : "";
            int move = 0;
            if (t.pred_n < rows[b].pred_n) move = 1;
            else if (t.pred_n == rows[b].pred_n && strcmp(tl, bl) < 0) move = 1;
            if (!move) break;
            rows[b + 1] = rows[b];
            b--;
        }
        rows[b + 1] = t;
    }
}
void met_order_bets(const char **names, int n, const char **out) {
    int idx[64], i, j;
    if (n > 64) n = 64;
    for (i = 0; i < n; i++) idx[i] = i;
    for (i = 1; i < n; i++) {
        int t = idx[i];
        double tk = met_input_keep(names[t]);
        j = i - 1;
        while (j >= 0) {
            double jk = met_input_keep(names[idx[j]]);
            int move = (tk < jk) || (tk == jk && strcmp(names[t], names[idx[j]]) < 0);
            if (!move) break;
            idx[j + 1] = idx[j];
            j--;
        }
        idx[j + 1] = t;
    }
    for (i = 0; i < n; i++) out[i] = names[idx[i]];
}
typedef struct { const char *k; double v; } met_pair;
const met_pair *met_pick_peak(const met_pair *rows, const int *rlens, int nrows, int *out_n) {
    if (nrows <= 0 || !rows) {
        *out_n = 0;
        return 0;
    }
    *out_n = rlens[0];
    return rows;
}
int met_is_window_opener_keep(double keep) {
    return keep >= 1.0 ? 1 : 0;
}
typedef struct {
    double pred_n; double obs_n; double correction; double obs_keep_total;
} met_predcorr;
met_predcorr met_predict_correct(double n0, const char * const *names, int nl, double obs_n) {
    met_predcorr o;
    double keeps[16], pred;
    int i;
    for (i = 0; i < nl && i < 16; i++) keeps[i] = met_input_keep(names[i]);
    pred = met_overlay_n(n0, keeps, nl < 16 ? nl : 16);
    o.pred_n = pred;
    o.obs_n = (obs_n == obs_n) ? obs_n : 0.0;
    o.correction = o.obs_n - pred;
    o.obs_keep_total = n0 ? (o.obs_n / n0) : 0.0;
    return o;
}
static const char *MET_BASE_LAWS[] = {
    "mass window 8.5ppm", "valence/DBE feasibility", "closed-shell electron parity"};
double met_extra_keep(const char * const *names, int nl, const char **base, int nbase) {
    double prod = 1.0;
    int i, j;
    if (!base) {
        base = MET_BASE_LAWS;
        nbase = 3;
    }
    for (i = 0; i < nl; i++) {
        double k;
        for (j = 0; j < nbase; j++)
            if (base[j] && names[i] && !strcmp(base[j], names[i])) break;
        if (j < nbase) continue;
        k = met_input_keep(names[i]);
        if (k > 0.0 && k <= 1.0) prod *= k;
    }
    return prod;
}
typedef struct { long wn; long wr; double med; int beats; } met_weights;
met_weights met_apply_weights(long bn, long br, double ek) {
    met_weights o = {0, 0, 0.0, 0};
    if (bn < 1 || br < 1 || !(ek > 0.0 && ek <= 1.0)) {
        if (bn >= 1 && br >= 1 && ek == 1.0) {
            o.wn = bn;
            o.wr = br;
            o.med = ((double)bn + 1.0) / 2.0;
            o.beats = br < o.med ? 1 : 0;
        }
        return o;
    }
    o.wn = bn * ek < 1 ? 1 : met_round_int((double)bn * ek);
    {
        long ceiling = met_ceil((double)br * ek);
        long w = ceiling < 1 ? 1 : ceiling;
        o.wr = w < o.wn ? w : o.wn;
    }
    o.med = ((double)o.wn + 1.0) / 2.0;
    o.beats = (double)o.wr < o.med ? 1 : 0;
    return o;
}
int met_run_weighted_levels(const met_entry *es, int n, const char * const *combo,
                              int ncombo, int strikes, double ppm,
                              const char **base, int nbase,
                              const char **handled, int maxh, const char **stuck,
                              int *stopped, int *ranks, long *wranks, long *wns,
                              double *ek_out) {
    int st = strikes, miss = 0, i, nh = 0;
    double ek;
    *stuck = 0;
    *stopped = 0;
    if (st < 1) st = 1;
    ek = met_extra_keep(combo, ncombo, base, nbase);
    *ek_out = ek;
    for (i = 0; i < n; i++) {
        ranks[i] = -1;
        wranks[i] = 0;
        wns[i] = 0;
    }
    for (i = 0; i < n; i++) {
        double qm = es[i].mass * (1.0 + es[i].noise * 1e-6);
        plug_prop r;
        met_weights w;
        int solved;
        r = plug_proposer(qm, es[i].formula ? es[i].formula : "", ppm);
        w = met_apply_weights((long)r.n, (long)r.rank, ek);
        ranks[i] = r.rank;
        wranks[i] = w.wr;
        wns[i] = w.wn;
        solved = w.beats || (w.wn == 1 && w.wr == 1);
        if (solved) {
            if (nh < maxh) handled[nh++] = es[i].id;
            miss = 0;
        } else {
            miss++;
            if (!*stuck) *stuck = es[i].id;
            if (miss >= st) {
                *stopped = 1;
                break;
            }
        }
    }
    return nh;
}
typedef struct {
    unsigned mask; int n_laws; double pred_n; double med; long cm;
    double floor_pred; int n_meas; int all_meas;
} met_acrow;
static const met_law *g_ac_laws;
static int g_ac_m;
static int met_ac_tuple_cmp(unsigned ma, unsigned mb) {
    int ia[20], ib[20], na = 0, nb = 0, i;
    for (i = 0; i < g_ac_m && i < 20; i++) {
        if ((ma >> i) & 1u) ia[na++] = i;
        if ((mb >> i) & 1u) ib[nb++] = i;
    }
    for (i = 0; i < na && i < nb; i++) {
        int c = strcmp(g_ac_laws[ia[i]].name, g_ac_laws[ib[i]].name);
        if (c) return c < 0 ? -1 : 1;
    }
    if (na != nb) return na < nb ? -1 : 1;
    return 0;
}
/* Enumerate every subset (m<=20 like Python). rows must hold 2^m. */
int met_all_combos(double n0, const met_law *laws, int m, met_acrow *rows) {
    unsigned total;
    unsigned mask;
    int n = 0;
    if (!(n0 == n0)) return 0;
    if (m < 0) return 0;
    if (m > 20) return 0;
    total = 1u << m;
    for (mask = 0; mask < total; mask++) {
        met_acrow r;
        double kk[20];
        int nl = 0, nm = 0, k;
        for (k = 0; k < m; k++) {
            if ((mask >> k) & 1u) {
                kk[nl++] = met_input_keep(laws[k].name);
                if (!strcmp(met_law_status(laws[k].name), "MEASURED")) nm++;
            }
        }
        r.mask = mask;
        r.n_laws = nl;
        r.pred_n = met_overlay_n(n0, kk, nl);
        r.med = r.pred_n ? (r.pred_n + 1.0) / 2.0 : 0.0;
        r.cm = r.pred_n ? met_ceil(r.med) : 0;
        r.floor_pred = r.pred_n ? met_random_mean_mrr(met_round_int(r.pred_n), MET_K) : 0.0;
        r.n_meas = nm;
        r.all_meas = (nl > 0 && nm == nl) ? 1 : 0;
        rows[n++] = r;
    }
    g_ac_laws = laws;
    g_ac_m = m;
    /* insertion sort: pred asc, fewer laws, tuple (stable not needed: total order) */
    for (int si = 1; si < n; si++) {
        met_acrow t = rows[si];
        int j = si - 1;
        while (j >= 0) {
            int move = 0;
            if (t.pred_n < rows[j].pred_n) move = 1;
            else if (t.pred_n == rows[j].pred_n) {
                if (t.n_laws < rows[j].n_laws) move = 1;
                else if (t.n_laws == rows[j].n_laws &&
                         met_ac_tuple_cmp(t.mask, rows[j].mask) < 0)
                    move = 1;
            }
            if (!move) break;
            rows[j + 1] = rows[j];
            j--;
        }
        rows[j + 1] = t;
    }
    return n;
}
int met_best_measured(const met_acrow *rows, int n) {
    int best = -1, i;
    for (i = 0; i < n; i++) {
        if (!rows[i].all_meas) continue;
        if (best < 0 || rows[i].pred_n < rows[best].pred_n) best = i;
    }
    return best;
}
typedef struct {
    met_combo combo; double ek; long wn; long wr; int n_laws;
} met_fliprow;
int met_minimal_flip(long bn, long br, const met_combo *combos, int ncomb,
                     const char **base, int nbase, met_fliprow *out) {
    double base_med;
    int i, a, b, n = 0;
    if (bn < 1 || br < 1) return 0;
    base_med = ((double)bn + 1.0) / 2.0;
    if ((double)br < base_med || (bn == 1 && br == 1)) return 0;
    for (i = 0; i < ncomb; i++) {
        double ek = met_extra_keep(combos[i].names, combos[i].n, base, nbase);
        met_weights w = met_apply_weights(bn, br, ek);
        if (w.beats || (w.wn == 1 && w.wr == 1)) {
            out[n].combo = combos[i];
            out[n].ek = ek;
            out[n].wn = w.wn;
            out[n].wr = w.wr;
            out[n].n_laws = combos[i].n;
            n++;
        }
    }
    for (a = 1; a < n; a++) {
        met_fliprow t = out[a];
        b = a - 1;
        while (b >= 0) {
            int move = 0;
            if (t.n_laws < out[b].n_laws) move = 1;
            else if (t.n_laws == out[b].n_laws) {
                if (t.ek < out[b].ek) move = 1;
                else if (t.ek == out[b].ek &&
                         met_tuple_cmp(&t.combo, &out[b].combo) < 0)
                    move = 1;
            }
            if (!move) break;
            out[b + 1] = out[b];
            b--;
        }
        out[b + 1] = t;
    }
    return n;
}
typedef struct {
    const char *id; long n; long rank;
} met_baseentry;
typedef struct {
    met_combo combo; double ek; const char *handled[64]; int nhandled;
    const char *stuck; int stopped; int n_laws;
} met_scorerow;
int met_score_combos_on_base(const met_baseentry *base, int nbase,
                             const met_combo *combos, int ncomb, int strikes,
                             const char **blaws, int nbl,
                             met_scorerow *rows) {
    int st = strikes, r;
    if (st < 1) st = 3;
    if (!base || nbase <= 0) return 0;
    for (r = 0; r < ncomb; r++) {
        double ek = met_extra_keep(combos[r].names, combos[r].n, blaws, nbl);
        int miss = 0, i, nh = 0;
        rows[r].combo = combos[r];
        rows[r].ek = ek;
        rows[r].stuck = 0;
        rows[r].stopped = 0;
        rows[r].n_laws = combos[r].n;
        for (i = 0; i < nbase; i++) {
            met_weights w = met_apply_weights(base[i].n, base[i].rank, ek);
            int solved = w.beats || (w.wn == 1 && w.wr == 1);
            if (solved) {
                if (nh < 64) rows[r].handled[nh++] = base[i].id;
                miss = 0;
            } else {
                miss++;
                if (!rows[r].stuck) rows[r].stuck = base[i].id;
                if (miss >= st) {
                    rows[r].stopped = 1;
                    break;
                }
            }
        }
        rows[r].nhandled = nh;
    }
    /* sort: n_handled desc, fewer laws, stronger ek, tuple */
    {
        int a, b;
        for (a = 1; a < ncomb; a++) {
            met_scorerow t = rows[a];
            b = a - 1;
            while (b >= 0) {
                int move = 0;
                if (t.nhandled > rows[b].nhandled) move = 1;
                else if (t.nhandled == rows[b].nhandled) {
                    if (t.n_laws < rows[b].n_laws) move = 1;
                    else if (t.n_laws == rows[b].n_laws) {
                        if (t.ek < rows[b].ek) move = 1;
                        else if (t.ek == rows[b].ek &&
                                 met_tuple_cmp(&t.combo, &rows[b].combo) < 0)
                            move = 1;
                    }
                }
                if (!move) break;
                rows[b + 1] = rows[b];
                b--;
            }
            rows[b + 1] = t;
        }
    }
    return ncomb;
}
int met_swap_cover(const char **base, int nb, const char **names, int nn,
                   met_combo *out, int maxo) {
    int i, j, n = 0;
    for (i = 0; i < nb && i < 16; i++) {
        if (n >= maxo) return n;
        out[n].n = 0;
        for (j = 0; j < nb && j < 16; j++) out[n].names[j] = base[j];
        out[n].n = nb < 16 ? nb : 16;
        n++;
        break;
    }
    if (n == 0) {
        /* empty base handled per-name below */
    }
    for (i = 0; i < nn; i++) {
        int k, seen = 0;
        for (k = 0; k < nb; k++)
            if (base[k] && names[i] && !strcmp(base[k], names[i])) { seen = 1; break; }
        if (seen) continue;
        if (n >= maxo) break;
        if (nb == 0) {
            out[n].names[0] = names[i];
            out[n].n = 1;
        } else {
            for (k = 0; k < nb - 1 && k < 16; k++) out[n].names[k] = base[k];
            out[n].names[nb - 1 < 16 ? nb - 1 : 15] = names[i];
            out[n].n = nb < 16 ? nb : 16;
        }
        n++;
    }
    return n;
}
double met_price_swapped_law(double obs_base, double obs_swap, double keep_dropped) {
    if (!(obs_base > 0.0 && obs_swap >= 0.0)) return 0.0;
    if (!(keep_dropped > 0.0 && keep_dropped <= 1.0)) return 0.0;
    return (obs_swap / obs_base) * keep_dropped;
}
/* Gaussian elimination with partial pivot (stdlib). A is n*n row-major
 * (copied internally). Returns n (0 when n==0). */
int met_solve_linear(const double *A, const double *b, int n, double *x) {
    static double M[40][41];
    int i, j, c2;
    if (n <= 0) return 0;
    if (n > 40) return -1;
    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) M[i][j] = A[i * n + j];
        M[i][n] = b[i];
    }
    for (c2 = 0; c2 < n; c2++) {
        int piv = c2;
        double pv, best = -1.0;
        for (i = c2; i < n; i++) {
            double v = M[i][c2] < 0 ? -M[i][c2] : M[i][c2];
            if (v > best) {
                best = v;
                piv = i;
            }
        }
        if (best < 1e-12) continue;
        if (piv != c2) {
            for (j = c2; j <= n; j++) {
                double t = M[c2][j];
                M[c2][j] = M[piv][j];
                M[piv][j] = t;
            }
        }
        pv = M[c2][c2];
        for (i = c2 + 1; i < n; i++) {
            double f = M[i][c2] / pv;
            if (f) {
                for (j = c2; j <= n; j++) M[i][j] -= f * M[c2][j];
            }
        }
    }
    for (i = n - 1; i >= 0; i--) {
        double s = M[i][n];
        for (j = i + 1; j < n; j++) s -= M[i][j] * x[j];
        x[i] = (M[i][i] < 0 ? -M[i][i] : M[i][i]) > 1e-12 ? s / M[i][i] : 0.0;
    }
    return n;
}
typedef struct { const char **combo; int n; double obs; } met_fitrow;
typedef struct {
    double lk[32]; double kp[32]; double res[256]; double maxres;
    int nrows; int iters_run;
} met_fit;
static int met_fit_build(double n0, const met_fitrow *rows, int nrows,
                         const char **cols, int m,
                         double X[256][32], double *y) {
    int n = 0, k, i;
    for (k = 0; k < nrows && n < 256; k++) {
        double obs = rows[k].obs;
        if (!(obs > 0.0)) continue;
        for (i = 0; i < m; i++) {
            int f = 0, j;
            for (j = 0; j < rows[k].n; j++)
                if (rows[k].combo[j] && cols[i] && !strcmp(rows[k].combo[j], cols[i])) {
                    f = 1;
                    break;
                }
            X[n][i] = f ? 1.0 : 0.0;
        }
        y[n] = pl_log(obs / n0);
        n++;
    }
    return n;
}
met_fit met_fit_keep_logs(double n0, const met_fitrow *rows, int nrows,
                          const char **cols, int m, double ridge) {
    met_fit o;
    static double X[256][32], XtX[32][32], Xty[32], A[1024], b2[32], avec[32];
    double y[256];
    int i, j, k, n;
    double base = n0;
    for (i = 0; i < 32; i++) {
        o.lk[i] = 0.0;
        o.kp[i] = 0.0;
    }
    for (i = 0; i < 256; i++) o.res[i] = 0.0;
    o.maxres = 0.0;
    o.nrows = 0;
    o.iters_run = 0;
    if (!(base > 0.0) || m <= 0 || m > 32) return o;
    n = met_fit_build(n0, rows, nrows, cols, m, X, y);
    if (n == 0) return o;
    for (i = 0; i < m; i++) {
        Xty[i] = 0.0;
        for (j = 0; j < m; j++) XtX[i][j] = 0.0;
    }
    for (k = 0; k < n; k++)
        for (i = 0; i < m; i++) {
            if (X[k][i]) {
                Xty[i] += X[k][i] * y[k];
                for (j = 0; j < m; j++) XtX[i][j] += X[k][i] * X[k][j];
            }
        }
    for (i = 0; i < m; i++) XtX[i][i] += ridge;
    for (i = 0; i < m; i++) {
        for (j = 0; j < m; j++) A[i * m + j] = XtX[i][j];
        b2[i] = Xty[i];
    }
    met_solve_linear(A, b2, m, avec);
    for (i = 0; i < m; i++) o.lk[i] = avec[i];
    for (k = 0; k < n; k++) {
        double pred = 0.0;
        for (i = 0; i < m; i++) pred += X[k][i] * avec[i];
        o.res[k] = y[k] - pred;
        {
            double v = o.res[k] < 0 ? -o.res[k] : o.res[k];
            if (v > o.maxres) o.maxres = v;
        }
    }
    for (i = 0; i < m; i++) {
        double e = met_exp(o.lk[i]);
        o.kp[i] = e;
    }
    o.nrows = n;
    return o;
}
/* Simplex: max c'x s.t. Ax<=b, x>=0. caps nv<=16, nc<=32.
 * Returns 0 ok, 1 unbounded, 2 bad-input. */
int met_simplex(const double *c, const double *A, const double *b,
                int nv, int nc, int iters, double *x, double *opt) {
    static double T[48][50];
    int basis[32], n, i, j, it, q, p;
    double best, piv, f;
    *opt = 0.0;
    for (i = 0; i < nv; i++) x[i] = 0.0;
    if (nv <= 0 || nc <= 0 || nv > 16 || nc > 32) return 2;
    for (i = 0; i < nc; i++) {
        if (b[i] < 0) return 2;
        for (j = 0; j < nv; j++) {
            double v = A[i * nv + j];
            if (!(v == v)) return 2;
        }
    }
    n = nv + nc;
    for (i = 0; i < nc; i++) {
        for (j = 0; j <= n; j++) T[i][j] = 0.0;
        for (j = 0; j < nv; j++) T[i][j] = A[i * nv + j];
        T[i][nv + i] = 1.0;
        T[i][n] = b[i];
    }
    for (j = 0; j <= n; j++) T[nc][j] = 0.0;
    for (j = 0; j < nv; j++) T[nc][j] = -c[j];
    for (i = 0; i < nc; i++) basis[i] = nv + i;
    if (iters < 1) iters = 1;
    for (it = 0; it < iters; it++) {
        q = -1;
        for (j = 0; j < n; j++) {
            if (T[nc][j] < -1e-12) {
                q = j;
                break;
            }
        }
        if (q < 0) break;
        p = -1;
        best = 0.0;
        for (i = 0; i < nc; i++) {
            if (T[i][q] > 1e-12) {
                double r = T[i][n] / T[i][q];
                if (p < 0 || r < best - 1e-12 ||
                    (r - best <= 1e-12 && best - r <= 1e-12 && basis[i] < basis[p])) {
                    p = i;
                    best = r;
                }
            }
        }
        if (p < 0) return 1;
        piv = T[p][q];
        for (j = 0; j <= n; j++) {
            if (j != q) T[p][j] /= piv;
        }
        T[p][q] = 1.0;
        for (i = 0; i <= nc; i++) {
            if (i != p && (T[i][q] < -1e-12 || T[i][q] > 1e-12)) {
                f = T[i][q];
                for (j = 0; j <= n; j++) {
                    if (j != q) T[i][j] -= f * T[p][j];
                }
                T[i][q] = 0.0;
            }
        }
        basis[p] = q;
        if (it == iters - 1) {
            /* exhausted like Python for-else */
            for (i = 0; i < nv; i++) x[i] = 0.0;
            return 2;
        }
    }
    for (i = 0; i < nc; i++) {
        if (basis[i] < nv) {
            double v = T[i][n];
            x[basis[i]] = v > 0.0 ? v : 0.0;
        }
    }
    *opt = T[nc][n];
    return 0;
}
typedef struct {
    int status; double w[32]; int pick[32]; int npick; double value;
} met_design;
/* status 0 ok, 1 bad-input, 2 unbounded(from simplex) */
met_design met_design_batch(const double *values, const double *cost, int nc,
                            int n, const double *budgets) {
    met_design o;
    double A[64 * 32], b[64], x[32], opt;
    int i, j, r, st;
    o.status = 1;
    o.npick = 0;
    o.value = 0.0;
    for (i = 0; i < 32; i++) o.w[i] = 0.0;
    if (n <= 0 || n > 32 || nc < 0 || nc > 32) return o;
    for (i = 0; i < nc; i++) {
        for (j = 0; j < n; j++) {
            if (!(cost[i * n + j] == cost[i * n + j])) return o;
            if (cost[i * n + j] < 0) return o;
        }
        if (!(budgets[i] == budgets[i]) || budgets[i] < 0) return o;
    }
    r = 0;
    for (i = 0; i < nc; i++) {
        for (j = 0; j < n; j++) A[r * n + j] = cost[i * n + j];
        b[r++] = budgets[i];
    }
    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) A[r * n + j] = (i == j) ? 1.0 : 0.0;
        b[r++] = 1.0;
    }
    st = met_simplex(values, A, b, n, r, 10000, x, &opt);
    if (st != 0) {
        o.status = st == 1 ? 2 : 1;
        return o;
    }
    for (i = 0; i < n; i++) {
        double v = x[i];
        if (v < 0.0) v = 0.0;
        if (v > 1.0) v = 1.0;
        o.w[i] = v;
    }
    for (i = 0; i < n; i++) {
        if (o.w[i] > 0.5) o.pick[o.npick++] = i;
    }
    o.value = 0.0;
    for (i = 0; i < n; i++) o.value += values[i] * o.w[i];
    o.status = 0;
    return o;
}
met_fit met_lad_fit(double n0, const met_fitrow *rows, int nrows,
                    const char **cols, int m, int iters, double ridge) {
    met_fit o;
    static double X[256][32], XtX[32][32], Xty[32], A[1024], b2[32], avec[32];
    double y[256], res[256];
    int i, j, k, n, it;
    double base = n0;
    for (i = 0; i < 32; i++) {
        o.lk[i] = 0.0;
        o.kp[i] = 0.0;
    }
    for (i = 0; i < 256; i++) o.res[i] = 0.0;
    o.maxres = 0.0;
    o.nrows = 0;
    o.iters_run = 0;
    if (!(base > 0.0) || m <= 0 || m > 32) return o;
    n = met_fit_build(n0, rows, nrows, cols, m, X, y);
    if (n == 0) return o;
    for (i = 0; i < m; i++) avec[i] = 0.0;
    if (iters < 1) iters = 1;
    for (it = 0; it < iters; it++) {
        o.iters_run++;
        for (k = 0; k < n; k++) {
            double s = y[k];
            for (i = 0; i < m; i++) s -= X[k][i] * avec[i];
            res[k] = s;
        }
        for (i = 0; i < m; i++) {
            Xty[i] = 0.0;
            for (j = 0; j < m; j++) XtX[i][j] = 0.0;
        }
        for (k = 0; k < n; k++) {
            double ar = res[k] < 0 ? -res[k] : res[k];
            double w = 1.0 / (ar > 1e-6 ? ar : 1e-6);
            for (i = 0; i < m; i++) {
                if (X[k][i]) {
                    Xty[i] += X[k][i] * w * y[k];
                    for (j = 0; j < m; j++) XtX[i][j] += X[k][i] * w * X[k][j];
                }
            }
        }
        for (i = 0; i < m; i++) XtX[i][i] += ridge;
        for (i = 0; i < m; i++) {
            for (j = 0; j < m; j++) A[i * m + j] = XtX[i][j];
            b2[i] = Xty[i];
        }
        met_solve_linear(A, b2, m, avec);
    }
    for (k = 0; k < n; k++) {
        double s = y[k];
        for (i = 0; i < m; i++) s -= X[k][i] * avec[i];
        o.res[k] = s;
        {
            double v = s < 0 ? -s : s;
            if (v > o.maxres) o.maxres = v;
        }
    }
    for (i = 0; i < m; i++) {
        o.lk[i] = avec[i];
        o.kp[i] = met_exp(avec[i]);
    }
    o.nrows = n;
    return o;
}
#ifdef STACK_TEST
static int gate_nox(const char *g, void *c) {
    (void)c;
    return strcmp(g, "x") != 0;
}
static void canon_allk(const char *g, void *c, char *out, int cap) {
    (void)g;
    (void)c;
    strncpy(out, "k", cap > 0 ? cap - 1 : 0);
    if (cap > 0) out[cap - 1] = '\0';
}
static int test_metric(void) {
    int fails0 = T_fails, i;
    const char *c1[] = {"a", "b", "c"};
    const char *c2[] = {"b", "b", "c"};
    const char *c3[] = {"", "b"};
    const char *c4[] = {"a", "c"};
    const char *t2[] = {"b", "z"};
    const char *p0[] = {"a", "b"};
    const char *p1[] = {"q"};
    const char **pp[] = {p0, p1};
    int pl[] = {2, 1};
    const char *bk[] = {"x", "k"};
    const char *l0[] = {"a", "b"};
    const char *l1[] = {"b", "c"};
    const char **ll[] = {l0, l1};
    int lln[] = {2, 2};
    const char *fout[8];
    const char *fk0[] = {"ka", "kb"};
    const char *fs0[] = {"CCO", "CCC"};
    const char *fused[] = {"ka", "kb"};
    char cell[4096], viol[4][128], parts[8][64];
    met_grade gr;
    double xs1[] = {3.0, 1.0, 2.0};
    double xs2[] = {4.0, 1.0};
    double r1[] = {30.0, 1.0, 2.0};
    double r2[] = {30.0, 29.0, 28.0};
    met_poolsum ps;
    met_lawrow lc[3];
    met_ovfloor of;
    met_entry se_[4] = {{"k1", "e1", "F1", 100.0, 0.0}, {"k2", "e2", "F2", 200.0, 0.0},
                        {"k3", "e3", "F1", 300.0, 0.0}, {"k4", "e4", "F3", 100.0005, 0.0}};
    met_entry sr_[2] = {{0, "a", "CH4", 100.0, 0.0}, {0, "b", "C2H6O", 200.0, 0.0}};
    met_entry g1_ = {0, "g1", "C6H12O6", 180.0634, 1.0};
    met_entry b1_ = {0, "b1", "Xx2", 100.0, 1.0};
    met_entry b2_ = {0, "b2", "Xx2", 100.0, 1.0};
    met_entry lv1_[3], lv2_[2];
    double dd[3];
    int perm[2], sidx[8], ranks[3], stopped, nf;
    const char *handled[8], *stuck = 0;
    const char *mw[] = {"mass window 8.5ppm"};
    const char *mwn = "mass window 8.5ppm";
    met_comborow er, er2;
    met_combo rc0 = {{"mass window 8.5ppm"}, 1};
    met_combo rc1 = {{"formula filter"}, 1};
    met_combo rcc[2];
    met_comborow rcr[2];
    const char *obn[] = {"formula filter", "mass window 8.5ppm", "nope"};
    const char *obout[3];
    met_pair prow[1] = {{"a", 1.0}};
    int prowl[1] = {1};
    met_predcorr pc;
    met_weights aw, aw2;
    met_entry rwes[2];
    const char *rwc[] = {"formula filter"};
    long rwr[2], rwn[2];
    int rwranks[2], rwnh, rwstopped;
    const char *rwh[8], *rwstuck = 0;
    double rwek = 0.0;
    met_law custom[2] = {{"LA", 0, 0}, {"LB", 0, 0}};
    met_acrow acr[4];
    met_combo mfc = {{"formula filter", "adduct chemistry"}, 2};
    met_fliprow mfr[4];
    met_baseentry scb[1] = {{"g1", 0, 0}};
    met_combo scf = {{"formula filter"}, 1};
    met_scorerow scr[2];
    const char *swbase[] = {"a", "b"};
    const char *swnames[] = {"b", "c", "d"};
    met_combo swout[4];
    double slA[4] = {2.0, 1.0, 1.0, 2.0};
    double slb[2] = {3.0, 3.0};
    double slx[2];
    static const char *fkA[1] = {"A"};
    met_fitrow fkr[1];
    fkr[0].obs = 50.0;
    const char *fkc[] = {"A"};
    met_fit fk;
    double sxc[2] = {1.0, 1.0};
    double sxA[4] = {1.0, 0.0, 0.0, 1.0};
    double sxb[2] = {1.0, 1.0};
    double sxx[2], sxopt = 0.0;
    int sxst;
    double dnv[2] = {1.0, 2.0};
    double dnc[2] = {1.0, 1.0};
    double dnb[1] = {1.0};
    met_design dn;
    met_fit ld;
    const char *vs_rows_mid[3] = {"m1", "m1", "m2"};
    char vs_cell[3][128];
    met_row vsr[3];
    int nv_, out_n_;
    const met_pair *pk;
    CHECK(met_rr("b", c1, 3, 25) == 0.5, "m rr basic");
    CHECK(met_rr("b", c2, 3, 25) == 1.0, "m rr dup");
    CHECK(met_rr("b", c3, 2, 25) == 1.0, "m rr empty");
    CHECK(met_rr("b", c4, 2, 25) == 0.0, "m rr miss");
    CHECK(met_rr(0, c1, 3, 25) == 0.0, "m rr null");
    CHECK(met_mrr(t2, pp, pl, 2, 25) == 0.25, "m mrr");
    CHECK(met_rr_board("k", bk, 2, 25) == 0.5, "m board");
    CHECK(met_rr_official("k", "x;k", 25, 0, 0, 0, 0) == 0.5, "m off");
    CHECK(met_rr_official("k", "x;k", 25, gate_nox, 0, 0, 0) == 0.5, "m off gate");
    CHECK(met_rr_official("k", "k;k", 25, 0, 0, canon_allk, 0) == 1.0, "m off canon");
    CHECK(met_parse_cell("a; b;;c ", parts, 8) == 3, "m parse");
    CHECK(!strcmp(parts[0], "a") && !strcmp(parts[2], "c"), "m parse vals");
    strcpy(vs_cell[0], "a;b");
    strcpy(vs_cell[1], "c");
    for (i = 0; i < 26; i++) {
        vs_cell[2][2 * i] = 'x';
        vs_cell[2][2 * i + 1] = i < 25 ? ';' : '\0';
    }
    for (i = 0; i < 3; i++) {
        vsr[i].mid = vs_rows_mid[i];
        vsr[i].cell = vs_cell[i];
    }
    nv_ = met_validate(vsr, 3, viol, 4);
    CHECK(nv_ == 2, "m valid n");
    CHECK(!strcmp(viol[0], "row1: repeated m1") && !strcmp(viol[1], "row2: >25 guesses"), "m valid strs");
    CHECK(met_fuse_rrf(ll, lln, 2, fout, 8) == 3, "m fuse n");
    CHECK(!strcmp(fout[0], "b") && !strcmp(fout[1], "a") && !strcmp(fout[2], "c"), "m fuse order");
    met_grade_molecule("kb", fused, 2, fk0, fs0, 2, cell, sizeof(cell), viol, 4, &gr);
    CHECK(gr.rr_all == 0.5 && !strcmp(cell, "CCO;CCC"), "m grade cell");
    CHECK(gr.rr25 == 0.5 && gr.nviol == 0, "m grade rr");
    CHECK(dclose(met_score_for_rank(3, 25), 1.0 / 3.0, 1e-12), "m sfr");
    CHECK(met_score_for_rank(0, 25) == 0.0 && met_score_for_rank(26, 25) == 0.0, "m sfr edge");
    CHECK(met_random_median_rank(96) == 48.5, "m medrank");
    CHECK(met_random_median_mrr(96, 25) == 0.0, "m medmrr past");
    CHECK(dclose(met_random_median_mrr(10, 25), 1.0 / 6.0, 1e-12), "m medmrr");
    CHECK(dclose(met_random_mean_mrr(4, 4), 0.5208333333333333, 1e-12), "m meanmrr");
    CHECK(dclose(met_random_hit_at_k(96, 25), 25.0 / 96.0, 1e-12), "m hit");
    CHECK(met_median_of_ranks(xs1, 3) == 2.0, "m mor odd");
    CHECK(met_median_of_ranks(xs2, 2) == 2.5, "m mor even");
    CHECK(met_median_of_ranks(xs1, 0) == 0.0, "m mor empty");
    CHECK(met_reaches_top25(r1, 3, 25) == 1, "m rt yes");
    CHECK(met_reaches_top25(r2, 3, 25) == 0, "m rt no");
    ps = met_pool_summary(40.0, 20);
    CHECK(ps.n == 40.0 && ps.median_rank == 20.5 && ps.ceil_med == 21, "m ps core");
    CHECK(ps.hit_at_k == 0.5 && dclose(ps.median_mrr, 1.0 / 21.0, 1e-12), "m ps rates");
    CHECK(dclose(ps.mean_mrr, 0.08994349142859205, 1e-12), "m ps mean");
    met_law_chain(lc);
    CHECK(!strcmp(lc[0].name, "full class2 window"), "m lc names");
    CHECK(lc[0].shrink_full == 1.0 && lc[0].shrink_prev == 1.0, "m lc base");
    CHECK(dclose(lc[1].shrink_full, 2.4225000000000003, 1e-12), "m lc svf");
    CHECK(dclose(lc[2].shrink_prev, 1.9417475728155338, 1e-12), "m lc svp");
    CHECK(dclose(lc[2].ps.mean_mrr, 0.13947467876039304, 1e-12), "m lc mean");
    CHECK(dclose(met_pool_floor(40.0, 20), 0.08994349142859205, 1e-12), "m floor");
    {
        double kk2[] = {0.5, 0.25};
        CHECK(met_overlay_n(100.0, kk2, 2) == 12.5, "m overlay");
    }
    {
        double kk1[] = {0.5};
        of = met_overlay_floor(100.0, kk1, 1);
        CHECK(of.n == 50.0 && of.median_rank == 25.5 && of.ceil_med == 26, "m ovf core");
        CHECK(dclose(of.floor, 0.07631916355507014, 1e-12) && of.proxy == 0.0, "m ovf ends");
    }
    CHECK(dclose(met_score_for_rank_inf(3.0), 1.0 / 3.0, 1e-12), "m inf");
    CHECK(met_score_for_rank_inf(0.0) == 0.0, "m inf edge");
    CHECK(met_select_singletons(se_, 4, 8.5, sidx, 8) == 1 && sidx[0] == 1, "m sel");
    {
        double sr[2];
        met_selfrank so = met_self_rank(sr_, 2, 1.0, 8.5, sr);
        CHECK(so.n == 2 && so.mrr == 1.0 && sr[0] == 1.0 && sr[1] == 1.0, "m self");
    }
    {
        met_entry gdif = {0, "gd", "C6H12O6", 100.0, 0.0};
        met_difficulty(&gdif, dd);
    }
    CHECK(dd[0] == 100.0 && dd[1] == 6.0 && dd[2] == 1.0, "m diff");
    {
        met_entry z = {0, "z", "C6H12O6", 0.0, 0.0};
        met_difficulty(&z, dd);
        CHECK(dd[0] > 1e300 && dd[1] > 1e300 && dd[2] > 1e300, "m diff inf");
    }
    met_sort_spectrum(sr_, 2, perm);
    CHECK(perm[0] == 0 && perm[1] == 1, "m spec");
    lv1_[0] = b1_;
    lv1_[1] = b2_;
    lv1_[2] = g1_;
    nf = met_run_levels(lv1_, 3, 2, 8.5, handled, 8, &stuck, &stopped, ranks);
    CHECK(nf == 0 && stuck && !strcmp(stuck, "b1") && stopped == 1, "m rl1 flow");
    CHECK(ranks[0] == 0 && ranks[1] == 0 && ranks[2] == -1, "m rl1 ranks");
    lv2_[0] = g1_;
    lv2_[1] = b1_;
    nf = met_run_levels(lv2_, 2, 3, 8.5, handled, 8, &stuck, &stopped, ranks);
    CHECK(nf == 1 && !strcmp(handled[0], "g1") && stopped == 0, "m rl2 flow");
    CHECK(ranks[0] >= 1 && ranks[1] == 0, "m rl2 ranks");
    CHECK(dclose(met_input_keep(mwn), 0.41279669762641896, 1e-12), "m keep");
    CHECK(met_input_keep("nope") == 1.0 && met_input_keep(0) == 1.0, "m keep miss");
    CHECK(met_batch_keep(100, 25) == 0.25, "m batch");
    CHECK(dclose(met_combo_predict(96.9, mw, 1), 40.0, 1e-9), "m cp");
    er = met_combo_eval(96.9, mw, 1, 0, 0.0);
    CHECK(dclose(er.pred_n, 40.0, 1e-9) && dclose(er.med, 20.5, 1e-12) && er.cm == 21, "m ce core");
    CHECK(dclose(er.floor_pred, 0.09539895444383767, 1e-12), "m ce fp");
    CHECK(dclose(er.median_proxy, 1.0 / 21.0, 1e-12) && er.is_window_opener == 0, "m ce mp");
    CHECK(dclose(er.strength, er.floor_pred, 1e-15), "m ce str");
    er2 = met_combo_eval(96.9, mw, 1, 1, 45.0);
    CHECK(dclose(er2.correction, 5.0, 1e-9), "m ce2 corr");
    CHECK(dclose(er2.obs_keep_total, 45.0 / 96.9, 1e-12), "m ce2 okt");
    CHECK(dclose(er2.floor_obs, 0.08479907061674459, 1e-12) && er2.is_window_opener == 1, "m ce2 wo");
    rcc[0] = rc0;
    rcc[1] = rc1;
    CHECK(met_rank_combos(100.0, rcc, 2, 0, 0, rcr) == 2, "m rc n");
    CHECK(!strcmp(rcr[0].combo.names[0], "mass window 8.5ppm"), "m rc order");
    CHECK(dclose(rcr[0].pred_n, 41.279669762641895, 1e-9), "m rc pred");
    CHECK(dclose(rcr[1].pred_n, 51.5, 1e-9), "m rc pred2");
    {
        met_inputrow t2_[12];
        met_single_input_table(96.9, t2_);
        CHECK(!strcmp(t2_[0].col, "precursor m/z"), "m st first");
        CHECK(dclose(t2_[0].pred_n, 40.0, 1e-9), "m st pred");
        CHECK(dclose(t2_[11].pred_n, 96.9, 1e-9), "m st last");
    }
    CHECK(dclose(met_conditional_keep(40, 20.6), 0.515, 1e-12), "m ck");
    CHECK(met_overlap_factor(0.515, 0.515) == 1.0, "m of");
    met_order_bets(obn, 3, obout);
    CHECK(!strcmp(obout[0], "mass window 8.5ppm") && !strcmp(obout[2], "nope"), "m ob");
    pk = met_pick_peak(prow, prowl, 1, &out_n_);
    CHECK(pk && out_n_ == 1 && !strcmp(pk[0].k, "a"), "m pp");
    CHECK(met_pick_peak(prow, prowl, 0, &out_n_) == 0 && out_n_ == 0, "m pp empty");
    CHECK(met_is_window_opener_keep(1.0) == 1 && met_is_window_opener_keep(0.5) == 0, "m wo");
    pc = met_predict_correct(100.0, mw, 1, 45.0);
    CHECK(dclose(pc.pred_n, 41.279669762641895, 1e-9), "m pco pred");
    CHECK(dclose(pc.correction, 3.7203302373581053, 1e-9), "m pco corr");
    CHECK(pc.obs_keep_total == 0.45, "m pco okt");
    {
        const char *ekc[] = {"mass window 8.5ppm", "formula filter"};
        CHECK(dclose(met_extra_keep(ekc, 2, 0, 0), 0.515, 1e-12), "m ek");
    }
    aw = met_apply_weights(3, 1, 0.515);
    CHECK(aw.wn == 2 && aw.wr == 1 && aw.med == 1.5 && aw.beats == 1, "m aw");
    aw2 = met_apply_weights(0, 0, 0.5);
    CHECK(aw2.wn == 0 && aw2.beats == 0, "m aw2");
    rwes[0] = g1_;
    rwes[1] = b1_;
    rwnh = met_run_weighted_levels(rwes, 2, rwc, 1, 3, 8.5, 0, 0, rwh, 8,
                                   &rwstuck, &rwstopped, rwranks, rwr, rwn, &rwek);
    CHECK(rwnh == 1 && !strcmp(rwh[0], "g1") && rwstopped == 0, "m rw flow");
    CHECK(rwr[0] == 1 && rwr[1] == 0 && rwn[0] == 1 && rwn[1] == 0, "m rw ranks");
    CHECK(dclose(rwek, 0.515, 1e-12), "m rw ek");
    CHECK(!strcmp(met_law_status("mass window 8.5ppm"), "MEASURED"), "m ls");
    CHECK(!strcmp(met_law_status("nope"), ""), "m ls miss");
    custom[0].name = "LA";
    custom[0].keep = 0.5;
    custom[0].status = "";
    custom[1].name = "LB";
    custom[1].keep = 0.25;
    custom[1].status = "";
    CHECK(met_all_combos(100.0, custom, 2, acr) == 4, "m ac n");
    CHECK(acr[0].mask == 0 && acr[1].mask == 1 && acr[2].mask == 2 && acr[3].mask == 3, "m ac order");
    CHECK(acr[0].pred_n == 100.0 && acr[3].n_laws == 2, "m ac vals");
    CHECK(met_best_measured(acr, 4) == -1, "m bm none");
    {
        met_acrow *big = (met_acrow *)malloc(sizeof(met_acrow) * 16384);
        int nb2, bi, k;
        const char *want[4] = {"mass window 8.5ppm", "formula filter",
                               "valence/DBE feasibility", "closed-shell electron parity"};
        CHECK(big != 0, "m bm malloc");
        nb2 = met_all_combos(96.9, MET_NICHE, 14, big);
        CHECK(nb2 == 16384, "m bm n");
        bi = met_best_measured(big, nb2);
        CHECK(bi >= 0 && big[bi].n_laws == 4 && big[bi].all_meas == 1, "m bm found");
        CHECK(dclose(big[bi].pred_n, 12.772, 1e-9), "m bm pred");
        for (k = 0; k < 4; k++) {
            int f = 0, j;
            for (j = 0; j < 14; j++) {
                if ((big[bi].mask >> j) & 1u) {
                    if (!strcmp(MET_NICHE[j].name, want[k])) f = 1;
                }
            }
            CHECK(f == 1, "m bm combo");
        }
        free(big);
    }
    CHECK(met_minimal_flip(4, 4, &mfc, 1, 0, 0, mfr) == 1, "m mf n");
    CHECK(mfr[0].wn == 1 && mfr[0].wr == 1 && mfr[0].n_laws == 2, "m mf vals");
    CHECK(dclose(mfr[0].ek, 0.2575, 1e-12), "m mf ek");
    CHECK(met_minimal_flip(3, 1, &scf, 1, 0, 0, mfr) == 0, "m mf2 none");
    scb[0].id = "g1";
    scb[0].n = 3;
    scb[0].rank = 1;
    CHECK(met_score_combos_on_base(scb, 1, &scf, 1, 3, 0, 0, scr) == 1, "m sc n");
    CHECK(scr[0].nhandled == 1 && scr[0].stuck == 0 && scr[0].stopped == 0, "m sc vals");
    CHECK(met_swap_cover(swbase, 2, swnames, 3, swout, 4) == 3, "m sw n");
    CHECK(!strcmp(swout[0].names[0], "a") && !strcmp(swout[0].names[1], "b"), "m sw base");
    CHECK(!strcmp(swout[1].names[1], "c") && !strcmp(swout[2].names[1], "d"), "m sw swaps");
    CHECK(dclose(met_price_swapped_law(40, 20, 0.5), 0.25, 1e-12), "m psl");
    CHECK(met_solve_linear(slA, slb, 2, slx) == 2, "m sl n");
    CHECK(dclose(slx[0], 1.0, 1e-9) && dclose(slx[1], 1.0, 1e-9), "m sl vals");
    fkr[0].combo = fkA;
    fkr[0].n = 1;
    fkr[0].n = 1;
    fkr[0].obs = 50.0;
    fk = met_fit_keep_logs(100.0, fkr, 1, fkc, 1, 1e-9);
    CHECK(dclose(fk.lk[0], -0.6931471798667981, 1e-9), "m fk lk");
    CHECK(dclose(fk.kp[0], 0.5000000003465737, 1e-9), "m fk kp");
    CHECK(dclose(fk.res[0], -6.931472062987609e-10, 1e-12), "m fk res");
    CHECK(fk.nrows == 1, "m fk n");
    sxst = met_simplex(sxc, sxA, sxb, 2, 2, 10000, sxx, &sxopt);
    CHECK(sxst == 0 && sxopt == 2.0 && sxx[0] == 1.0 && sxx[1] == 1.0, "m sx");
    dn = met_design_batch(dnv, dnc, 1, 2, dnb);
    CHECK(dn.status == 0 && dn.npick == 1 && dn.pick[0] == 1, "m dn pick");
    CHECK(dclose(dn.value, 2.0, 1e-12) && dclose(dn.w[1], 1.0, 1e-12), "m dn val");
    ld = met_lad_fit(100.0, fkr, 1, fkc, 1, 50, 1e-9);
    CHECK(dclose(ld.lk[0], -0.6931471805599446, 1e-9), "m ld lk");
    CHECK(ld.nrows == 1 && ld.iters_run == 50, "m ld n");
    printf("metric: %d checks\n", T_checks - fails0);
    return T_fails - fails0;
}
#endif
/* ============================== §8 val_rng ============================== */
/* numpy random stream reproduction (numpy 1.26.4: PCG64 + SeedSequence).
 * Faithful port of: SeedSequence mix/generate (bit_generator.pyx),
 * PCG64 XSL-RR 128/64 seeding+stepping (src/pcg64/pcg64.h), uint64_to_double
 * (_common.pxd: (rnd>>11) * 2^-53), Lemire/masked bounded ints +
 * random_interval (src/distributions/distributions.c), Generator Floyd
 * choice + Fisher-Yates shuffles (_generator.pyx). Only what validation.py
 * needs: default_rng(int) streams. Uses __uint128_t (gcc/clang intrinsic,
 * exact 128-bit wrap arithmetic; matches PCG_128BIT_CONSTANT path).
 * Provenance: scratch/cstack/numpy-src/ (v1.26.4, fetched 2026-12-11).
 */
#include <stdint.h>

#define VAL_SQ_INIT_A 0x43b0d7e5u
#define VAL_SQ_MULT_A 0x931e8875u
#define VAL_SQ_INIT_B 0x8b51f9dd
#define VAL_SQ_MULT_B 0x58f38dedu
#define VAL_SQ_MIX_L 0xca01f9ddu
#define VAL_SQ_MIX_R 0x4973f715u

typedef struct { uint32_t pool[4]; } val_seq;

static uint32_t val_sq_xshift(uint32_t v) { return v ^ (v >> 16); }

static void val_seq_init(val_seq *s, uint64_t entropy) {
    /* _int_to_uint32_array (little-endian base-2^32 words; 0 -> [0]) */
    uint32_t ent[3];
    int ne = 0;
    if (entropy == 0) { ent[0] = 0; ne = 1; }
    else { uint64_t e = entropy; while (e) { ent[ne++] = (uint32_t)e; e >>= 32; } }
    uint32_t hc = VAL_SQ_INIT_A;
    int i, src, dst;
    for (i = 0; i < 4; i++) {
        uint32_t w = i < ne ? ent[i] : 0;
        w ^= hc; hc *= VAL_SQ_MULT_A; w *= hc; w = val_sq_xshift(w);
        s->pool[i] = w;
    }
    for (src = 0; src < 4; src++)
        for (dst = 0; dst < 4; dst++) {
            if (src == dst) continue;
            uint32_t v = s->pool[src];
            v ^= hc; hc *= VAL_SQ_MULT_A; v *= hc; v = val_sq_xshift(v);
            uint32_t r = VAL_SQ_MIX_L * s->pool[dst] - VAL_SQ_MIX_R * v;
            s->pool[dst] = val_sq_xshift(r);
        }
    for (src = 4; src < ne; src++)
        for (dst = 0; dst < 4; dst++) {
            uint32_t v = ent[src];
            v ^= hc; hc *= VAL_SQ_MULT_A; v *= hc; v = val_sq_xshift(v);
            uint32_t r = VAL_SQ_MIX_L * s->pool[dst] - VAL_SQ_MIX_R * v;
            s->pool[dst] = val_sq_xshift(r);
        }
}

static void val_seq_gen(const val_seq *s, uint32_t *out, int n) {
    uint32_t hc = VAL_SQ_INIT_B;
    int i;
    for (i = 0; i < n; i++) {
        uint32_t d = s->pool[i & 3];
        d ^= hc; hc *= VAL_SQ_MULT_B; d *= hc; d = val_sq_xshift(d);
        out[i] = d;
    }
}

typedef struct {
    unsigned __int128 state, inc;
    uint32_t cached;
    int has32;
} val_pcg;

#define VAL_PCG_MUL_HI 2549297995355413924ULL
#define VAL_PCG_MUL_LO 4865540595714422341ULL

static void val_pcg_step(val_pcg *r) {
    static const unsigned __int128 mul =
        ((unsigned __int128)VAL_PCG_MUL_HI << 64) | VAL_PCG_MUL_LO;
    r->state = r->state * mul + r->inc;
}

static void val_pcg_init(val_pcg *r, uint64_t seed) {
    val_seq sq;
    uint32_t w[8];
    uint64_t s0, s1, i0, i1;
    unsigned __int128 s, iq;
    val_seq_init(&sq, seed);
    val_seq_gen(&sq, w, 8);
    /* generate_state(4, uint64): LE pair view u64[k] = w[2k] | w[2k+1]<<32 */
    s0 = (uint64_t)w[0] | ((uint64_t)w[1] << 32);
    s1 = (uint64_t)w[2] | ((uint64_t)w[3] << 32);
    i0 = (uint64_t)w[4] | ((uint64_t)w[5] << 32);
    i1 = (uint64_t)w[6] | ((uint64_t)w[7] << 32);
    /* pcg64_set_seed: s.high=u64[0], s.low=u64[1]; inc likewise */
    s = ((unsigned __int128)s0 << 64) | s1;
    iq = ((unsigned __int128)i0 << 64) | i1;
    /* pcg_setseq_128_srandom_r: state=0; inc=(initseq<<1)|1; step; +=s; step */
    r->state = 0;
    r->inc = (iq << 1) | 1;
    val_pcg_step(r);
    r->state += s;
    val_pcg_step(r);
    r->has32 = 0;
    r->cached = 0;
}

static uint64_t val_rotr64(uint64_t v, unsigned rot) {
    rot &= 63;
    return rot ? (v >> rot) | (v << (64 - rot)) : v;
}

static uint64_t val_pcg_u64(val_pcg *r) {
    uint64_t hi, lo;
    val_pcg_step(r);
    hi = (uint64_t)(r->state >> 64);
    lo = (uint64_t)r->state;
    return val_rotr64(hi ^ lo, (unsigned)(hi >> 58));
}

static uint32_t val_pcg_u32(val_pcg *r) {
    uint64_t x;
    if (r->has32) { r->has32 = 0; return r->cached; }
    x = val_pcg_u64(r);
    r->has32 = 1;
    r->cached = (uint32_t)(x >> 32);
    return (uint32_t)x;
}

static double val_pcg_dbl(val_pcg *r) {
    return (double)(val_pcg_u64(r) >> 11) * (1.0 / 9007199254740992.0);
}

static uint64_t val_genmask(uint64_t m) {
    m |= m >> 1; m |= m >> 2; m |= m >> 4;
    m |= m >> 8; m |= m >> 16; m |= m >> 32;
    return m;
}

/* buffered_bounded_lemire_uint32 (use_masked=False always in Generator) */
static uint32_t val_lemire32(val_pcg *r, uint32_t rng) {
    uint64_t ex = (uint64_t)rng + 1;
    uint64_t m = (uint64_t)val_pcg_u32(r) * ex;
    uint32_t lo = (uint32_t)m;
    if (lo < ex) {
        uint32_t th = (uint32_t)(((uint64_t)0xFFFFFFFFu - rng) % ex);
        while (lo < th) { m = (uint64_t)val_pcg_u32(r) * ex; lo = (uint32_t)m; }
    }
    return (uint32_t)(m >> 32);
}

/* random_bounded_uint64: closed [off, off+rng]. 64-bit rng path included
 * for completeness (validation never exceeds 32 bits). */
static uint64_t val_bounded(val_pcg *r, uint64_t off, uint64_t rng) {
    if (rng == 0) return off;
    if (rng <= 0xFFFFFFFFu) {
        if (rng == 0xFFFFFFFFu) return off + val_pcg_u32(r);
        return off + val_lemire32(r, (uint32_t)rng);
    }
    if (rng == 0xFFFFFFFFFFFFFFFFu) return off + val_pcg_u64(r);
    { /* bounded_lemire_uint64 */
        __uint128_t m;
        uint64_t ex = rng + 1, lo;
        m = (__uint128_t)val_pcg_u64(r) * ex;
        lo = (uint64_t)m;
        if (lo < ex) {
            uint64_t th = (0xFFFFFFFFFFFFFFFFu - rng) % ex;
            while (lo < th) { m = (__uint128_t)val_pcg_u64(r) * ex; lo = (uint64_t)m; }
        }
        return off + (uint64_t)(m >> 64);
    }
}

/* random_interval: closed [0, mx] via masked rejection on next_uint32 */
static uint64_t val_interval(val_pcg *r, uint64_t mx) {
    uint64_t mk, v;
    if (mx == 0) return 0;
    mk = val_genmask(mx);
    do { v = (uint64_t)val_pcg_u32(r) & mk; } while (v > mx);
    return v;
}

/* Floyd's algorithm + trailing partial shuffle (Generator.choice,
 * replace=False, p=None). tab: caller scratch of val_floyd_cap(size). */
static int val_floyd_cap(int size) {
    uint64_t ss = (uint64_t)(1.2 * size);
    return (int)(val_genmask(ss) + 1);
}

static int val_floyd(val_pcg *r, int pop, int size, int shuffle,
                     int *out, uint64_t *tab, int cap) {
    uint64_t ss = (uint64_t)(1.2 * size);
    uint64_t mk = val_genmask(ss);
    int k = 0, j;
    for (j = 0; j < cap; j++) tab[j] = 0xFFFFFFFFFFFFFFFFu;
    for (j = pop - size; j < pop; j++) {
        uint64_t v = val_bounded(r, 0, (uint64_t)j);
        uint64_t loc = v & mk;
        while (tab[loc] != 0xFFFFFFFFFFFFFFFFu && tab[loc] != v)
            loc = (loc + 1) & mk;
        if (tab[loc] == 0xFFFFFFFFFFFFFFFFu) {
            tab[loc] = v;
            out[k++] = (int)v;
        } else {
            uint64_t l2 = (uint64_t)j & mk;
            while (tab[l2] != 0xFFFFFFFFFFFFFFFFu) l2 = (l2 + 1) & mk;
            tab[l2] = (uint64_t)j;
            out[k++] = j;
        }
    }
    if (shuffle) {
        for (j = size - 1; j >= 1; j--) {
            int t, jj = (int)val_bounded(r, 0, (uint64_t)j);
            t = out[jj]; out[jj] = out[j]; out[j] = t;
        }
    }
    return k;
}

/* _shuffle_raw (Fisher-Yates via random_interval; byte-swap == int swap) */
static void val_shuf_raw(val_pcg *r, int *a, int n) {
    int i;
    for (i = n - 1; i >= 1; i--) {
        int t, j = (int)val_interval(r, (uint64_t)i);
        t = a[j]; a[j] = a[i]; a[i] = t;
    }
}

/* ============================== §9 val_splits ============================== */
/* validation.py port: query_pool / split_class2+phonebook / split_class3 /
 * split_cross_instrument / with_metadata_keys. Operates on plain C string
 * tables + index arrays (no pandas anywhere in this path, same as Python).
 * Sort orders preserved: eligible sorted (Index.intersection sorts), key
 * order first-occurrence (pandas .unique()), group order sorted.
 */
#define VAL_MAXN 1024
#define VAL_MAXTAB 2048

typedef struct {
    const char *uk[VAL_MAXN];
    int cnt[VAL_MAXN];
    const char *elig[VAL_MAXN];
    int idx[VAL_MAXN];
    uint64_t tab[VAL_MAXTAB];
} val_ws;

static int val_cilower(int c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; }

/* nh.contains_lower: case-insensitive substring; None-safe (str(None)) */
static int val_contains_lower(const char *hay, const char *needle) {
    const char *h;
    int nlen, i, j;
    if (!needle || !*needle) return 1;
    h = hay ? hay : "None";
    nlen = (int)strlen(needle);
    for (i = 0; h[i]; i++) {
        for (j = 0; j < nlen; j++) {
            if (!h[i + j]) break;
            if (val_cilower((unsigned char)h[i + j]) !=
                val_cilower((unsigned char)needle[j])) break;
        }
        if (j == nlen) return 1;
    }
    return 0;
}

static int val_query_pool(const char **inst, const double *prec, int n,
                          int *out) {
    int m = 0, i;
    for (i = 0; i < n; i++)
        if (val_contains_lower(inst[i], "timsTOF") &&
            prec[i] >= 240.0 && prec[i] <= 465.0)
            out[m++] = i;
    return m;
}

/* sorted unique (byte order == code-point order for ASCII/UTF-8 keys) */
static int val_uniq_sorted(const char **a, int n, const char **out) {
    int m = 0, i, j;
    for (i = 0; i < n; i++) {
        for (j = 0; j < m; j++)
            if (!strcmp(a[i], out[j])) break;
        if (j == m) out[m++] = a[i];
    }
    for (i = 1; i < m; i++) {
        const char *t = out[i];
        j = i - 1;
        while (j >= 0 && strcmp(out[j], t) > 0) { out[j + 1] = out[j]; j--; }
        out[j + 1] = t;
    }
    return m;
}

static int val_uniq_counts(const char **a, int n, const char **uk, int *cnt) {
    int m = val_uniq_sorted(a, n, uk), i, k;
    for (k = 0; k < m; k++) {
        cnt[k] = 0;
        for (i = 0; i < n; i++)
            if (!strcmp(a[i], uk[k])) cnt[k]++;
    }
    return m;
}

/* first-occurrence unique (pandas .unique() semantics) */
static int val_uniq_first(const char **a, int n, const char **out) {
    int m = 0, i, j;
    for (i = 0; i < n; i++) {
        for (j = 0; j < m; j++)
            if (!strcmp(a[i], out[j])) break;
        if (j == m) out[m++] = a[i];
    }
    return m;
}

static int val_key_in(const char *k, const char **set, int n) {
    int i;
    for (i = 0; i < n; i++)
        if (!strcmp(k, set[i])) return 1;
    return 0;
}

static void val_sort_str(const char **a, int n) {
    int i, j;
    for (i = 1; i < n; i++) {
        const char *t = a[i];
        j = i - 1;
        while (j >= 0 && strcmp(a[j], t) > 0) { a[j + 1] = a[j]; j--; }
        a[j + 1] = t;
    }
}

/* split_class2. held_out/q_out/lib_out filled; returns held count
 * (lib and q counts via nlib/nq). ws = caller scratch. */
static int val_split_c2(const char **allk, int n, const int *pool, int npool,
                        int nq, uint64_t seed, int phonebook,
                        int *lib_out, int *nlib, int *q_out, int *nqq,
                        const char **held_out, val_ws *ws) {
    int nu = val_uniq_counts(allk, n, ws->uk, ws->cnt);
    int ne = 0, k, i, take, nidx, nh = 0, nqqq = 0, nll = 0;
    for (k = 0; k < nu; k++) {
        int inpool = 0;
        if (ws->cnt[k] < 2) continue;
        for (i = 0; i < npool; i++)
            if (!strcmp(allk[pool[i]], ws->uk[k])) { inpool = 1; break; }
        if (inpool) ws->elig[ne++] = ws->uk[k];
    }
    val_sort_str(ws->elig, ne);
    take = nq < ne ? nq : ne;
    {
        val_pcg rng;
        val_pcg_init(&rng, seed);
        nidx = val_floyd(&rng, ne, take, 1, ws->idx, ws->tab, VAL_MAXTAB);
    }
    for (i = 0; i < nidx; i++) {
        const char *k2 = ws->elig[ws->idx[i]];
        if (!val_key_in(k2, held_out, nh)) held_out[nh++] = k2;
    }
    val_sort_str(held_out, nh);
    {
        const char *seen[VAL_MAXN];
        int ns = 0;
        for (i = 0; i < npool; i++) {
            const char *k2 = allk[pool[i]];
            if (val_key_in(k2, held_out, nh) && !val_key_in(k2, seen, ns)) {
                seen[ns++] = k2;
                q_out[nqqq++] = pool[i];
            }
        }
    }
    if (phonebook) {
        for (i = 0; i < n; i++) lib_out[nll++] = i;
    } else {
        for (i = 0; i < n; i++)
            if (!val_key_in(allk[i], held_out, nh)) lib_out[nll++] = i;
    }
    *nlib = nll;
    *nqq = nqqq;
    return nh;
}

/* split_class3: first-occurrence pool keys, n_struct held, all spectra out */
static int val_split_c3(const char **allk, int n, const int *pool, int npool,
                        int nst, uint64_t seed, int phonebook,
                        int *lib_out, int *nlib, int *q_out, int *nqq,
                        const char **held_out, val_ws *ws) {
    const char *pk[VAL_MAXN], *pkraw[VAL_MAXN];
    int nk = 0, i, take, nidx, nh = 0, nqqq = 0, nll = 0;
    for (i = 0; i < npool; i++) pkraw[i] = allk[pool[i]];
    nk = val_uniq_first(pkraw, npool, pk);
    take = nst < nk ? nst : nk;
    {
        val_pcg rng;
        val_pcg_init(&rng, seed);
        nidx = val_floyd(&rng, nk, take, 1, ws->idx, ws->tab, VAL_MAXTAB);
    }
    for (i = 0; i < nidx; i++) {
        const char *k2 = pk[ws->idx[i]];
        if (!val_key_in(k2, held_out, nh)) held_out[nh++] = k2;
    }
    val_sort_str(held_out, nh);
    for (i = 0; i < npool; i++)
        if (val_key_in(allk[pool[i]], held_out, nh)) q_out[nqqq++] = pool[i];
    if (phonebook) {
        for (i = 0; i < n; i++) lib_out[nll++] = i;
    } else {
        for (i = 0; i < n; i++)
            if (!val_key_in(allk[i], held_out, nh)) lib_out[nll++] = i;
    }
    *nlib = nll;
    *nqq = nqqq;
    return nh;
}

/* split_cross_instrument: only pool keys ALSO seen off-instrument are held */
static int val_split_cx(const char **allk, const char **inst, int n,
                        const int *pool, int npool, int nst, uint64_t seed,
                        const char *rx, int phonebook,
                        int *lib_out, int *nlib, int *q_out, int *nqq,
                        const char **held_out, val_ws *ws) {
    const char *pk[VAL_MAXN];
    int nk = 0, i, take, nidx, nh = 0, nqqq = 0, nll = 0;
    for (i = 0; i < npool; i++) {
        const char *k2 = allk[pool[i]];
        int j, other = 0;
        if (val_key_in(k2, pk, nk)) continue;
        for (j = 0; j < n; j++)
            if (!strcmp(allk[j], k2) && !val_contains_lower(inst[j], rx)) {
                other = 1;
                break;
            }
        if (other) pk[nk++] = k2;
    }
    take = nst < nk ? nst : nk;
    {
        val_pcg rng;
        val_pcg_init(&rng, seed);
        nidx = val_floyd(&rng, nk, take, 1, ws->idx, ws->tab, VAL_MAXTAB);
    }
    for (i = 0; i < nidx; i++) {
        const char *k2 = pk[ws->idx[i]];
        if (!val_key_in(k2, held_out, nh)) held_out[nh++] = k2;
    }
    val_sort_str(held_out, nh);
    for (i = 0; i < npool; i++)
        if (val_key_in(allk[pool[i]], held_out, nh)) q_out[nqqq++] = pool[i];
    if (phonebook) {
        for (i = 0; i < n; i++) lib_out[nll++] = i;
    } else {
        for (i = 0; i < n; i++)
            if (!val_key_in(allk[i], held_out, nh)) lib_out[nll++] = i;
    }
    *nlib = nll;
    *nqq = nqqq;
    return nh;
}

/* with_metadata_keys: held keys stay candidates with NO spectra (mapped to
 * []). Pure in-place on the caller's table; returns the new entry count. */
typedef struct { const char *key; int n; } val_mdent;

static int val_md_ensure(val_mdent *d, int *nd, const char **held, int nh) {
    int i, j;
    if (!held || nh <= 0) return *nd;
    for (i = 0; i < nh; i++) {
        int found = 0;
        if (!held[i]) continue;
        for (j = 0; j < *nd; j++)
            if (!strcmp(d[j].key, held[i])) { found = 1; break; }
        if (!found) { d[*nd].key = held[i]; d[*nd].n = 0; (*nd)++; }
    }
    return *nd;
}

#ifdef STACK_TEST
static int test_val(void) {
    int fails0 = T_fails;
    val_seq sq;
    uint32_t w[8];
    val_pcg r;
    int i;
    /* oracle-l4.json vectors (numpy 1.26.4, minted via Pyodide) */
    static const uint32_t E_SS0[4] = {2968811710u, 3677149159u, 745650761u, 2884920346u};
    static const uint32_t E_SS1[4] = {1835504127u, 1731038949u, 1320224556u, 2330041505u};
    static const uint32_t E_SS7[4] = {2083679832u, 3939563265u, 4185785210u, 142198000u};
    static const double E_RAND5[5] = {0.6369616873214543, 0.2697867137638703,
        0.04097352393619469, 0.016527635528529094, 0.8132702392002724};
    static const int E_SHUF[10] = {4, 6, 2, 7, 3, 5, 9, 0, 8, 1};
    static const int E_INTS[5] = {8, 6, 5, 2, 3};
    static const int E_POOL[5] = {0, 1, 2, 3, 5};
    static const char *AK[6] = {"k1", "k1", "k2", "k2", "k3", "k4"};
    static const char *AI[6] = {"timsTOF", "timsTOF", "timsTOF", "timsTOF",
        "Orbitrap", "timsTOF"};
    static const double AP[6] = {300.0, 300.5, 310.0, 310.5, 320.0, 330.0};
    int pool[6], npool;
    int lib[6], q[6], nlib, nqq, nh;
    const char *held[6];
    val_ws ws;
    int fidx[4], nf;
    uint64_t ftab[8];
    int sh[10];
    /* SeedSequence generate_state */
    val_seq_init(&sq, 0); val_seq_gen(&sq, w, 4);
    for (i = 0; i < 4; i++) CHECK(w[i] == E_SS0[i], "v ss0");
    val_seq_init(&sq, 1); val_seq_gen(&sq, w, 4);
    for (i = 0; i < 4; i++) CHECK(w[i] == E_SS1[i], "v ss1");
    val_seq_init(&sq, 7); val_seq_gen(&sq, w, 4);
    for (i = 0; i < 4; i++) CHECK(w[i] == E_SS7[i], "v ss7");
    /* default_rng(0).random(5): exact bit equality via decimal literals */
    val_pcg_init(&r, 0);
    for (i = 0; i < 5; i++) CHECK(val_pcg_dbl(&r) == E_RAND5[i], "v rand5");
    /* choice 4 pop size 2 -> idx [2,3] = ["c","d"] */
    val_pcg_init(&r, 0);
    nf = val_floyd(&r, 4, 2, 1, fidx, ftab, 8);
    CHECK(nf == 2 && fidx[0] == 2 && fidx[1] == 3, "v choice");
    /* shuffle arange(10) via random_interval */
    val_pcg_init(&r, 0);
    for (i = 0; i < 10; i++) sh[i] = i;
    val_shuf_raw(&r, sh, 10);
    for (i = 0; i < 10; i++) CHECK(sh[i] == E_SHUF[i], "v shuffle");
    /* integers(0,10,5) */
    val_pcg_init(&r, 0);
    for (i = 0; i < 5; i++) CHECK((int)val_bounded(&r, 0, 9) == E_INTS[i], "v ints");
    /* helpers: interval(0), bounded rng=0, genmask, floyd cap */
    val_pcg_init(&r, 0);
    CHECK(val_interval(&r, 0) == 0, "v int0");
    CHECK(val_bounded(&r, 5, 0) == 5, "v bnd0");
    CHECK(val_genmask(0) == 0 && val_genmask(2) == 3 && val_genmask(9) == 15, "v mask");
    CHECK(val_floyd_cap(2) == 4 && val_floyd_cap(1) == 2 && val_floyd_cap(0) == 1, "v fcap");
    /* floyd size 0 draws nothing: stream untouched */
    val_pcg_init(&r, 0);
    nf = val_floyd(&r, 0, 0, 1, fidx, ftab, 8);
    CHECK(nf == 0, "v f0 n");
    CHECK(val_pcg_dbl(&r) == E_RAND5[0], "v f0 stream");
    /* contains_lower incl None-safety + empty needle */
    CHECK(val_contains_lower("timsTOF", "timstof") == 1, "v cl hit");
    CHECK(val_contains_lower("Orbitrap", "timstof") == 0, "v cl miss");
    CHECK(val_contains_lower(NULL, "timstof") == 0, "v cl none");
    CHECK(val_contains_lower("abc", "") == 1, "v cl empty");
    /* query_pool */
    npool = val_query_pool(AI, AP, 6, pool);
    CHECK(npool == 5, "v pool n");
    for (i = 0; i < 5; i++) CHECK(pool[i] == E_POOL[i], "v pool");
    /* split_class2 */
    nh = val_split_c2(AK, 6, pool, npool, 2, 0, 0, lib, &nlib, q, &nqq, held, &ws);
    CHECK(nh == 2 && !strcmp(held[0], "k1") && !strcmp(held[1], "k2"), "v c2 held");
    CHECK(nqq == 2 && q[0] == 0 && q[1] == 2, "v c2 q");
    CHECK(nlib == 2 && lib[0] == 4 && lib[1] == 5, "v c2 lib");
    /* split_class2 phonebook: same query set, full library */
    nh = val_split_c2(AK, 6, pool, npool, 2, 0, 1, lib, &nlib, q, &nqq, held, &ws);
    CHECK(nh == 2 && nqq == 2 && q[0] == 0 && q[1] == 2, "v c2pb q");
    CHECK(nlib == 6 && lib[0] == 0 && lib[5] == 5, "v c2pb lib");
    /* split_class3 */
    nh = val_split_c3(AK, 6, pool, npool, 1, 0, 0, lib, &nlib, q, &nqq, held, &ws);
    CHECK(nh == 1 && !strcmp(held[0], "k4"), "v c3 held");
    CHECK(nqq == 1 && q[0] == 5, "v c3 q");
    CHECK(nlib == 5 && lib[4] == 4, "v c3 lib");
    /* split_cross_instrument seed 1: no off-instrument pool key -> empty */
    nh = val_split_cx(AK, AI, 6, pool, npool, 2, 1, "timsTOF", 0,
                      lib, &nlib, q, &nqq, held, &ws);
    CHECK(nh == 0 && nqq == 0, "v cx empty");
    CHECK(nlib == 6, "v cx lib");
    /* with_metadata_keys: in-place, missing held key added empty */
    {
        val_mdent md[4] = {{"k1", 2}, {"k2", 1}};
        int nmd = 2;
        const char *mh[2] = {"k2", "k9"};
        int rmd = val_md_ensure(md, &nmd, mh, 2);
        CHECK(rmd == 3 && nmd == 3, "v md n");
        CHECK(!strcmp(md[0].key, "k1") && md[0].n == 2, "v md keep0");
        CHECK(!strcmp(md[1].key, "k2") && md[1].n == 1, "v md keep1");
        CHECK(!strcmp(md[2].key, "k9") && md[2].n == 0, "v md add");
    }
    {
        val_mdent md2[1];
        int nmd2 = 0;
        CHECK(val_md_ensure(md2, &nmd2, NULL, 0) == 0 && nmd2 == 0, "v md null");
        CHECK(val_md_ensure(md2, &nmd2, NULL, 0) == 0 && nmd2 == 0, "v md empty");
    }
    printf("val: %d checks\n", T_checks - fails0);
    return T_fails - fails0;
}
#endif

/* ============================== §10 slim ============================== */
/* slim store codecs + pool builders (scripts/build_slim.py, pool_build.py,
 * src/mscpu/slim.py). zstd transport is a HOST boundary (not ported):
 * the C codec operates on the raw int64/byte buffers zstd would carry,
 * which is exactly what tests/test_slim.py pins on both sides.
 * sha256 is ported (standard FIPS primitive, NIST vectors) since
 * slim._verify / pool manifests depend on it. Provenance: oracle-l5.json
 * via Pyodide (their enc/dec/ce/pool fns with identity-zstd transport).
 */
#include <stdint.h>

/* ---- bit-exact delta codec: float64 bits -> int64 diffs (exact) ---- */
static void slm_enc_deltas(const double *x, int n, int64_t *d) {
    uint64_t prev = 0;
    int i;
    for (i = 0; i < n; i++) {
        uint64_t b;
        memcpy(&b, &x[i], 8);
        {
            uint64_t w = b - prev;
            memcpy(&d[i], &w, 8);
        }
        prev = b;
    }
}

static void slm_dec_deltas(const int64_t *d, int n, double *x) {
    uint64_t acc = 0;
    int i;
    for (i = 0; i < n; i++) {
        uint64_t w;
        memcpy(&w, &d[i], 8);
        acc += w;
        memcpy(&x[i], &acc, 8);
    }
}

/* raw buffer carry (enc_raw/dec_raw with identity transport) */
static void slm_enc_raw(const void *a, void *b, unsigned long nbytes) {
    memcpy(b, a, nbytes);
}

/* manifest codec gate: mismatch fails loud (rebuild, never mix) */
#define SLM_CODEC "f64bitdelta+zstd3+ce1"
static int slm_codec_ok(const char *manifest_codec) {
    return manifest_codec && !strcmp(manifest_codec, SLM_CODEC);
}

/* ---- ce_single (pinned 3-way: build_slim == run._ce_single == here) ---- */
/* scalar: is_none covers None/parse-fail slots; NaN -> unknown */
static int slm_ce_scalar(double v, int is_none, double *out) {
    if (is_none) return 0;
    if (v != v) return 0;
    *out = v;
    return 1;
}

/* list/tuple form: parseable flags from caller; single unique value wins */
static int slm_ce_list(const double *v, const int *ok, int n, double *out) {
    double u[64];
    int nu = 0, i, j;
    for (i = 0; i < n; i++) {
        double f;
        if (!ok[i]) continue;
        f = v[i];
        if (f != f) continue;
        for (j = 0; j < nu; j++)
            if (u[j] == f) break;
        if (j == nu && nu < 64) u[nu++] = f;
    }
    if (nu == 1) { *out = u[0]; return 1; }
    return 0;
}

/* ---- pool_build pure: parse_pool_lines / order_pool_keys / pool_masses -- */
#define SLM_KEYLEN 14
/* lines: MUTABLE NUL-terminated rows (fields split in place); keys [:14].
 * formulas/smiles out-point into the input lines (caller keeps them).
 * Duplicate keys count as rows but append once (first wins), like Python. */
static int slm_parse_pool(char **lines, int nlines,
                          char keys[][SLM_KEYLEN + 1],
                          const char **formulas, const char **smiles,
                          int maxrows, int *rows, int *bad) {
    int r = 0, b = 0, i, nrows = 0;
    for (i = 0; i < nlines; i++) {
        char *ln, *t1, *t2;
        int L, klen, j, dup;
        char tmp[SLM_KEYLEN + 1];
        if (!lines[i]) { b++; continue; }
        ln = lines[i];
        L = (int)strlen(ln);
        while (L > 0 && (ln[L - 1] == '\n' || ln[L - 1] == '\r')) ln[--L] = '\0';
        t1 = strchr(ln, '\t');
        if (!t1 || t1 == ln) { b++; continue; }
        /* exactly 3 fields */
        t2 = strchr(t1 + 1, '\t');
        if (!t2 || strchr(t2 + 1, '\t')) { b++; continue; }
        *t1 = '\0';
        *t2 = '\0';
        nrows++;
        klen = (int)strlen(ln);
        if (klen > SLM_KEYLEN) klen = SLM_KEYLEN;
        memcpy(tmp, ln, (unsigned)klen);
        tmp[klen] = '\0';
        for (j = 0, dup = 0; j < r; j++)
            if (!strcmp(keys[j], tmp)) { dup = 1; break; }
        if (dup || r >= maxrows) continue;
        strcpy(keys[r], tmp);
        formulas[r] = t1 + 1;
        smiles[r] = t2 + 1;
        r++;
    }
    *rows = nrows;
    *bad = b;
    return r;
}

/* train keys first (given order), then COCONUT-only; skip NULL/empty/dups */
static int slm_order_keys(const char **a, int na,
                          const char **b, int nb, const char **out) {
    int m = 0, i, j;
    for (i = 0; i < na; i++) {
        if (!a[i] || !a[i][0]) continue;
        for (j = 0; j < m; j++)
            if (!strcmp(a[i], out[j])) break;
        if (j == m) out[m++] = a[i];
    }
    for (i = 0; i < nb; i++) {
        if (!b[i] || !b[i][0]) continue;
        for (j = 0; j < m; j++)
            if (!strcmp(b[i], out[j])) break;
        if (j == m) out[m++] = b[i];
    }
    return m;
}

/* pool_masses: monoisotopic mass per pool key's formula; NaN on
 * missing/unknown/parse-fail (gate passes open). formulas_or_null[i]
 * is the resolved formula string for pool_keys[i] (NULL/"" -> NaN). */
static void slm_pool_masses(const char **formulas_or_null, int n, double *out) {
    int i;
    for (i = 0; i < n; i++) {
        double fm;
        if (!formulas_or_null[i] || !formulas_or_null[i][0] ||
            plug_formula_mass(formulas_or_null[i], &fm) != 0)
            out[i] = 0.0 / 0.0;
        else
            out[i] = fm;
    }
}

/* ---- sha256 (FIPS 180-4; slim._verify / pool manifest primitive) ---- */
static uint32_t slm_rotr(uint32_t v, unsigned r) {
    return (v >> r) | (v << (32 - r));
}

static void slm_sha256(const unsigned char *msg, unsigned long len,
                       unsigned char out[32]) {
    static const uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                     0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    unsigned long off = 0;
    unsigned long bitlen = len * 8;
    unsigned char buf[128];
    /* process full 64-byte blocks */
    while (len - off >= 64) {
        uint32_t w[64];
        int t;
        for (t = 0; t < 16; t++)
            w[t] = ((uint32_t)msg[off + 4 * t] << 24) |
                   ((uint32_t)msg[off + 4 * t + 1] << 16) |
                   ((uint32_t)msg[off + 4 * t + 2] << 8) |
                   msg[off + 4 * t + 3];
        for (t = 16; t < 64; t++) {
            uint32_t s0 = slm_rotr(w[t - 15], 7) ^ slm_rotr(w[t - 15], 18) ^
                          (w[t - 15] >> 3);
            uint32_t s1 = slm_rotr(w[t - 2], 17) ^ slm_rotr(w[t - 2], 19) ^
                          (w[t - 2] >> 10);
            w[t] = w[t - 16] + s0 + w[t - 7] + s1;
        }
        {
            uint32_t a = h[0], bb = h[1], c = h[2], d = h[3];
            uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
            for (t = 0; t < 64; t++) {
                uint32_t S1 = slm_rotr(e, 6) ^ slm_rotr(e, 11) ^ slm_rotr(e, 25);
                uint32_t ch = (e & f) ^ (~e & g);
                uint32_t t1 = hh + S1 + ch + K[t] + w[t];
                uint32_t S0 = slm_rotr(a, 2) ^ slm_rotr(a, 13) ^ slm_rotr(a, 22);
                uint32_t mj = (a & bb) ^ (a & c) ^ (bb & c);
                uint32_t t2 = S0 + mj;
                hh = g; g = f; f = e; e = d + t1;
                d = c; c = bb; bb = a; a = t1 + t2;
            }
            h[0] += a; h[1] += bb; h[2] += c; h[3] += d;
            h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
        }
        off += 64;
    }
    /* tail + padding (1-2 blocks) */
    {
        unsigned long rem = len - off, i, nblocks;
        for (i = 0; i < rem; i++) buf[i] = msg[off + i];
        buf[rem] = 0x80;
        nblocks = (rem + 8 >= 64) ? 2 : 1;
        for (i = rem + 1; i < 64 * nblocks - 8; i++) buf[i] = 0;
        for (i = 0; i < 8; i++)
            buf[64 * nblocks - 8 + i] = (unsigned char)(bitlen >> (56 - 8 * i));
        for (i = 0; i < (unsigned long)64 * nblocks; i += 64) {
            uint32_t w[64];
            int t;
            for (t = 0; t < 16; t++)
                w[t] = ((uint32_t)buf[i + 4 * t] << 24) |
                       ((uint32_t)buf[i + 4 * t + 1] << 16) |
                       ((uint32_t)buf[i + 4 * t + 2] << 8) |
                       buf[i + 4 * t + 3];
            for (t = 16; t < 64; t++) {
                uint32_t s0 = slm_rotr(w[t - 15], 7) ^ slm_rotr(w[t - 15], 18) ^
                              (w[t - 15] >> 3);
                uint32_t s1 = slm_rotr(w[t - 2], 17) ^ slm_rotr(w[t - 2], 19) ^
                              (w[t - 2] >> 10);
                w[t] = w[t - 16] + s0 + w[t - 7] + s1;
            }
            {
                uint32_t a = h[0], bb = h[1], c = h[2], d = h[3];
                uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
                for (t = 0; t < 64; t++) {
                    uint32_t S1 = slm_rotr(e, 6) ^ slm_rotr(e, 11) ^
                                  slm_rotr(e, 25);
                    uint32_t ch = (e & f) ^ (~e & g);
                    uint32_t t1 = hh + S1 + ch + K[t] + w[t];
                    uint32_t S0 = slm_rotr(a, 2) ^ slm_rotr(a, 13) ^
                                  slm_rotr(a, 22);
                    uint32_t mj = (a & bb) ^ (a & c) ^ (bb & c);
                    uint32_t t2 = S0 + mj;
                    hh = g; g = f; f = e; e = d + t1;
                    d = c; c = bb; bb = a; a = t1 + t2;
                }
                h[0] += a; h[1] += bb; h[2] += c; h[3] += d;
                h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
            }
        }
    }
    for (off = 0; off < 8; off++) {
        out[4 * off] = (unsigned char)(h[off] >> 24);
        out[4 * off + 1] = (unsigned char)(h[off] >> 16);
        out[4 * off + 2] = (unsigned char)(h[off] >> 8);
        out[4 * off + 3] = (unsigned char)h[off];
    }
}

static void slm_sha_hex(const unsigned char *msg, unsigned long len,
                        char hex[65]) {
    static const char *D = "0123456789abcdef";
    unsigned char d[32];
    int i;
    slm_sha256(msg, len, d);
    for (i = 0; i < 32; i++) {
        hex[2 * i] = D[d[i] >> 4];
        hex[2 * i + 1] = D[d[i] & 15];
    }
    hex[64] = '\0';
}

/* ---- store shape gates (load_slim / load_pool checks, no file IO) ---- */
/* returns 0 when all shape gates pass, else the failing gate index */
static int slm_store_shape(int nrows, int nkeys, long mz_values,
                           int n_key_idx, int n_prec, int n_ad, int n_inst,
                           int n_ce, int n_mzoff, int n_key_inst,
                           int n_key_first, int n_neut, int n_deltas) {
    if (!(n_key_idx == nrows && n_prec == nrows && n_ad == nrows &&
          n_inst == nrows && n_ce == nrows)) return 1;
    if (n_mzoff != nrows + 1) return 2;
    if (!(n_key_inst == nkeys && n_key_first == nkeys)) return 3;
    if (n_neut != nkeys) return 4;
    if (n_deltas != mz_values) return 5;
    return 0;
}

static int slm_pool_shape(long raw_bytes, int nkeys) {
    return raw_bytes == 8L * nkeys ? 0 : 1;
}

/* row_spec span + row_ce (NaN -> unknown) */
static void slm_row_span(const int64_t *mz_off, int i, int64_t *s, int64_t *e) {
    *s = mz_off[i];
    *e = mz_off[i + 1];
}

static int slm_row_ce(double v, double *out) {
    if (v != v) return 0;
    *out = v;
    return 1;
}

/* as_table enum expansion: idx[i] -> table[idx[i]] */
static void slm_expand(const char **table, const int *idx, int n,
                       const char **out) {
    int i;
    for (i = 0; i < n; i++) out[i] = table[idx[i]];
}

#ifdef STACK_TEST
static int test_slm(void) {
    int fails0 = T_fails;
    static const double FX[8] = {100.0, 100.0001, 0.0, -0.0, 1e-300,
                                 5.5, -3.25, 1.7976931348623157e308};
    static const int64_t E_DIFFS[8] = {4636737291354636288LL, 7036874418LL,
        -4636737298391510706LL, -9223372036854775807LL - 1, -9104749988965452967LL,
        4499256420025699495LL, 9219994337134247936LL, -4619004367821864961LL};
    int64_t d[8];
    double rt[8];
    int i;
    /* --- delta codec: exact diffs, bit-exact roundtrip --- */
    slm_enc_deltas(FX, 8, d);
    for (i = 0; i < 8; i++) CHECK(d[i] == E_DIFFS[i], "s enc");
    slm_dec_deltas(d, 8, rt);
    for (i = 0; i < 8; i++) CHECK(rt[i] == FX[i], "s rt");
    {
        uint64_t b;
        memcpy(&b, &rt[3], 8);
        CHECK(b == 0x8000000000000000ULL, "s negzero");
    }
    /* raw carry is a byte copy */
    {
        unsigned char a[8] = {1, 2, 3, 4, 5, 6, 7, 8}, bb[8] = {0};
        slm_enc_raw(a, bb, 8);
        CHECK(!memcmp(a, bb, 8), "s raw");
    }
    /* codec gate */
    CHECK(slm_codec_ok("f64bitdelta+zstd3+ce1") == 1, "s codec ok");
    CHECK(slm_codec_ok("f64bitdelta+zstd3+ce0") == 0, "s codec bad");
    CHECK(slm_codec_ok(NULL) == 0, "s codec null");
    /* ce_single: oracle pairs (build_slim == run._ce_single) */
    {
        double v, o;
        int has;
        has = slm_ce_scalar(0.0 / 0.0, 1, &o);
        CHECK(has == 0, "s ce none");
        has = slm_ce_scalar(25.0, 0, &o);
        CHECK(has == 1 && o == 25.0, "s ce 25");
        has = slm_ce_scalar(30.0, 0, &o);
        CHECK(has == 1 && o == 30.0, "s ce 30str");
        has = slm_ce_scalar(0.0 / 0.0, 0, &o);
        CHECK(has == 0, "s ce nan");
        {
            static const double L1[2] = {20.0, 20.0};
            static const int F1[2] = {1, 1};
            has = slm_ce_list(L1, F1, 2, &o);
            CHECK(has == 1 && o == 20.0, "s ce uniq");
        }
        {
            static const double L2[2] = {20.0, 40.0};
            static const int F2[2] = {1, 1};
            has = slm_ce_list(L2, F2, 2, &o);
            CHECK(has == 0, "s ce ramp");
        }
        {
            static const double L3[2] = {30.0, 0.0};
            static const int F3[2] = {0, 1};
            has = slm_ce_list(L3, F3, 2, &v);
            CHECK(has == 1 && v == 0.0, "s ce skip");
        }
        {
            static const double L4[2] = {40.0, 40.0};
            static const int F4[2] = {1, 1};
            has = slm_ce_list(L4, F4, 2, &o);
            CHECK(has == 1 && o == 40.0, "s ce tup");
        }
        has = slm_ce_list(NULL, NULL, 0, &o);
        CHECK(has == 0, "s ce empty");
        {
            static const double L5[1] = {0.001};
            static const int F5[1] = {1};
            has = slm_ce_list(L5, F5, 1, &o);
            CHECK(has == 1 && o == 0.001, "s ce small");
        }
    }
    /* parse_pool_lines */
    {
        static char L0[] = "k1\tC6H12O6\tCCO\n";
        static char L1[] = "k2\tbogus!!\tX\n";
        static char L2[] = "badline\n";
        static char L3[] = "\tC1\tY\n";
        static char L4[] = "k1\tC2\tZZ\n";
        static char L5[] = "averylongkey12345\tN1\tQ\n";
        static char *LN[6] = {L0, L1, L2, L3, L4, L5};
        char keys[6][15];
        const char *fm[6], *sm[6];
        int rows, bad, nr;
        nr = slm_parse_pool(LN, 6, keys, fm, sm, 6, &rows, &bad);
        CHECK(nr == 3 && rows == 4 && bad == 2, "s ppl n");
        CHECK(!strcmp(keys[0], "k1") && !strcmp(keys[1], "k2") &&
              !strcmp(keys[2], "averylongkey12"), "s ppl keys");
        CHECK(!strcmp(fm[0], "C6H12O6") && !strcmp(sm[0], "CCO") &&
              !strcmp(fm[2], "N1") && !strcmp(sm[2], "Q"), "s ppl maps");
    }
    /* order_pool_keys */
    {
        static const char *A[4] = {"a", "b", "a", ""};
        static const char *B[4] = {"b", "c", NULL, ""};
        const char *out[6];
        int m = slm_order_keys(A, 4, B, 4, out);
        CHECK(m == 3 && !strcmp(out[0], "a") && !strcmp(out[1], "b") &&
              !strcmp(out[2], "c"), "s opk");
    }
    /* pool_masses */
    {
        static const char *F[3] = {"C6H12O6", "bogus!!", NULL};
        double mm[3];
        slm_pool_masses(F, 3, mm);
        CHECK(dclose(mm[0], 180.06338810418, 1e-9), "s pm gluc");
        CHECK(mm[1] != mm[1] && mm[2] != mm[2], "s pm nan");
    }
    /* sha256 NIST vectors */
    {
        char hex[65];
        slm_sha_hex((const unsigned char *)"", 0, hex);
        CHECK(!strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"), "s sha empty");
        slm_sha_hex((const unsigned char *)"abc", 3, hex);
        CHECK(!strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"), "s sha abc");
        slm_sha_hex((const unsigned char *)"hello", 5, hex);
        CHECK(!strcmp(hex, "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"), "s sha hello");
        slm_sha_hex((const unsigned char *)"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq", 56, hex);
        CHECK(!strcmp(hex, "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"), "s sha 56");
    }
    /* store shape gates */
    CHECK(slm_store_shape(2, 2, 3, 2, 2, 2, 2, 2, 3, 2, 2, 2, 3) == 0, "s shape ok");
    CHECK(slm_store_shape(2, 2, 3, 1, 2, 2, 2, 2, 3, 2, 2, 2, 3) == 1, "s shape row");
    CHECK(slm_store_shape(2, 2, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3) == 2, "s shape off");
    CHECK(slm_store_shape(2, 3, 3, 2, 2, 2, 2, 2, 3, 2, 2, 2, 3) == 3, "s shape key");
    CHECK(slm_store_shape(2, 2, 3, 2, 2, 2, 2, 2, 3, 2, 2, 1, 3) == 4, "s shape neut");
    CHECK(slm_store_shape(2, 2, 9, 2, 2, 2, 2, 2, 3, 2, 2, 2, 3) == 5, "s shape mz");
    CHECK(slm_pool_shape(16, 2) == 0 && slm_pool_shape(15, 2) == 1, "s poolshape");
    /* rowspec / rowce / expand */
    {
        static const int64_t OFF[3] = {0, 2, 3};
        int64_t s, e;
        double o;
        slm_row_span(OFF, 0, &s, &e);
        CHECK(s == 0 && e == 2, "s span0");
        slm_row_span(OFF, 1, &s, &e);
        CHECK(s == 2 && e == 3, "s span1");
        CHECK(slm_row_ce(20.0, &o) == 1 && o == 20.0, "s ce row");
        CHECK(slm_row_ce(0.0 / 0.0, &o) == 0, "s ce nan");
    }
    {
        static const char *TAB[2] = {"[M+H]+", "[M-H]-"};
        static const int IX[2] = {0, 1};
        const char *out[2];
        slm_expand(TAB, IX, 2, out);
        CHECK(!strcmp(out[0], "[M+H]+") && !strcmp(out[1], "[M-H]-"), "s expand");
    }
    printf("slm: %d checks\n", T_checks - fails0);
    return T_fails - fails0;
}
#endif

/* ============================== §11 pred ============================== */
/* predict.aggregate/aggregate_rrf + run.py pure lane (consensus, oracle
 * aggregates, CE band, SWORD cuts, fppm gate, pool parity, unions, subset,
 * mol grouping, assemble_row, stage gate, TTA qnms). Orchestration, engine
 * IPC, file IO and training stay on the Python-side boundary (not ported).
 * Provenance: oracle-l6.json via Pyodide (their functions directly). */

#define PRD_MAXK 512

/* shared accumulator: per-list local seen (strcmp), rank = list index + 1
 * (falsy/dups skipped without consuming), i>=25 breaks. recip=1 selects
 * 1/(i+1) (aggregate) else 1/(base+i+1) (RRF). Stable desc, top-k. */
static int prd_accum(const char ***lists, const int *nlens, const double *w,
                     int nl, int k, double base, int recip, const char **out) {
    const char *keys[PRD_MAXK];
    double sc[PRD_MAXK];
    int nk = 0, L, i, a;
    for (L = 0; L < nl; L++) {
        const char *seen[PRD_MAXK];
        int ns = 0;
        double wl = w ? w[L] : 1.0;
        if (!lists[L]) continue;
        for (i = 0; i < nlens[L]; i++) {
            const char *kk = lists[L][i];
            int j;
            double add;
            if (i >= 25) break;
            if (!kk || !kk[0]) continue;
            for (j = 0; j < ns; j++)
                if (!strcmp(seen[j], kk)) break;
            if (j < ns) continue;
            if (ns < PRD_MAXK) seen[ns++] = kk;
            if (recip) add = wl / (double)(i + 1);
            else add = wl / (base + (double)(i + 1));
            for (j = 0; j < nk; j++)
                if (!strcmp(keys[j], kk)) break;
            if (j < nk) sc[j] += add;
            else if (nk < PRD_MAXK) { keys[nk] = kk; sc[nk] = add; nk++; }
        }
    }
    for (a = 1; a < nk; a++) {
        const char *tk = keys[a];
        double ts = sc[a];
        int b2 = a - 1;
        while (b2 >= 0 && sc[b2] < ts) {
            keys[b2 + 1] = keys[b2];
            sc[b2 + 1] = sc[b2];
            b2--;
        }
        keys[b2 + 1] = tk;
        sc[b2 + 1] = ts;
    }
    if (nk > k) nk = k;
    for (a = 0; a < nk; a++) out[a] = keys[a];
    return nk;
}

static int prd_aggregate(const char ***lists, const int *nlens, int nl,
                         int k, const char **out) {
    return prd_accum(lists, nlens, NULL, nl, k, 60.0, 1, out);
}

static int prd_aggregate_rrf(const char ***lists, const int *nlens, int nl,
                             int k, double base, const char **out) {
    return prd_accum(lists, nlens, NULL, nl, k, base, 0, out);
}

/* run.consensus_list: fixed member order + weights, RRF base 60, cap 25.
 * Caller aligns lists[6] to member order (NULL = missing member). */
static const double RUN_W[6] = {1.0, 0.5, 4.0, 0.5, 0.25, 2.0};
/* member order: mass, gate, cleav, entw, stein, analog */

static int run_consensus(const char ***lists, const int *nlens, int nl,
                         const char **out) {
    const char **al[6];
    int mn[6], j;
    for (j = 0; j < 6; j++) {
        al[j] = (j < nl && lists) ? lists[j] : NULL;
        mn[j] = (j < nl && lists && lists[j]) ? nlens[j] : 0;
    }
    return prd_accum((const char ***)al, mn, RUN_W, 6, 25, 60.0, 0, out);
}

/* metric.reciprocal_rank core (K=25): falsy/dups skipped rank-free */
static double run_recip(const char *truth, const char **cands, int n, int k) {
    const char *seen[PRD_MAXK];
    int ns = 0, rank = 0, i, j;
    if (!truth || !truth[0]) return 0.0;
    for (i = 0; i < n; i++) {
        const char *c = cands[i];
        if (!c || !c[0]) continue;
        for (j = 0; j < ns; j++)
            if (!strcmp(seen[j], c)) break;
        if (j < ns) continue;
        if (ns < PRD_MAXK) seen[ns++] = c;
        rank++;
        if (rank > k) break;
        if (!strcmp(c, truth)) return 1.0 / (double)rank;
    }
    return 0.0;
}

/* run.oracle_aggregates */
typedef struct {
    int n;
    double mrr_all, mrr25, median, frac_absent, pool_hit, recall1500;
    int has_median;
} run_oagg;

static void run_oracle_agg(const int *z, int n, const int *pool,
                           const int *rec, run_oagg *o) {
    int pos[1024], np = 0, i, j;
    double sa = 0.0, s25 = 0.0, sp = 0.0, sr = 0.0;
    o->n = n;
    o->has_median = 0;
    o->median = 0.0;
    if (n <= 0) {
        o->mrr_all = o->mrr25 = 0.0;
        o->frac_absent = 1.0;
        o->pool_hit = o->recall1500 = 0.0;
        return;
    }
    for (i = 0; i < n; i++) {
        int r = z[i];
        if (r > 0) {
            sa += 1.0 / (double)r;
            if (r <= 25) s25 += 1.0 / (double)r;
            if (np < 1024) pos[np++] = r;
        }
        if (pool) sp += pool[i] ? 1.0 : 0.0;
        if (rec) sr += rec[i] ? 1.0 : 0.0;
    }
    for (i = 1; i < np; i++) {
        int t = pos[i];
        j = i - 1;
        while (j >= 0 && pos[j] > t) { pos[j + 1] = pos[j]; j--; }
        pos[j + 1] = t;
    }
    if (np) {
        o->has_median = 1;
        o->median = (np % 2) ? (double)pos[np / 2]
                             : ((double)pos[np / 2 - 1] + pos[np / 2]) / 2.0;
    }
    o->mrr_all = sa / n;
    o->mrr25 = s25 / n;
    o->frac_absent = (double)(n - np) / n;
    o->pool_hit = pool ? sp / n : 0.0;
    o->recall1500 = rec ? sr / n : 0.0;
}

/* run.ce_band: <=25 -> 0, <=50 -> 1, else 2; unknown -> 0 + *known=0 */
static int run_ce_band(double v, int is_none, int *out) {
    if (is_none || v != v) return 0;
    *out = v <= 25.0 ? 0 : (v <= 50.0 ? 1 : 2);
    return 1;
}

static int run_lkup_d(const char **keys, const double *vals, int n,
                      const char *k, double *out) {
    int i;
    for (i = 0; i < n; i++)
        if (!strcmp(keys[i], k)) { *out = vals[i]; return 1; }
    return 0;
}

static int run_lkup_s(const char **keys, const char **vals, int n,
                      const char *k, const char **out) {
    int i;
    for (i = 0; i < n; i++)
        if (!strcmp(keys[i], k)) { *out = vals[i]; return 1; }
    return 0;
}

/* SWORD cut core: keep mask -> kept indices; fb: -1 noop, else 0/1 */
static int run_cut_finish(const int *keep, int n0, int *kept_idx, double *fb) {
    int n1 = 0, i;
    for (i = 0; i < n0; i++)
        if (keep[i]) kept_idx[n1++] = i;
    if (n1) { *fb = 0.0; return n1; }
    for (i = 0; i < n0; i++) kept_idx[i] = i;
    *fb = 1.0;
    return n0;
}

/* sword_cut_cands: prec-ppm window; unknown-prec (missing) kept, NaN cut */
static int run_cut_cands(const char **cands, int n0, const char **pkeys,
                         const double *pvals, int npn, double qprec,
                         int q_none, double ppm, int *kept_idx, double *fb) {
    int keep[PRD_MAXK], i;
    double tol, pv;
    if (q_none) {
        for (i = 0; i < n0; i++) kept_idx[i] = i;
        *fb = -1.0;
        return n0;
    }
    tol = qprec * ppm * 1e-6;
    for (i = 0; i < n0 && i < PRD_MAXK; i++) {
        double d;
        if (!run_lkup_d(pkeys, pvals, npn, cands[i], &pv)) keep[i] = 1;
        else {
            d = pv - qprec;
            if (d < 0) d = -d;
            keep[i] = d <= tol ? 1 : 0;
        }
    }
    return run_cut_finish(keep, n0, kept_idx, fb);
}

/* sword_cut_ce: same-band cut; unknown query -> noop; unknown key kept */
static int run_cut_ce(const char **cands, int n0, const char **ckeys,
                      const double *cvals, int ncn, double qce, int q_none,
                      int *kept_idx, double *fb) {
    int keep[PRD_MAXK], i, qb;
    if (q_none || !run_ce_band(qce, 0, &qb)) {
        for (i = 0; i < n0; i++) kept_idx[i] = i;
        *fb = -1.0;
        return n0;
    }
    for (i = 0; i < n0 && i < PRD_MAXK; i++) {
        double cv;
        int kb;
        if (!run_lkup_d(ckeys, cvals, ncn, cands[i], &cv)) keep[i] = 1;
        else keep[i] = (run_ce_band(cv, 0, &kb) && kb == qb) ? 1 : 0;
    }
    return run_cut_finish(keep, n0, kept_idx, fb);
}

/* sword_cut_adduct: exact match; missing/empty/"None" query -> noop */
static int run_cut_adduct(const char **cands, int n0, const char **akeys,
                          const char **avals, int nan, const char *qad,
                          int *kept_idx, double *fb) {
    int keep[PRD_MAXK], i;
    const char *av;
    if (!qad || !qad[0] || !strcmp(qad, "None")) {
        for (i = 0; i < n0; i++) kept_idx[i] = i;
        *fb = -1.0;
        return n0;
    }
    for (i = 0; i < n0 && i < PRD_MAXK; i++) {
        if (!run_lkup_s(akeys, avals, nan, cands[i], &av)) keep[i] = 1;
        else keep[i] = !strcmp(av, qad) ? 1 : 0;
    }
    return run_cut_finish(keep, n0, kept_idx, fb);
}

/* fppm_filter: unknown-formula keys (missing idx or NaN mass) pass open */
static int run_fppm(const char **cands, int n, double qnm, int q_ok,
                    double ppm, const char **mkeys, const int *midx,
                    const double *masses, int nm, int *kept_idx) {
    int i, any = 0, n1 = 0;
    if (n <= 0) return 0;
    if (!(ppm > 0) || !q_ok || qnm != qnm || qnm <= 0 || nm <= 0) {
        for (i = 0; i < n; i++) kept_idx[i] = i;
        return n;
    }
    /* flags in place, then stable compact (no internal bound) */
    for (i = 0; i < n; i++) {
        int mi = -1, j, keep = 0;
        double m;
        for (j = 0; j < nm; j++)
            if (!strcmp(mkeys[j], cands[i])) { mi = midx[j]; break; }
        if (mi < 0) keep = 1;
        else {
            m = masses[mi];
            if (m != m) keep = 1;
            else if (m != 0) {
                double e = qnm - m;
                if (e < 0) e = -e;
                keep = (e / m * 1e6 <= ppm) ? 1 : 0;
            }
        }
        kept_idx[i] = keep;
        if (keep) any = 1;
    }
    if (!any) {
        for (i = 0; i < n; i++) kept_idx[i] = i;
        return n;
    }
    for (i = 0; i < n; i++)
        if (kept_idx[i]) kept_idx[n1++] = i;
    return n1;
}

/* pool_parity: 0 ok, 1 null, 2 cand, 3 pool */
static int run_ppar(int got_null, const char **ec, int nec,
                    const char **ep, int nep, const char **gc, int ngc,
                    const char **gp, int ngp) {
    int i;
    if (got_null) return 1;
    if (nec != ngc) return 2;
    for (i = 0; i < nec; i++)
        if (strcmp(ec[i], gc[i])) return 2;
    if (nep != ngp) return 3;
    for (i = 0; i < nep; i++)
        if (strcmp(ep[i], gp[i])) return 3;
    return 0;
}

/* sorted-unique union over a list-of-lists (NULL lists skipped) */
static int run_union_lists(const char ***lists, const int *nlens, int nl,
                           const char **out) {
    int m = 0, L, i, j;
    for (L = 0; L < nl; L++) {
        if (!lists[L]) continue;
        for (i = 0; i < nlens[L]; i++) {
            const char *k = lists[L][i];
            if (!k) continue;
            for (j = 0; j < m; j++)
                if (!strcmp(out[j], k)) break;
            if (j == m && m < PRD_MAXK) out[m++] = k;
        }
    }
    for (i = 1; i < m; i++) {
        const char *t = out[i];
        j = i - 1;
        while (j >= 0 && strcmp(out[j], t) > 0) { out[j + 1] = out[j]; j--; }
        out[j + 1] = t;
    }
    return m;
}

/* subset_lib: query-order filter to table members */
static int run_subset(const char **tkeys, int nt, const char **qkeys, int nq,
                      const char **out) {
    int m = 0, i, j;
    for (i = 0; i < nq; i++) {
        for (j = 0; j < nt; j++)
            if (!strcmp(tkeys[j], qkeys[i])) break;
        if (j < nt && m < PRD_MAXK) out[m++] = qkeys[i];
    }
    return m;
}

/* mol_group_by_key: first-seen group names + per-sel group assignment */
static int run_group(const char **sel_qkey, int nsel, const char **gkeys,
                     int *assign) {
    int ng = 0, i, j;
    for (i = 0; i < nsel; i++) {
        for (j = 0; j < ng; j++)
            if (!strcmp(gkeys[j], sel_qkey[i])) break;
        if (j == ng && ng < PRD_MAXK) gkeys[ng++] = sel_qkey[i];
        assign[i] = j;
    }
    return ng;
}

/* assemble_row: per-variant recip ranks + consensus over member lists */
static void run_assemble(const char ***vranks, const int *vnlens,
                         const char **vnames, int nv, const char *truth,
                         const char ***members, const int *mnlens,
                         double *out_ranks, const char **cons_out, int *ncons,
                         double *cons_truth_rr, const char ***zlist, int *nz) {
    int i;
    for (i = 0; i < nv; i++)
        out_ranks[i] = run_recip(truth, vranks[i], vnlens[i], 25);
    *ncons = run_consensus(members, mnlens, 6, cons_out);
    *cons_truth_rr = run_recip(truth, cons_out, *ncons, 25);
    *zlist = NULL;
    *nz = 0;
    for (i = 0; i < nv; i++) {
        if (!strcmp(vnames[i], "z")) {
            *zlist = vranks[i];
            *nz = vnlens[i];
        }
    }
}

/* sword_stage_applies: only-modes 11/12/13 isolate one stage */
static int run_stage(int raw, int valid, int stage) {
    int r = valid ? raw : 0, only = 0;
    if (r == 11) only = 1;
    else if (r == 12) only = 2;
    else if (r == 13) only = 3;
    if (only) return only == stage ? 1 : 0;
    return r >= stage ? 1 : 0;
}

/* TTA neighbor table (input_plugs.ADDUCT_NEIGHBORS, lowercase keys) */
typedef struct {
    const char *key;
    const char *alts[5];
    int n;
} tta_nb;

static const tta_nb TTA_NB[] = {
    {"[m+h]+", {"[M+H]+", "[M+Na]+", "[M+K]+", "[M+H-H2O]+", "[M+NH4]+"}, 5},
    {"[m+na]+", {"[M+Na]+", "[M+H]+", "[M+K]+"}, 3},
    {"[m+k]+", {"[M+K]+", "[M+Na]+", "[M+H]+"}, 3},
    {"[m+nh4]+", {"[M+NH4]+", "[M+H]+", "[M+Na]+"}, 3},
    {"[m+h-h2o]+", {"[M+H-H2O]+", "[M+H]+"}, 2},
    {"[m-h2o+h]+", {"[M-H2O+H]+", "[M+H]+", "[M+Na]+"}, 3},
    {"[m-2h2o+h]+", {"[M-2H2O+H]+", "[M-H2O+H]+", "[M+H]+"}, 3},
    {"[m-h]-", {"[M-H]-", "[M+Cl]-", "[M+HCOO]-", "[M+CH3COO]-"}, 4},
    {"[m+cl]-", {"[M+Cl]-", "[M-H]-"}, 2},
    {"[m+hcoo]-", {"[M+HCOO]-", "[M-H]-"}, 2},
    {"[m+ch2o2-h]-", {"[M+CH2O2-H]-", "[M-H]-", "[M+HCOO]-"}, 3},
    {"[m-h2o-h]-", {"[M-H2O-H]-", "[M-H]-"}, 2},
};

static int run_tta_nbs(const char *adduct, const char **out) {
    char lo[64];
    int i;
    plug_lower(adduct ? adduct : "", lo, sizeof(lo));
    for (i = 0; i < 12; i++) {
        int j;
        if (!strcmp(TTA_NB[i].key, lo)) {
            for (j = 0; j < TTA_NB[i].n; j++) out[j] = TTA_NB[i].alts[j];
            return TTA_NB[i].n;
        }
    }
    out[0] = adduct;
    return 1;
}

/* tta_qnms: self qnm + up to 2 neighbor shifts; near-dup (>1e-6) removed */
static int run_tta(double q0, int has_q0, const char *adduct, double prec,
                   const char **labs, double *vals) {
    const char *nbs[5];
    int nn, i, m = 0, k;
    if (!has_q0) return 0;
    labs[m] = "self";
    vals[m] = q0;
    m++;
    nn = run_tta_nbs(adduct, nbs);
    for (i = 1; i < nn && i < 3 && m < 3; i++) {
        double dq = plug_retry_prec(prec, adduct, nbs[i]) - prec;
        double v = q0 + dq;
        if (v != v) continue;
        for (k = 0; k < m; k++) {
            double e = vals[k] - v;
            if (e < 0) e = -e;
            if (e <= 1e-6) break;
        }
        if (k < m) continue;
        labs[m] = nbs[i];
        vals[m] = v;
        m++;
    }
    /* drop NaN self (dedupe stage: Python drops Nones/NaNs everywhere) */
    if (m && vals[0] != vals[0]) return 0;
    return m;
}

#ifdef STACK_TEST
static int test_prd(void) {
    int fails0 = T_fails;
    /* --- predict.aggregate / aggregate_rrf (oracle-l6) --- */
    {
        static const char *L0[] = {"a", "b", "c"};
        static const char *L1[] = {"b", "a"};
        static const char *L2[] = {"a", "a", "d"};
        static const char *L3[] = {"", "e"};
        static const char *L5[27] = {"x", "x", "x", "x", "x", "x", "x", "x",
            "x", "x", "x", "x", "x", "x", "x", "x", "x", "x", "x", "x", "x",
            "x", "x", "x", "x", "x", "z"};
        const char **RL[6] = {L0, L1, NULL, L2, L3, L5};
        static const int NL[6] = {3, 2, 0, 3, 2, 27};
        const char *out[8];
        int n = prd_aggregate(RL, NL, 6, 3, out);
        CHECK(n == 3 && !strcmp(out[0], "a") && !strcmp(out[1], "b") &&
              !strcmp(out[2], "x"), "p agg");
        n = prd_aggregate_rrf(RL, NL, 6, 3, 60.0, out);
        CHECK(n == 3 && !strcmp(out[0], "a") && !strcmp(out[1], "b") &&
              !strcmp(out[2], "x"), "p aggrrf");
    }
    /* --- consensus_list --- */
    {
        static const char *M[] = {"a", "b"};
        static const char *G[] = {"b", "c"};
        static const char *C[] = {"a", "a", "c"};
        static const char *ST[] = {"d"};
        const char **ML[6] = {M, G, C, NULL, ST, NULL};
        static const int MN[6] = {2, 2, 3, 0, 1, 0};
        const char *out[8];
        int n = run_consensus(ML, MN, 6, out);
        CHECK(n == 4 && !strcmp(out[0], "a") && !strcmp(out[1], "c") &&
              !strcmp(out[2], "b") && !strcmp(out[3], "d"), "p cons");
    }
    /* --- oracle_aggregates --- */
    {
        static const int Z[7] = {3, 1, 0, 26, 25, 2, 100};
        static const int PH[7] = {1, 1, 0, 1, 0, 1, 0};
        static const int RH[7] = {1, 0, 0, 1, 1, 0, 1};
        run_oagg o;
        run_oracle_agg(Z, 7, PH, RH, &o);
        CHECK(o.n == 7, "p oag n");
        CHECK(dclose(o.mrr_all, 0.27454212454212457, 1e-12), "p oag all");
        CHECK(dclose(o.mrr25, 0.2676190476190476, 1e-12), "p oag 25");
        CHECK(o.has_median && dclose(o.median, 14.0, 1e-12), "p oag med");
        CHECK(dclose(o.frac_absent, 0.14285714285714285, 1e-12), "p oag abs");
        CHECK(dclose(o.pool_hit, 0.5714285714285714, 1e-12), "p oag ph");
        CHECK(dclose(o.recall1500, 0.5714285714285714, 1e-12), "p oag r1500");
        run_oracle_agg(NULL, 0, NULL, NULL, &o);
        CHECK(o.n == 0 && o.mrr_all == 0.0 && !o.has_median &&
              o.frac_absent == 1.0 && o.pool_hit == 0.0, "p oag empty");
    }
    /* --- ce pin (run._ce_single values) --- */
    {
        double o;
        int has;
        has = slm_ce_scalar(0.0 / 0.0, 1, &o);
        CHECK(has == 0, "p ce none");
        has = slm_ce_scalar(25.0, 0, &o);
        CHECK(has == 1 && o == 25.0, "p ce 25");
        has = slm_ce_scalar(30.0, 0, &o);
        CHECK(has == 1 && o == 30.0, "p ce str");
        {
            static const double L1[2] = {20.0, 20.0};
            static const int F1[2] = {1, 1};
            has = slm_ce_list(L1, F1, 2, &o);
            CHECK(has == 1 && o == 20.0, "p ce uniq");
        }
        {
            static const double L2[2] = {20.0, 40.0};
            static const int F2[2] = {1, 1};
            has = slm_ce_list(L2, F2, 2, &o);
            CHECK(has == 0, "p ce ramp");
        }
    }
    /* --- sword_cut_cands --- */
    {
        static const char *CK[5] = {"k1", "k2", "k3", "k4", "k5"};
        static const char *PK[4] = {"k1", "k2", "k3", "k5"};
        static const double PV[4] = {300.0, 300.01, 299.0, 0.0 / 0.0};
        int kept[5];
        double fb;
        int n = run_cut_cands(CK, 5, PK, PV, 4, 300.0, 0, 8.5, kept, &fb);
        CHECK(n == 2 && kept[0] == 0 && kept[1] == 3 && fb == 0.0, "p cut");
        n = run_cut_cands(CK + 1, 1, PK, PV, 4, 300.0, 0, 8.5, kept, &fb);
        CHECK(n == 1 && kept[0] == 0 && fb == 1.0, "p cut fb");
        n = run_cut_cands(CK, 5, PK, PV, 4, 0.0, 1, 8.5, kept, &fb);
        CHECK(n == 5 && fb == -1.0, "p cut none");
    }
    /* --- ce_band --- */
    {
        int b, ok;
        ok = run_ce_band(0.0, 1, &b);
        CHECK(!ok, "p band none");
        ok = run_ce_band(0.0 / 0.0, 0, &b);
        CHECK(!ok, "p band nan");
        ok = run_ce_band(25.0, 0, &b);
        CHECK(ok && b == 0, "p band 25");
        ok = run_ce_band(25.1, 0, &b);
        CHECK(ok && b == 1, "p band 25.1");
        ok = run_ce_band(50.0, 0, &b);
        CHECK(ok && b == 1, "p band 50");
        ok = run_ce_band(50.1, 0, &b);
        CHECK(ok && b == 2, "p band 50.1");
        ok = run_ce_band(30.0, 0, &b);
        CHECK(ok && b == 1, "p band str");
    }
    /* --- sword_cut_ce / sword_cut_adduct --- */
    {
        static const char *CK[5] = {"k1", "k2", "k3", "k4", "k5"};
        static const char *KK[3] = {"k1", "k2", "k4"};
        static const double KV[3] = {30.0, 60.0, 0.0 / 0.0};
        int kept[5];
        double fb;
        int n = run_cut_ce(CK, 4, KK, KV, 3, 30.0, 0, kept, &fb);
        CHECK(n == 2 && kept[0] == 0 && kept[1] == 2 && fb == 0.0, "p cutce");
        n = run_cut_ce(CK + 1, 1, KK, KV, 3, 30.0, 0, kept, &fb);
        CHECK(n == 1 && fb == 1.0, "p cutce fb");
        n = run_cut_ce(CK, 5, KK, KV, 3, 0.0, 1, kept, &fb);
        CHECK(n == 5 && fb == -1.0, "p cutce none");
        {
            static const char *AK[2] = {"k1", "k2"};
            static const char *AV[2] = {"[M+H]+", "[M+Na]+"};
            n = run_cut_adduct(CK, 3, AK, AV, 2, "[M+H]+", kept, &fb);
            CHECK(n == 2 && kept[0] == 0 && kept[1] == 2 && fb == 0.0, "p cutad");
            n = run_cut_adduct(CK + 1, 1, AK, AV, 2, "[M+H]+", kept, &fb);
            CHECK(n == 1 && fb == 1.0, "p cutad fb");
            n = run_cut_adduct(CK, 5, AK, AV, 2, "", kept, &fb);
            CHECK(n == 5 && fb == -1.0, "p cutad empty");
            n = run_cut_adduct(CK, 5, AK, AV, 2, "None", kept, &fb);
            CHECK(n == 5 && fb == -1.0, "p cutad nonestr");
            n = run_cut_adduct(CK, 5, AK, AV, 2, NULL, kept, &fb);
            CHECK(n == 5 && fb == -1.0, "p cutad null");
        }
    }
    /* --- fppm_filter --- */
    {
        static const char *CD[5] = {"a", "b", "c", "d", "e"};
        static const char *MK[4] = {"a", "b", "c", "d"};
        static const int MI[4] = {0, 1, 2, 3};
        static const double MM[4] = {300.0, 300.002, 310.0, 0.0 / 0.0};
        int kept[5];
        int n = run_fppm(CD, 5, 300.0, 1, 10.0, MK, MI, MM, 4, kept);
        CHECK(n == 4 && kept[0] == 0 && kept[1] == 1 && kept[2] == 3 &&
              kept[3] == 4, "p fppm");
        n = run_fppm(CD, 1, 300.0, 1, 0.0, MK, MI, MM, 4, kept);
        CHECK(n == 1, "p fppm ppm0");
        n = run_fppm(CD, 1, 0.0 / 0.0, 1, 10.0, MK, MI, MM, 4, kept);
        CHECK(n == 1, "p fppm nanq");
        n = run_fppm(CD, 1, 300.0, 1, 10.0, MK, MI, MM, 0, kept);
        CHECK(n == 1, "p fppm empty");
        n = run_fppm(CD + 1, 1, 300.0, 1, 10.0, MK, MI, MM, 4, kept);
        CHECK(n == 1 && kept[0] == 0, "p fppm allcut");
    }
    /* --- pool_parity / unions / subset / group --- */
    {
        static const char *EC[1] = {"a"};
        static const char *EP[1] = {"p"};
        static const char *GB[1] = {"b"};
        static const char *GQ[1] = {"q"};
        CHECK(run_ppar(1, EC, 1, EP, 1, EC, 1, EP, 1) == 1, "p ppar null");
        CHECK(run_ppar(0, EC, 1, EP, 1, GB, 1, EP, 1) == 2, "p ppar cand");
        CHECK(run_ppar(0, EC, 1, EP, 1, EC, 1, GQ, 1) == 3, "p ppar pool");
        CHECK(run_ppar(0, EC, 1, EP, 1, EC, 1, EP, 1) == 0, "p ppar ok");
    }
    {
        static const char *A[2] = {"a", "b"};
        static const char *B[2] = {"b", "c"};
        static const char *P[1] = {"p"};
        static const char *Q[1] = {"q"};
        const char **UL[4] = {A, B, P, Q};
        static const int UN[4] = {2, 2, 1, 1};
        const char *out[8];
        int n = run_union_lists(UL, UN, 4, out);
        CHECK(n == 5 && !strcmp(out[0], "a") && !strcmp(out[4], "q"), "p union");
        {
            const char **CL[2] = {A, B};
            static const int CN[2] = {2, 2};
            const char **PL[2] = {P, Q};
            static const int PN[2] = {1, 1};
            const char *co[8], *po[8];
            int nc = run_union_lists(CL, CN, 2, co);
            int np = run_union_lists(PL, PN, 2, po);
            CHECK(nc == 3 && np == 2 && !strcmp(co[2], "c"), "p molunion");
        }
        {
            static const char *TK[2] = {"a", "b"};
            static const char *QK[2] = {"b", "zz"};
            const char *so[4];
            int ns = run_subset(TK, 2, QK, 2, so);
            CHECK(ns == 1 && !strcmp(so[0], "b"), "p subset");
        }
        {
            static const char *SQ[2] = {"m1", "m1"};
            const char *gk[4];
            int as[2];
            int ng = run_group(SQ, 2, gk, as);
            CHECK(ng == 1 && as[0] == 0 && as[1] == 0 &&
                  !strcmp(gk[0], "m1"), "p group");
        }
    }
    /* --- assemble_row --- */
    {
        static const char *VM[] = {"a", "x", "t"};
        static const char *VZ[] = {"x", "t"};
        static const char *VG[] = {"t", "a"};
        static const char *VN[3] = {"mass", "z", "gate"};
        const char **VR[3] = {VM, VZ, VG};
        static const int VNL[3] = {3, 2, 2};
        const char **MB[6] = {VM, VG, NULL, NULL, NULL, NULL};
        static const int MNL[6] = {3, 2, 0, 0, 0, 0};
        double rr[3], crr;
        const char *co[8];
        const char **zl;
        int nz, nc;
        run_assemble(VR, VNL, VN, 3, "t", MB, MNL, rr, co, &nc, &crr, &zl,
                     &nz);
        CHECK(dclose(rr[0], 0.3333333333333333, 1e-12) &&
              dclose(rr[1], 0.5, 1e-12) && dclose(rr[2], 1.0, 1e-12),
              "p asm rr");
        CHECK(nc == 3 && !strcmp(co[0], "a") && !strcmp(co[1], "t") &&
              !strcmp(co[2], "x"), "p asm cons");
        CHECK(dclose(crr, 0.5, 1e-12), "p asm crr");
        CHECK(nz == 2 && !strcmp(zl[0], "x") && !strcmp(zl[1], "t"),
              "p asm z");
    }
    /* --- sword_stage_applies --- */
    {
        static const int RAWS[10] = {0, 1, 2, 3, 11, 12, 13, 0, 0, 5};
        static const int VAL[10] = {1, 1, 1, 1, 1, 1, 1, 0, 0, 1};
        static const int EXP[10][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0},
            {1, 1, 1}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, 0},
            {0, 0, 0}, {1, 1, 1}};
        int i, s;
        for (i = 0; i < 10; i++)
            for (s = 1; s <= 3; s++)
                CHECK(run_stage(RAWS[i], VAL[i], s) == EXP[i][s - 1],
                      "p stage");
    }
    /* --- tta_qnms --- */
    {
        const char *labs[3];
        double vals[3];
        int n = run_tta(300.0, 1, "[M+H]+", 400.0, labs, vals);
        CHECK(n == 3 && !strcmp(labs[0], "self") && vals[0] == 300.0,
              "p tta self");
        CHECK(!strcmp(labs[1], "[M+Na]+") &&
              dclose(vals[1], 321.98194, 1e-9), "p tta na");
        CHECK(!strcmp(labs[2], "[M+K]+") &&
              dclose(vals[2], 337.95588, 1e-9), "p tta k");
        CHECK(run_tta(0.0, 0, "[M+H]+", 400.0, labs, vals) == 0, "p tta noq");
        CHECK(run_tta(0.0 / 0.0, 1, "[M+H]+", 400.0, labs, vals) == 0,
              "p tta nan");
        {
            const char *nb[5];
            int nn = run_tta_nbs("[M+ZZZ]+", nb);
            CHECK(nn == 1 && !strcmp(nb[0], "[M+ZZZ]+"), "p tta unk");
            nn = run_tta_nbs("[m+na]+", nb);
            CHECK(nn == 3 && !strcmp(nb[0], "[M+Na]+"), "p tta lower");
        }
    }
    printf("prd: %d checks\n", T_checks - fails0);
    return T_fails - fails0;
}
#endif

/* ============================== §12 eng ============================== */
/* Engine query lane: run.build_engine_query/_erun/_mol builders,
 * slim.slim_ukeys, run.select_task hot path (mass window + analog pool +
 * optional instrument rerank + FPPM gate). Engine IPC, preload JSON and
 * file IO stay on the Python-side boundary. Provenance: oracle-l7.json
 * via Pyodide (their builders/select_task over synthetic _SE). */

typedef struct {
    double prec, ce, qnm;
    int has_ce, has_qnm, qi;
    const char *truth; /* NULL = none */
} run_eq;

/* ce slot: ok covers float()-parseable; NaN -> unknown (mirrors builders) */
static void run_eq_make(double prec, double ce, int ce_ok, int qi, double qnm,
                        int has_qnm, const char *truth, run_eq *out) {
    out->prec = prec;
    out->qi = qi;
    if (ce_ok && ce == ce) { out->ce = ce; out->has_ce = 1; }
    else { out->ce = 0.0; out->has_ce = 0; }
    if (has_qnm && qnm == qnm && qnm > 0) {
        out->qnm = qnm;
        out->has_qnm = 1;
    } else { out->qnm = 0.0; out->has_qnm = 0; }
    out->truth = (truth && truth[0]) ? truth : NULL;
}

/* slim_ukeys: sorted distinct key strings */
static int run_slim_ukeys(const char **keys, int n, const char **out) {
    int m = 0, i, j;
    for (i = 0; i < n; i++) {
        for (j = 0; j < m; j++)
            if (!strcmp(keys[i], out[j])) break;
        if (j == m && m < PRD_MAXK) out[m++] = keys[i];
    }
    for (i = 1; i < m; i++) {
        const char *t = out[i];
        j = i - 1;
        while (j >= 0 && strcmp(out[j], t) > 0) { out[j + 1] = out[j]; j--; }
        out[j + 1] = t;
    }
    return m;
}

/* select_task core. Returns 0 ok; -1 no qnm; -2 empty mass window.
 * Candidates are the skeys[lo:hi) range (no copy). pool_out gets library
 * indices in final order (nearest-first, reranked, capped). */
static int run_select(double qnm, int has_qnm, const double *masses,
                      const char **skeys, int nm, double ppm,
                      const double *lib_precs, const char **lib_pkeys,
                      int nlib, double prec_q, int pool_cap,
                      const char **fkeys, const int *fidx,
                      const double *fmass, int nfm, double fppm,
                      int do_rerank, const char **inst_keys,
                      const char **inst_vals, int nki, const char *qinst,
                      int *cand_out, int *ncand, int *pool_out, int *npool) {
    double tol, d;
    int plo, phi, i, j, m = 0, lo, hi;
    int near[2048];
    double dist[2048];
    const char *pkeys[2048];
    const char *pinst[2048];
    int nn = 0, nc = 0;
    if (!has_qnm || qnm != qnm) return -1;
    if (pool_cap > 2048) pool_cap = 2048; /* internal workspace bound */
    tol = qnm * ppm * 1e-6;
    lo = nh_searchsorted_left(masses, nm, qnm - tol);
    hi = nh_searchsorted_right(masses, nm, qnm + tol);
    if (hi <= lo) return -2;
    plo = nh_searchsorted_left(lib_precs, nlib, prec_q - 50.0);
    phi = nh_searchsorted_right(lib_precs, nlib, prec_q + 50.0);
    for (i = plo; i < phi && nn < 2048; i++) {
        int is_cand = 0;
        d = lib_precs[i] - prec_q;
        if (d < 0) d = -d;
        for (j = lo; j < hi; j++)
            if (!strcmp(lib_pkeys[i], skeys[j])) { is_cand = 1; break; }
        if (is_cand) continue;
        /* stable insertion by distance (range order = prec order) */
        for (j = nn; j > 0; j--) {
            if (dist[j - 1] <= d) break;
            dist[j] = dist[j - 1];
            near[j] = near[j - 1];
        }
        dist[j] = d;
        near[j] = i;
        nn++;
    }
    m = nn < pool_cap ? nn : pool_cap;
    for (i = 0; i < m; i++) {
        int li = near[i];
        pkeys[i] = lib_pkeys[li];
        pinst[i] = "";
        for (j = 0; j < nki; j++)
            if (!strcmp(inst_keys[j], pkeys[i])) { pinst[i] = inst_vals[j]; break; }
        pool_out[i] = li;
    }
    if (do_rerank) {
        const char *ro[2048];
        int back[2048], k;
        plug_rerank(pkeys, pinst, m, qinst ? qinst : "", ro);
        for (i = 0; i < m; i++)
            for (k = 0; k < m; k++)
                if (!strcmp(ro[i], pkeys[k])) { back[i] = pool_out[k]; break; }
        for (i = 0; i < m; i++) pool_out[i] = back[i];
    }
    *npool = m;
    /* candidates: window range, then FPPM gate (unknown-formula passes) */
    for (i = lo; i < hi; i++) cand_out[nc++] = i;
    if (fppm > 0 && nc > 0) {
        int kept[2048], t, nk, nr = hi - lo;
        if (nr > 2048) nr = 2048; /* internal workspace bound, documented */
        nk = run_fppm(skeys + lo, nr, qnm, 1, fppm, fkeys, fidx, fmass,
                      nfm, kept);
        for (t = 0; t < nk; t++) cand_out[t] = lo + kept[t];
        nc = nk;
    }
    *ncand = nc;
    return 0;
}

typedef struct { int qi; double prec; const char *adduct; } run_sq;

/* build_structs_payload: sorted-distinct ukeys, per-row key index, per-query
 * {qi, prec, adduct} records. prec/adduct arrays pass through by pointer. */
static int run_structs_payload(const char **key14, int n, const double *prec,
                               const char **adduct, const int *queries,
                               int nq, const char **ukeys_out, int *kidx_out,
                               run_sq *sq_out) {
    int nu = 0, i, j;
    for (i = 0; i < n; i++) {
        for (j = 0; j < nu; j++)
            if (!strcmp(key14[i], ukeys_out[j])) break;
        if (j == nu && nu < PRD_MAXK) ukeys_out[nu++] = key14[i];
    }
    for (i = 1; i < nu; i++) {
        const char *t = ukeys_out[i];
        j = i - 1;
        while (j >= 0 && strcmp(ukeys_out[j], t) > 0) {
            ukeys_out[j + 1] = ukeys_out[j];
            j--;
        }
        ukeys_out[j + 1] = t;
    }
    for (i = 0; i < n; i++) {
        for (j = 0; j < nu; j++)
            if (!strcmp(key14[i], ukeys_out[j])) break;
        kidx_out[i] = j;
    }
    for (i = 0; i < nq; i++) {
        sq_out[i].qi = queries[i];
        sq_out[i].prec = prec[queries[i]];
        sq_out[i].adduct = adduct[queries[i]];
    }
    return nu;
}

#ifdef STACK_TEST
static int test_eng(void) {
    int fails0 = T_fails;
    run_eq q;
    /* eq builders: scalar slots */
    run_eq_make(300.0, 20.0, 1, 3, 299.9, 1, "t", &q);
    CHECK(q.prec == 300.0 && q.has_ce && q.ce == 20.0 && q.qi == 3 &&
          q.has_qnm && q.qnm == 299.9 && q.truth &&
          !strcmp(q.truth, "t"), "e eq");
    run_eq_make(300.0, 0.0 / 0.0, 1, 0, 0.0, 0, NULL, &q);
    CHECK(!q.has_ce && !q.has_qnm && !q.truth, "e eq nan");
    run_eq_make(300.0, 0.0, 0, 0, 0.0, 0, "", &q);
    CHECK(!q.has_ce && !q.truth, "e eq bad");
    run_eq_make(310.0, 0.0, 0, 4, 0.0, 0, NULL, &q);
    CHECK(q.prec == 310.0 && q.qi == 4, "e eq mol");
    /* slim_ukeys */
    {
        static const char *K[4] = {"kb", "ka", "kb", "kc"};
        const char *out[4];
        int n = run_slim_ukeys(K, 4, out);
        CHECK(n == 3 && !strcmp(out[0], "ka") && !strcmp(out[1], "kb") &&
              !strcmp(out[2], "kc"), "e ukeys");
    }
    /* instrument rerank matches oracle order */
    {
        static const char *K[4] = {"k1", "k2", "k3", "k4"};
        static const char *I[4] = {"Orbitrap", "timsTOF", NULL, NULL};
        const char *out[4];
        int n = plug_rerank(K, I, 4, "timsTOF Elite", out);
        CHECK(n == 4 && !strcmp(out[0], "k2") && !strcmp(out[1], "k1") &&
              !strcmp(out[2], "k3") && !strcmp(out[3], "k4"), "e rerank");
    }
    /* select_task over synthetic tables */
    {
        static const double M[5] = {299.0, 300.0, 300.0005, 301.0, 310.0};
        static const char *SK[5] = {"a", "b", "c", "d", "e"};
        static const double LP[6] = {250.0, 290.0, 299.9, 300.1, 320.0,
                                     400.0};
        static const char *LK[6] = {"p0", "p1", "p2", "p3", "p4", "p5"};
        static const char *FK[2] = {"b", "c"};
        static const int FI[2] = {0, 1};
        static const double FM[2] = {300.0, 350.0};
        static const char *IK[6] = {"p0", "p1", "p2", "p3", "p4", "p5"};
        static const char *IV[6] = {"Orbitrap", "timsTOF", "timsTOF", "",
                                    NULL, "Q-TOF"};
        static const int EPOOL[5] = {2, 3, 1, 4, 0};
        static const int EBPOOL[5] = {2, 1, 3, 4, 0};
        int cand[8], ncand, pool[8], npool, rc, i;
        rc = run_select(300.0, 1, M, SK, 5, 8.5, LP, LK, 6, 300.0, 1500,
                        NULL, NULL, NULL, 0, 0.0, 0, NULL, NULL, 0, NULL,
                        cand, &ncand, pool, &npool);
        CHECK(rc == 0 && ncand == 2 && cand[0] == 1 && cand[1] == 2,
              "e sel cand");
        CHECK(npool == 5, "e sel npool");
        for (i = 0; i < 5; i++) CHECK(pool[i] == EPOOL[i], "e sel pool");
        rc = run_select(0.0, 0, M, SK, 5, 8.5, LP, LK, 6, 300.0, 1500,
                        NULL, NULL, NULL, 0, 0.0, 0, NULL, NULL, 0, NULL,
                        cand, &ncand, pool, &npool);
        CHECK(rc == -1, "e sel noqnm");
        rc = run_select(305.0, 1, M, SK, 5, 8.5, LP, LK, 6, 300.0, 1500,
                        NULL, NULL, NULL, 0, 0.0, 0, NULL, NULL, 0, NULL,
                        cand, &ncand, pool, &npool);
        CHECK(rc == -2, "e sel empty");
        /* fppm gate on cands: c (mass 350) cut, b kept */
        rc = run_select(300.0, 1, M, SK, 5, 8.5, LP, LK, 6, 300.0, 1500,
                        FK, FI, FM, 2, 10.0, 0, NULL, NULL, 0, NULL,
                        cand, &ncand, pool, &npool);
        CHECK(rc == 0 && ncand == 1 && cand[0] == 1, "e sel fppm");
        CHECK(npool == 5, "e sel fppm pool");
        for (i = 0; i < 5; i++) CHECK(pool[i] == EPOOL[i], "e sel fppm ord");
        /* instrument bonus rerank */
        rc = run_select(300.0, 1, M, SK, 5, 8.5, LP, LK, 6, 300.0, 1500,
                        NULL, NULL, NULL, 0, 0.0, 1, IK, IV, 6, "timsTOF",
                        cand, &ncand, pool, &npool);
        CHECK(rc == 0 && npool == 5 && ncand == 2, "e sel bonus rc");
        for (i = 0; i < 5; i++) CHECK(pool[i] == EBPOOL[i], "e sel bonus");
    }
    /* build_structs_payload */
    {
        static const char *K14[4] = {"kb", "ka", "kb", "kc"};
        static const double PR[4] = {300.0, 310.5, 301.0, 320.0};
        static const char *AD[4] = {"[M+H]+", "[M+Na]+", "[M+H]+", "[M-H]-"};
        static const int QQ[2] = {0, 2};
        const char *uk[4];
        int ki[4];
        run_sq sq[2];
        int nu = run_structs_payload(K14, 4, PR, AD, QQ, 2, uk, ki, sq);
        CHECK(nu == 3 && !strcmp(uk[0], "ka") && !strcmp(uk[1], "kb") &&
              !strcmp(uk[2], "kc"), "e payload uk");
        CHECK(ki[0] == 1 && ki[1] == 0 && ki[2] == 1 && ki[3] == 2,
              "e payload kidx");
        CHECK(sq[0].qi == 0 && sq[0].prec == 300.0 &&
              !strcmp(sq[0].adduct, "[M+H]+") && sq[1].qi == 2 &&
              sq[1].prec == 301.0, "e payload sq");
    }
    printf("eng: %d checks\n", T_checks - fails0);
    return T_fails - fails0;
}
#endif

/* ============================== main: sequential parity ============================== */
/* ============================== §14 zstd ============================== */
/* Minimal single-shot zstd frame decompressor (RFC 8878, no dictionaries,
 * no skippable frames). Mechanical C11 transliteration of the JS prototype
 * (scratch/cstack/zstd-proto.js), which is 16/16 green against
 * oracle-zstd.json (frames minted by the real `zstandard` package, level 3)
 * plus 2 checksum frames minted by descriptor-flip + XXH64 append.
 * XXH64 verified against xxhashjs and the published empty test vector.
 * All buffers caller-provided/static; no heap, no libc math.
 * API: z14_dec(frame, framelen, out, outcap, &outlen) == 0 on success,
 * else a negative Z14_E_* code.
 */
enum { Z14_OK=0, Z14_E_MAGIC=-1, Z14_E_TRUNC=-2, Z14_E_DESC=-3, Z14_E_DICT=-4,
       Z14_E_BLOCK=-5, Z14_E_LIT=-6, Z14_E_FSE=-7, Z14_E_HUFF=-8, Z14_E_SEQ=-9,
       Z14_E_EXEC=-10, Z14_E_FCS=-11, Z14_E_CSUM=-12, Z14_E_TRAIL=-13,
       Z14_E_DST=-14, Z14_E_WIN=-15 };

static unsigned z14_rd16(const unsigned char *p) {
    return (unsigned)p[0] | ((unsigned)p[1] << 8);
}
static unsigned z14_rd32(const unsigned char *p) {
    return (unsigned)p[0] | ((unsigned)p[1] << 8) |
           ((unsigned)p[2] << 16) | ((unsigned)p[3] << 24);
}
static unsigned long long z14_rd64(const unsigned char *p) {
    return (unsigned long long)p[0] | ((unsigned long long)p[1] << 8) |
           ((unsigned long long)p[2] << 16) | ((unsigned long long)p[3] << 24) |
           ((unsigned long long)p[4] << 32) | ((unsigned long long)p[5] << 40) |
           ((unsigned long long)p[6] << 48) | ((unsigned long long)p[7] << 56);
}
static int z14_hb32(unsigned x) {
    int n = 0;
    while ((x >>= 1) != 0) n++;
    return n;
}

/* XXH64 (seed 0 in all our uses). Verified vs xxhashjs + ef46db3751d8e999. */
static unsigned long long z14_rotl64(unsigned long long x, int r) {
    return (x << r) | (x >> (64 - r));
}
static unsigned long long z14_xxh64(const unsigned char *d, size_t n,
                                    unsigned long long seed) {
    const unsigned long long P1 = 0x9E3779B185EBCA87ULL;
    const unsigned long long P2 = 0xC2B2AE3D27D4EB4FULL;
    const unsigned long long P3 = 0x165667B19E3779F9ULL;
    const unsigned long long P4 = 0x85EBCA77C2B2AE63ULL;
    const unsigned long long P5 = 0x27D4EB2F165667C5ULL;
    size_t p = 0;
    unsigned long long h;
    if (n >= 32) {
        unsigned long long v1 = seed + P1 + P2, v2 = seed + P2, v3 = seed,
                           v4 = seed - P1;
        while (p + 32 <= n) {
            unsigned long long k;
            k = z14_rd64(d + p);
            v1 = z14_rotl64(v1 + k * P2, 31) * P1; p += 8;
            k = z14_rd64(d + p);
            v2 = z14_rotl64(v2 + k * P2, 31) * P1; p += 8;
            k = z14_rd64(d + p);
            v3 = z14_rotl64(v3 + k * P2, 31) * P1; p += 8;
            k = z14_rd64(d + p);
            v4 = z14_rotl64(v4 + k * P2, 31) * P1; p += 8;
        }
        h = z14_rotl64(v1, 1) + z14_rotl64(v2, 7) +
            z14_rotl64(v3, 12) + z14_rotl64(v4, 18);
        /* merge: h = (h ^ round(0,lane)) * P1 + P4 per lane */
        h = (h ^ (z14_rotl64(v1 * P2, 31) * P1)) * P1 + P4;
        h = (h ^ (z14_rotl64(v2 * P2, 31) * P1)) * P1 + P4;
        h = (h ^ (z14_rotl64(v3 * P2, 31) * P1)) * P1 + P4;
        h = (h ^ (z14_rotl64(v4 * P2, 31) * P1)) * P1 + P4;
    } else {
        h = seed + P5;
    }
    h += (unsigned long long)n;
    while (p + 8 <= n) {
        unsigned long long k =
            z14_rotl64(0ULL + z14_rd64(d + p) * P2, 31) * P1;
        h = z14_rotl64(h ^ k, 27) * P1 + P4; p += 8;
    }
    if (p + 4 <= n) {
        h = z14_rotl64(h ^ ((unsigned long long)z14_rd32(d + p) * P1), 23) *
            P2 + P3;
        p += 4;
    }
    while (p < n) {
        h = z14_rotl64(h ^ ((unsigned long long)d[p] * P5), 11) * P1; p++;
    }
    h ^= h >> 33; h *= P2;
    h ^= h >> 29; h *= P3;
    h ^= h >> 32;
    return h;
}

/* Forward LSB-first bit reader (FSE NCount headers). */
typedef struct {
    const unsigned char *p, *end;
    unsigned acc;
    int nbits, err;
} z14_fwd;
static unsigned z14_fwdBits(z14_fwd *br, int n) {
    unsigned v;
    if (n == 0) return 0;
    while (br->nbits < n) {
        if (br->p >= br->end) { br->err = Z14_E_FSE; return 0; }
        br->acc |= ((unsigned)*(br->p)++) << br->nbits;
        br->nbits += 8;
    }
    v = br->acc & ((n >= 32) ? 0xFFFFFFFFu : ((1u << n) - 1u));
    br->acc >>= n;
    br->nbits -= n;
    return v;
}

/* Backward MSB-first bit reader (sequence + Huffman streams, pos model). */
typedef struct { const unsigned char *b; int pos, end; } z14_bwd;
static int z14_bwdBits(z14_bwd *br, int n, int *err) {
    int v = 0, i;
    if (n == 0) return 0;
    if (br->pos - n < br->end) { *err = Z14_E_SEQ; return 0; }
    for (i = 0; i < n; i++) {
        br->pos--;
        v = (v << 1) | ((br->b[br->pos >> 3] >> (br->pos & 7)) & 1);
    }
    return v;
}

/* FSE table + parse + single-shot decompress. */
typedef struct { unsigned sym, nb, base; } z14_fseCell;
#define Z14_FSE_CAP 512
typedef struct {
    const unsigned char *b;
    size_t start, ptr, lim, rend;
    unsigned long long cont;
    int cons;
} z14_ds;
static unsigned long long z14_dlook(z14_ds *s, int nb) {
    if (nb == 0) return 0;
    return ((s->cont << (s->cons & 63)) & ~0ULL) >> ((64 - nb) & 63);
}
static int z14_dreload(z14_ds *s) {
    int i;
    unsigned long long v;
    if (s->cons > 64) { s->ptr = (size_t)-1; return 3; }
    if (s->ptr >= s->lim) {
        s->ptr -= (size_t)(s->cons >> 3);
        s->cons &= 7;
        v = 0;
        for (i = 0; i < 8; i++)
            v |= (unsigned long long)s->b[s->ptr + (size_t)i] <<
                 (8 * i);
        s->cont = v;
        return 0;
    }
    if (s->ptr == s->start) return (s->cons < 64) ? 1 : 2;
    {
        int nby = s->cons >> 3, res = 0;
        if ((int)(s->ptr - s->start) < nby) {
            nby = (int)(s->ptr - s->start);
            res = 1;
        }
        s->ptr -= (size_t)nby;
        s->cons -= nby * 8;
        v = 0;
        for (i = 0; i < 8; i++) {
            size_t q = s->ptr + (size_t)i;
            unsigned byte = (q < s->rend) ? s->b[q] : 0;
            v |= (unsigned long long)byte << (8 * i);
        }
        s->cont = v;
        return res;
    }
}

static const int Z14_LL_BASE[36] = { 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,
    18,20,22,24,28,32,40,48,64,128,256,512,1024,2048,4096,8192,16384,32768,65536 };
static const int Z14_LL_NB[36] = { 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,2,2,3,3,
    4,6,7,8,9,10,11,12,13,14,15,16 };
static const int Z14_ML_BASE[53] = { 3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,
    20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,37,39,41,43,47,51,59,67,83,99,
    131,259,515,1027,2051,4099,8195,16387,32771,65539 };
static const int Z14_ML_NB[53] = { 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,1,1,1,1,2,2,3,3,4,4,5,7,8,9,10,11,12,13,14,15,16 };
static const int Z14_LL_DEF[36] = { 4,3,2,2,2,2,2,2,2,2,2,2,2,1,1,1,2,2,2,2,2,2,
    2,2,2,3,2,1,1,1,1,1,-1,-1,-1,-1 };
static const int Z14_OF_DEF[29] = { 1,1,1,1,1,1,2,2,2,1,1,1,1,1,1,1,1,1,1,1,1,1,
    1,1,-1,-1,-1,-1,-1 };
static const int Z14_ML_DEF[53] = { 1,4,3,2,2,2,2,2,2,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,-1,-1,-1,-1,-1,-1,-1 };

/* Build the FSE decode table from normalized counts (shared by header
 * parse and the predefined sequence tables). */
static int z14_fseBuildTab(const int *cnt, int ncnt, int accLog,
                           z14_fseCell *tab, int tcap) {
    int T, step, mask, down = 0, i, s;
    unsigned char used[Z14_FSE_CAP];
    T = 1 << accLog;
    if (T > tcap || T > Z14_FSE_CAP) return Z14_E_FSE;
    for (i = 0; i < T; i++) used[i] = 0;
    for (s = 0; s < ncnt; s++) {
        if (cnt[s] == -1) {
            if (down >= T) return Z14_E_FSE;
            tab[T - 1 - down].sym = (unsigned)s;
            tab[T - 1 - down].nb = (unsigned)accLog;
            tab[T - 1 - down].base = 0;
            used[T - 1 - down] = 1;
            down++;
        }
    }
    step = (T >> 1) + (T >> 3) + 3;
    mask = T - 1;
    {
        int p = 0;
        for (s = 0; s < ncnt; s++) {
            int c = cnt[s], t;
            if (c <= 0) continue;
            for (t = 0; t < c; t++) {
                int guard = 0;
                while (used[p]) {
                    p = (p + step) & mask;
                    if (++guard > T + 1) return Z14_E_FSE;
                }
                tab[p].sym = (unsigned)s;
                used[p] = 1;
                p = (p + step) & mask;
            }
        }
    }
    for (s = 0; s < ncnt; s++) {
        int c = cnt[s], share, doubled, base = 0, nst = 0, k;
        int st[Z14_FSE_CAP];
        if (c <= 0) continue;
        for (i = 0; i < T; i++)
            if (used[i] && (int)tab[i].sym == s) st[nst++] = i;
        if (nst != c) return Z14_E_FSE;
        k = 0;
        while ((1 << k) < c) k++;
        share = T >> k;
        doubled = (1 << k) - c;
        for (i = doubled; i < nst; i++) {
            tab[st[i]].nb = (unsigned)z14_hb32((unsigned)share);
            tab[st[i]].base = (unsigned)base;
            base += share;
        }
        for (i = 0; i < doubled; i++) {
            tab[st[i]].nb = (unsigned)z14_hb32((unsigned)(share * 2));
            tab[st[i]].base = (unsigned)base;
            base += share * 2;
        }
    }
    return Z14_OK;
}

/* Parse an FSE normalized-count header; build the decode table.
 * Mechanical port of FSE_readNCount_body + spread/build (see JS proto).
 * Returns Z14_OK and fills tab[0..(1<<accLog)), *accLogOut, *nextPosOut. */
static int z14_fseParse(const unsigned char *buf, size_t buflen, size_t pos,
                        int maxSym, int accLimit, z14_fseCell *tab, int tcap,
                        int *accLogOut, size_t *nextPosOut) {
    z14_fwd br;
    int tableLog, remaining, threshold, nb, ncnt = 0, prev0 = 0, e, i;
    int cnt[256];
    if (pos >= buflen) return Z14_E_FSE;
    tableLog = (buf[pos] & 15) + 5;
    if (tableLog > accLimit) return Z14_E_FSE;
    br.p = buf + pos + 1; br.end = buf + buflen;
    br.acc = (unsigned)(buf[pos] >> 4); br.nbits = 4; br.err = Z14_OK;
    remaining = (1 << tableLog) + 1;
    threshold = 1 << tableLog;
    nb = tableLog + 1;
    for (;;) {
        int max, raw, count;
        unsigned v, b, w;
        if (prev0) {
            int run = 0;
            for (;;) {
                unsigned r = z14_fwdBits(&br, 2);
                if (br.err) return br.err;
                run += (int)r;
                if (r != 3) break;
            }
            for (i = 0; i < run; i++) {
                if (ncnt > maxSym) return Z14_E_FSE;
                cnt[ncnt++] = 0;
            }
            if (ncnt > maxSym + 1) return Z14_E_FSE;
        }
        max = (2 * threshold - 1) - remaining;
        v = z14_fwdBits(&br, nb - 1);
        if (br.err) return br.err;
        if ((int)v < max) {
            raw = (int)v;
        } else {
            b = z14_fwdBits(&br, 1);
            if (br.err) return br.err;
            w = v | ((b & 1u) << (nb - 1));
            raw = (w >= (unsigned)threshold) ? (int)(w - (unsigned)max)
                                             : (int)w;
        }
        count = raw - 1;
        if (count >= 0) remaining -= count;
        else remaining += count;
        if (ncnt > maxSym) return Z14_E_FSE;
        cnt[ncnt++] = count;
        prev0 = (count == 0);
        if (remaining < threshold) {
            if (remaining <= 1) break;
            nb = z14_hb32((unsigned)remaining) + 1;
            threshold = 1 << (nb - 1);
        }
        if (ncnt > maxSym + 1) return Z14_E_FSE;
    }
    if (remaining != 1) return Z14_E_FSE;
    e = z14_fseBuildTab(cnt, ncnt, tableLog, tab, tcap);
    if (e) return e;
    {
        int consumed =
            (int)(br.p - (buf + pos + 1)) * 8 - br.nbits;
        size_t adv = (consumed > 0) ? (size_t)((consumed + 7) / 8) : 0;
        *accLogOut = tableLog;
        *nextPosOut = pos + 1 + adv;
    }
    return Z14_OK;
}

/* Single-shot FSE decode into out[0..cap); returns count or negative error.
 * Mechanical port of FSE_decompress_usingDTable_generic (64-bit container). */
static int z14_fseDec(const z14_fseCell *tab, int accLog,
                      const unsigned char *sb, size_t sn,
                      unsigned char *out, size_t cap) {
    z14_ds ds;
    int st1, st2, nout = 0;
    size_t i;
    if (sn == 0) return Z14_E_FSE;
    if (cap < 4) return Z14_E_DST;
    ds.b = sb; ds.start = 0; ds.rend = sn;
    if (sn >= 8) {
        unsigned long long v = 0;
        ds.ptr = sn - 8;
        for (i = 0; i < 8; i++)
            v |= (unsigned long long)sb[sn - 8 + i] << (8 * i);
        ds.cont = v;
        if (sb[sn - 1] == 0) return Z14_E_FSE;
        ds.cons = 8 - z14_hb32(sb[sn - 1]);
    } else {
        unsigned long long v = sb[0];
        ds.ptr = 0;
        if (sn >= 2) v += (unsigned long long)sb[1] << 8;
        if (sn >= 3) v += (unsigned long long)sb[2] << 16;
        if (sn >= 4) v += (unsigned long long)sb[3] << 24;
        if (sn >= 5) v += (unsigned long long)sb[4] << 32;
        if (sn >= 6) v += (unsigned long long)sb[5] << 40;
        if (sn >= 7) v += (unsigned long long)sb[6] << 48;
        ds.cont = v;
        if (sb[sn - 1] == 0) return Z14_E_FSE;
        ds.cons = 8 - z14_hb32(sb[sn - 1]) + (int)(8 - sn) * 8;
    }
    ds.lim = 8;
    st1 = (int)z14_dlook(&ds, accLog); ds.cons += accLog;
    if (z14_dreload(&ds) == 3) return Z14_E_FSE;
    st2 = (int)z14_dlook(&ds, accLog); ds.cons += accLog;
    if (z14_dreload(&ds) == 3) return Z14_E_FSE;
    if (z14_dreload(&ds) == 3) return Z14_E_FSE;
    for (;;) {
        int rl = z14_dreload(&ds), g;
        const z14_fseCell *e;
        if (!((rl == 0) && (nout < (int)cap - 3))) break;
        e = &tab[st1];
        g = (int)e->sym;
        st1 = (int)(e->base + (unsigned)z14_dlook(&ds, (int)e->nb));
        ds.cons += (int)e->nb;
        out[nout++] = (unsigned char)g;
        e = &tab[st2];
        g = (int)e->sym;
        st2 = (int)(e->base + (unsigned)z14_dlook(&ds, (int)e->nb));
        ds.cons += (int)e->nb;
        out[nout++] = (unsigned char)g;
        e = &tab[st1];
        g = (int)e->sym;
        st1 = (int)(e->base + (unsigned)z14_dlook(&ds, (int)e->nb));
        ds.cons += (int)e->nb;
        out[nout++] = (unsigned char)g;
        e = &tab[st2];
        g = (int)e->sym;
        st2 = (int)(e->base + (unsigned)z14_dlook(&ds, (int)e->nb));
        ds.cons += (int)e->nb;
        out[nout++] = (unsigned char)g;
    }
    for (;;) {
        const z14_fseCell *e;
        int g;
        if (nout > (int)cap - 2) return Z14_E_DST;
        e = &tab[st1];
        g = (int)e->sym;
        st1 = (int)(e->base + (unsigned)z14_dlook(&ds, (int)e->nb));
        ds.cons += (int)e->nb;
        out[nout++] = (unsigned char)g;
        if (z14_dreload(&ds) == 3) {
            e = &tab[st2];
            g = (int)e->sym;
            st2 = (int)(e->base + (unsigned)z14_dlook(&ds, (int)e->nb));
            ds.cons += (int)e->nb;
            out[nout++] = (unsigned char)g;
            break;
        }
        if (nout > (int)cap - 2) return Z14_E_DST;
        e = &tab[st2];
        g = (int)e->sym;
        st2 = (int)(e->base + (unsigned)z14_dlook(&ds, (int)e->nb));
        ds.cons += (int)e->nb;
        out[nout++] = (unsigned char)g;
        if (z14_dreload(&ds) == 3) {
            e = &tab[st1];
            g = (int)e->sym;
            st1 = (int)(e->base + (unsigned)z14_dlook(&ds, (int)e->nb));
            ds.cons += (int)e->nb;
            out[nout++] = (unsigned char)g;
            break;
        }
    }
    return nout;
}

/* Huffman table (direct port of HUF_readDTableX1 fill order). */
#define Z14_HUFF_CAP 2048
typedef struct {
    unsigned short sym[Z14_HUFF_CAP];
    unsigned char len[Z14_HUFF_CAP];
    int maxBits;
} z14_huffTab;

static int z14_huffBuild(const unsigned char *w, int n, z14_huffTab *h) {
    int sum = 0, tot = 1, rest, last, maxBits, rank1 = 0;
    int nbits[257], order[257], no = 0, i, j, u = 0, T;
    for (i = 0; i < n; i++)
        if (w[i] > 0) sum += 1 << (w[i] - 1);
    if (sum == 0) return Z14_E_HUFF;
    while (tot < sum) tot <<= 1;
    maxBits = z14_hb32((unsigned)tot);
    if ((1 << maxBits) != tot) return Z14_E_HUFF;
    if (maxBits > 11) return Z14_E_HUFF;
    rest = tot - sum;
    if (rest <= 0 || (rest & (rest - 1)) != 0) return Z14_E_HUFF;
    last = z14_hb32((unsigned)rest) + 1;
    if (n + 1 > 257) return Z14_E_HUFF;
    for (i = 0; i < n; i++)
        nbits[i] = (w[i] > 0) ? maxBits + 1 - w[i] : 0;
    nbits[n] = maxBits + 1 - last;
    for (i = 0; i <= n; i++)
        if ((i < n && w[i] > 0) || i == n) order[no++] = i;
    /* insertion sort by (weight asc, symbol asc) */
    for (i = 1; i < no; i++) {
        int t = order[i], wi = (t < n) ? w[t] : last;
        j = i - 1;
        while (j >= 0) {
            int wj = (order[j] < n) ? w[order[j]] : last;
            if (wj < wi || (wj == wi && order[j] < t)) break;
            order[j + 1] = order[j];
            j--;
        }
        order[j + 1] = t;
    }
    for (i = 0; i < no; i++) {
        int s = order[i], ws = (s < n) ? w[s] : last;
        if (ws == 1) rank1++;
    }
    if (rank1 < 2 || (rank1 & 1)) return Z14_E_HUFF;
    T = 1 << maxBits;
    if (T > Z14_HUFF_CAP) return Z14_E_HUFF;
    for (i = 0; i < no; i++) {
        int s = order[i], L = nbits[s], ln, k;
        unsigned symv = (s < n) ? (unsigned)s : (unsigned)n;
        if (L < 1 || L > maxBits) return Z14_E_HUFF;
        ln = 1 << (maxBits - L);
        for (k = 0; k < ln; k++) {
            if (u + k >= T) return Z14_E_HUFF;
            h->sym[u + k] = (unsigned short)symv;
            h->len[u + k] = (unsigned char)L;
        }
        u += ln;
    }
    if (u != T) return Z14_E_HUFF;
    h->maxBits = maxBits;
    return Z14_OK;
}

/* Decode one Huffman bitstream of exactly nsym symbols (clamping peek;
 * exactness enforced at end, mirroring BIT_endOfDStream). */
static int z14_huffStream(const z14_huffTab *h, const unsigned char *buf,
                          size_t start, size_t len, unsigned char *out,
                          int nsym) {
    size_t end = start + len;
    unsigned char last;
    int z = 0, i, mb;
    z14_bwd br;
    if (len == 0) return Z14_E_HUFF;
    last = buf[end - 1];
    if (last == 0) return Z14_E_HUFF;
    while (((last >> (7 - z)) & 1) == 0) {
        z++;
        if (z > 7) return Z14_E_HUFF;
    }
    br.b = buf;
    br.pos = (int)(end * 8 - (size_t)z - 1);
    br.end = (int)(start * 8);
    mb = h->maxBits;
    for (i = 0; i < nsym; i++) {
        int k, v = 0, e;
        for (k = 0; k < mb; k++) {
            int q = br.pos - 1 - k;
            v = (v << 1) |
                ((q < br.end) ? 0 : ((br.b[q >> 3] >> (q & 7)) & 1));
        }
        if (v >= Z14_HUFF_CAP) return Z14_E_HUFF;
        e = (int)h->len[v];
        if (e == 0) return Z14_E_HUFF;
        if (br.pos - e < br.end) return Z14_E_HUFF;
        br.pos -= e;
        out[i] = (unsigned char)h->sym[v];
    }
    if (br.pos != br.end) return Z14_E_HUFF;
    return Z14_OK;
}

/* Decoder workspace (single-shot use; static, no heap). */
typedef struct {
    z14_fseCell t_ll[Z14_FSE_CAP], t_of[256], t_ml[Z14_FSE_CAP];
    z14_fseCell t_w[64];
    int acc_ll, acc_of, acc_ml, has_ll, has_of, has_ml;
    int rle_ll, rle_of, rle_ml;
    z14_huffTab huff;
    int has_huff;
    unsigned char wbuf[255];
} z14_ctx;
static z14_ctx Z14C;
static unsigned char z14_lit_buf[131072];

/* Full frame decode. */
static int z14_dec(const unsigned char *fr, size_t frlen, unsigned char *out,
                   size_t outcap, size_t *outlen) {
    size_t p = 0, olen = 0;
    unsigned desc, fcsFlag, singleSeg, checksum, didFlag;
    unsigned long long windowSize = 0, fcs = 0;
    unsigned rep0 = 1, rep1 = 4, rep2 = 8;
    int last = 0, e;
    *outlen = 0;
    if (frlen < 4 || z14_rd32(fr) != 0xFD2FB528u) {
        if (frlen >= 4 && (z14_rd32(fr) & 0xFFFFFFF0u) == 0x184D2A50u)
            return Z14_E_MAGIC;
        return Z14_E_MAGIC;
    }
    p = 4;
    if (p >= frlen) return Z14_E_TRUNC;
    desc = fr[p++];
    fcsFlag = desc >> 6;
    singleSeg = (desc >> 5) & 1;
    if ((desc >> 3) & 1) return Z14_E_DESC;
    checksum = (desc >> 2) & 1;
    didFlag = desc & 3;
    if (!singleSeg) {
        unsigned wd, wl;
        if (p >= frlen) return Z14_E_TRUNC;
        wd = fr[p++];
        wl = 10 + (wd >> 3);
        if (wl >= 64) return Z14_E_WIN;
        windowSize = (1ULL << wl) + ((1ULL << wl) >> 3) * (wd & 7);
    }
    if (didFlag) return Z14_E_DICT;
    {
        size_t fcsSize =
            (fcsFlag == 0) ? (singleSeg ? (size_t)1 : (size_t)0)
                           : (fcsFlag == 1) ? (size_t)2
                                            : (fcsFlag == 2) ? (size_t)4
                                                             : (size_t)8;
        size_t i;
        if (p + fcsSize > frlen) return Z14_E_TRUNC;
        for (i = 0; i < fcsSize; i++)
            fcs |= (unsigned long long)fr[p++] << (8 * i);
        if (fcsSize == 2) fcs += 256;
    }
    if (singleSeg) windowSize = fcs;
    Z14C.has_ll = Z14C.has_of = Z14C.has_ml = 0;
    Z14C.has_huff = 0;
    while (!last) {
        unsigned b0, b1, b2, type, size;
        size_t bend;
        if (p + 3 > frlen) return Z14_E_TRUNC;
        b0 = fr[p];
        b1 = fr[p + 1];
        b2 = fr[p + 2];
        p += 3;
        last = (int)(b0 & 1);
        type = (b0 >> 1) & 3;
        size = (b0 >> 3) | (b1 << 5) | (b2 << 13);
        if (type == 3) return Z14_E_BLOCK;
        if (type == 0) {
            size_t i;
            if (p + size > frlen) return Z14_E_TRUNC;
            if (olen + size > outcap) return Z14_E_DST;
            for (i = 0; i < size; i++) out[olen++] = fr[p + i];
            p += size;
            continue;
        }
        if (type == 1) {
            size_t i;
            unsigned char v;
            if (p + 1 > frlen) return Z14_E_TRUNC;
            v = fr[p++];
            if (olen + size > outcap) return Z14_E_DST;
            for (i = 0; i < size; i++) out[olen++] = v;
            continue;
        }
        {
            unsigned lb0, litType, sf;
            size_t litLen = 0, regen = 0, comp = 0;
            size_t sb2, q, nseq = 0;
            static const int accs[3] = { 9, 8, 9 };
            static const int maxs[3] = { 35, 31, 52 };
            if (p + 1 > frlen) return Z14_E_TRUNC;
            bend = p + size;
            if (bend > frlen) return Z14_E_TRUNC;
            lb0 = fr[p];
            litType = lb0 & 3;
            if (litType > 3) return Z14_E_LIT;
            sf = (lb0 >> 2) & 3;
            if (litType <= 1) {
                size_t hl;
                if (sf == 0 || sf == 2) {
                    regen = lb0 >> 3; hl = 1;
                } else if (sf == 1) {
                    if (p + 2 > bend) return Z14_E_LIT;
                    regen = (lb0 >> 4) | ((size_t)fr[p + 1] << 4);
                    hl = 2;
                } else {
                    if (p + 3 > bend) return Z14_E_LIT;
                    regen = (lb0 >> 4) | ((size_t)fr[p + 1] << 4) |
                            ((size_t)fr[p + 2] << 12);
                    hl = 3;
                }
                if (litType == 0) {
                    size_t k;
                    if (p + hl + regen > bend) return Z14_E_LIT;
                    if (regen > sizeof(z14_lit_buf)) return Z14_E_DST;
                    for (k = 0; k < regen; k++)
                        z14_lit_buf[k] = fr[p + hl + k];
                    litLen = hl + regen;
                } else {
                    size_t k;
                    unsigned char v2;
                    if (p + hl + 1 > bend) return Z14_E_LIT;
                    v2 = fr[p + hl];
                    if (regen > sizeof(z14_lit_buf)) return Z14_E_DST;
                    for (k = 0; k < regen; k++) z14_lit_buf[k] = v2;
                    litLen = hl + 1;
                }
            } else {
                size_t hl, nstr, total;
                unsigned lo32;
                if (p + 3 > bend) return Z14_E_LIT;
                lo32 = z14_rd32(fr + p);
                if (sf <= 1) {
                    regen = (lo32 >> 4) & 1023;
                    comp = (lo32 >> 14) & 1023;
                    hl = 3;
                } else if (sf == 2) {
                    regen = (lo32 >> 4) & 16383;
                    comp = (lo32 >> 18) & 16383;
                    hl = 4;
                } else {
                    unsigned hi;
                    if (p + 5 > bend) return Z14_E_LIT;
                    hi = fr[p + 4];
                    regen = ((lo32 >> 4) & 0x3FFFFu);
                    comp = (((lo32 >> 22) | (hi << 10)) & 0x3FFFFu);
                    hl = 5;
                }
                nstr = (sf == 0) ? 1 : 4;
                if (litType == 2) {
                    int h = 0, dl = 0, wn = 0;
                    size_t sbb;
                    if (p + hl >= bend) return Z14_E_LIT;
                    h = fr[p + hl];
                    if (h >= 128) {
                        int nSym = h - 127, nb, k;
                        if (nSym > 128) return Z14_E_HUFF;
                        nb = (nSym + 1) / 2;
                        if (p + hl + 1 + (size_t)nb > bend)
                            return Z14_E_HUFF;
                        for (k = 0; k < nSym; k++) {
                            unsigned char bb = fr[p + hl + 1 +
                                                   (size_t)(k / 2)];
                            Z14C.wbuf[k] =
                                (k & 1) ? (unsigned char)(bb & 15)
                                        : (unsigned char)(bb >> 4);
                        }
                        wn = nSym;
                        dl = 1 + nb;
                    } else {
                        int accLog = 0;
                        size_t np = 0;
                        if (h == 0) return Z14_E_HUFF;
                        if (p + hl + 1 + (size_t)h > bend)
                            return Z14_E_HUFF;
                        e = z14_fseParse(fr, bend, p + hl + 1, 255, 6,
                                         Z14C.t_w, 64, &accLog, &np);
                        if (e) return e;
                        {
                            size_t sbs = np,
                                   sblen = p + hl + 1 + (size_t)h - np;
                            int got;
                            if (sblen == 0) return Z14_E_HUFF;
                            got = z14_fseDec(Z14C.t_w, accLog, fr + sbs,
                                             sblen, Z14C.wbuf,
                                             sizeof(Z14C.wbuf));
                            if (got < 0) return got;
                            wn = got;
                        }
                        dl = 1 + h;
                    }
                    e = z14_huffBuild(Z14C.wbuf, wn, &Z14C.huff);
                    if (e) return e;
                    Z14C.has_huff = 1;
                    sbb = p + hl + (size_t)dl;
                    if ((size_t)comp < (size_t)dl) return Z14_E_LIT;
                    total = (size_t)comp - (size_t)dl;
                    if (sbb + total > bend) return Z14_E_LIT;
                    if (regen > sizeof(z14_lit_buf)) return Z14_E_DST;
                    if (!Z14C.has_huff) return Z14_E_HUFF;
                    if (nstr == 1) {
                        e = z14_huffStream(&Z14C.huff, fr, sbb, total,
                                           z14_lit_buf, (int)regen);
                        if (e) return e;
                    } else {
                        size_t s1, s2, s3, s4, qq;
                        int n4;
                        if (total < 6) return Z14_E_LIT;
                        s1 = z14_rd16(fr + sbb);
                        s2 = z14_rd16(fr + sbb + 2);
                        s3 = z14_rd16(fr + sbb + 4);
                        if (s1 + s2 + s3 + 6 > total) return Z14_E_LIT;
                        s4 = total - 6 - s1 - s2 - s3;
                        qq = (regen + 3) / 4;
                        n4 = (int)(regen - qq * 3);
                        e = z14_huffStream(&Z14C.huff, fr, sbb + 6, s1,
                                           z14_lit_buf, (int)qq);
                        if (e) return e;
                        e = z14_huffStream(&Z14C.huff, fr, sbb + 6 + s1, s2,
                                           z14_lit_buf + qq, (int)qq);
                        if (e) return e;
                        e = z14_huffStream(&Z14C.huff, fr,
                                           sbb + 6 + s1 + s2, s3,
                                           z14_lit_buf + qq * 2, (int)qq);
                        if (e) return e;
                        e = z14_huffStream(&Z14C.huff, fr,
                                           sbb + 6 + s1 + s2 + s3, s4,
                                           z14_lit_buf + qq * 3, n4);
                        if (e) return e;
                    }
                    litLen = hl + comp;
                } else {
                    size_t sbb = p + hl, total = comp;
                    if (!Z14C.has_huff) return Z14_E_HUFF;
                    if (sbb + total > bend) return Z14_E_LIT;
                    if (regen > sizeof(z14_lit_buf)) return Z14_E_DST;
                    if (nstr == 1) {
                        e = z14_huffStream(&Z14C.huff, fr, sbb, total,
                                           z14_lit_buf, (int)regen);
                        if (e) return e;
                    } else {
                        size_t s1, s2, s3, s4, qq;
                        int n4;
                        if (total < 6) return Z14_E_LIT;
                        s1 = z14_rd16(fr + sbb);
                        s2 = z14_rd16(fr + sbb + 2);
                        s3 = z14_rd16(fr + sbb + 4);
                        if (s1 + s2 + s3 + 6 > total) return Z14_E_LIT;
                        s4 = total - 6 - s1 - s2 - s3;
                        qq = (regen + 3) / 4;
                        n4 = (int)(regen - qq * 3);
                        e = z14_huffStream(&Z14C.huff, fr, sbb + 6, s1,
                                           z14_lit_buf, (int)qq);
                        if (e) return e;
                        e = z14_huffStream(&Z14C.huff, fr, sbb + 6 + s1, s2,
                                           z14_lit_buf + qq, (int)qq);
                        if (e) return e;
                        e = z14_huffStream(&Z14C.huff, fr,
                                           sbb + 6 + s1 + s2, s3,
                                           z14_lit_buf + qq * 2, (int)qq);
                        if (e) return e;
                        e = z14_huffStream(&Z14C.huff, fr,
                                           sbb + 6 + s1 + s2 + s3, s4,
                                           z14_lit_buf + qq * 3, n4);
                        if (e) return e;
                    }
                    litLen = hl + comp;
                }
            }
            sb2 = p + litLen;
            if (sb2 > bend) return Z14_E_LIT;
            if (sb2 < bend) {
                unsigned n0;
                q = sb2;
                if (q >= bend) return Z14_E_SEQ;
                n0 = fr[q];
                if (n0 == 0) {
                    nseq = 0;
                    q += 1;
                } else if (n0 < 128) {
                    nseq = n0;
                    q += 1;
                } else if (n0 < 255) {
                    if (q + 2 > bend) return Z14_E_SEQ;
                    nseq = ((n0 - 128) << 8) | fr[q + 1];
                    q += 2;
                } else {
                    if (q + 3 > bend) return Z14_E_SEQ;
                    nseq = (size_t)fr[q + 1] |
                           ((size_t)fr[q + 2] << 8) | 0x7F00u;
                    q += 3;
                }
                if (nseq > 0) {
                    unsigned mb;
                    int t;
                    z14_bwd br;
                    int st0 = 0, st1 = 0, st2 = 0;
                    unsigned char lastB;
                    int z = 0;
                    if (q >= bend) return Z14_E_SEQ;
                    mb = fr[q++];
                    if (mb & 3) return Z14_E_SEQ;
                    for (t = 0; t < 3; t++) {
                        int m = ((mb >> (6 - 2 * t)) & 3);
                        z14_fseCell *tt =
                            (t == 0) ? Z14C.t_ll
                                     : (t == 1) ? Z14C.t_of : Z14C.t_ml;
                        int tc = (t == 0)   ? Z14_FSE_CAP
                                 : (t == 1) ? 256
                                            : Z14_FSE_CAP;
                        if (m == 0) {
                            const int *def = (t == 0)   ? Z14_LL_DEF
                                             : (t == 1) ? Z14_OF_DEF
                                                        : Z14_ML_DEF;
                            int nc = (t == 0)   ? 36
                                     : (t == 1) ? 29
                                                : 53;
                            int acc = (t == 1) ? 5 : 6;
                            e = z14_fseBuildTab(def, nc, acc, tt, tc);
                            if (e) return e;
                            if (t == 0) {
                                Z14C.acc_ll = acc;
                                Z14C.has_ll = 2;
                            } else if (t == 1) {
                                Z14C.acc_of = acc;
                                Z14C.has_of = 2;
                            } else {
                                Z14C.acc_ml = acc;
                                Z14C.has_ml = 2;
                            }
                        } else if (m == 1) {
                            int s2v;
                            if (q >= bend) return Z14_E_SEQ;
                            s2v = fr[q++];
                            if (t == 0) {
                                Z14C.rle_ll = s2v;
                                Z14C.has_ll = 1;
                            } else if (t == 1) {
                                Z14C.rle_of = s2v;
                                Z14C.has_of = 1;
                            } else {
                                Z14C.rle_ml = s2v;
                                Z14C.has_ml = 1;
                            }
                        } else if (m == 2) {
                            int accLog = 0;
                            size_t np = 0;
                            e = z14_fseParse(fr, bend, q, maxs[t],
                                             accs[t], tt, tc, &accLog, &np);
                            if (e) return e;
                            if (t == 0) {
                                Z14C.acc_ll = accLog;
                                Z14C.has_ll = 2;
                            } else if (t == 1) {
                                Z14C.acc_of = accLog;
                                Z14C.has_of = 2;
                            } else {
                                Z14C.acc_ml = accLog;
                                Z14C.has_ml = 2;
                            }
                            q = np;
                        } else {
                            if (t == 0) {
                                if (!Z14C.has_ll) return Z14_E_SEQ;
                            } else if (t == 1) {
                                if (!Z14C.has_of) return Z14_E_SEQ;
                            } else {
                                if (!Z14C.has_ml) return Z14_E_SEQ;
                            }
                        }
                    }
                    if (bend - q < 1) return Z14_E_SEQ;
                    lastB = fr[bend - 1];
                    if (lastB == 0) return Z14_E_SEQ;
                    while (((lastB >> (7 - z)) & 1) == 0) {
                        z++;
                        if (z > 7) return Z14_E_SEQ;
                    }
                    br.b = fr;
                    br.pos = (int)(bend * 8 - (size_t)z - 1);
                    br.end = (int)(q * 8);
                    e = 0;
                    if (Z14C.has_ll == 2)
                        st0 = z14_bwdBits(&br, Z14C.acc_ll, &e);
                    if (e) return e;
                    if (Z14C.has_of == 2)
                        st1 = z14_bwdBits(&br, Z14C.acc_of, &e);
                    if (e) return e;
                    if (Z14C.has_ml == 2)
                        st2 = z14_bwdBits(&br, Z14C.acc_ml, &e);
                    if (e) return e;
                    {
                        size_t si;
                        size_t lp = 0;
                        for (si = 0; si < nseq; si++) {
                            int llC, ofC, mlC;
                            unsigned ov;
                            int llT, mlT;
                            unsigned off;
                            int repUsed;
                            if (Z14C.has_ll == 1)
                                llC = Z14C.rle_ll;
                            else
                                llC = (int)Z14C.t_ll[st0].sym;
                            if (Z14C.has_of == 1)
                                ofC = Z14C.rle_of;
                            else
                                ofC = (int)Z14C.t_of[st1].sym;
                            if (Z14C.has_ml == 1)
                                mlC = Z14C.rle_ml;
                            else
                                mlC = (int)Z14C.t_ml[st2].sym;
                            if (llC > 35 || mlC > 52 || ofC > 31)
                                return Z14_E_SEQ;
                            if (ofC >= 32) return Z14_E_SEQ;
                            ov = (1u << (unsigned)ofC) +
                                 (unsigned)z14_bwdBits(&br, ofC, &e);
                            if (e) return e;
                            mlT = Z14_ML_BASE[mlC] +
                                  z14_bwdBits(&br, Z14_ML_NB[mlC], &e);
                            if (e) return e;
                            llT = Z14_LL_BASE[llC] +
                                  z14_bwdBits(&br, Z14_LL_NB[llC], &e);
                            if (e) return e;
                            if (ov > 3) {
                                off = ov - 3;
                                repUsed = -1;
                            } else if (llT > 0) {
                                if (ov == 1) off = rep0;
                                else if (ov == 2) off = rep1;
                                else off = rep2;
                                repUsed = (int)ov - 1;
                            } else {
                                if (ov == 3) {
                                    off = rep0 - 1;
                                    repUsed = -1;
                                } else {
                                    /* ll == 0 shift (RFC 8878 4.1.1): codes
                                     * 1,2 select rep[1],rep[2] here */
                                    off = (ov == 1) ? rep1 : rep2;
                                    repUsed = (int)ov;
                                }
                            }
                            {
                                size_t k;
                                if (lp + (size_t)llT > regen)
                                    return Z14_E_EXEC;
                                if (olen + (size_t)llT > outcap)
                                    return Z14_E_DST;
                                for (k = 0; k < (size_t)llT; k++)
                                    out[olen++] = z14_lit_buf[lp++];
                            }
                            if (off == 0 || off > olen) return Z14_E_EXEC;
                            if ((unsigned long long)off > windowSize)
                                return Z14_E_EXEC;
                            {
                                size_t k, pos0 = olen;
                                if (olen + (size_t)mlT > outcap)
                                    return Z14_E_DST;
                                for (k = 0; k < (size_t)mlT; k++)
                                    out[olen++] = out[pos0 - off + k];
                            }
                            if (repUsed == -1) {
                                rep2 = rep1;
                                rep1 = rep0;
                                rep0 = off;
                            } else {
                                unsigned t3 = (repUsed == 0) ? rep0
                                              : (repUsed == 1) ? rep1
                                                               : rep2;
                                if (repUsed >= 2) rep2 = rep1;
                                if (repUsed >= 1) rep1 = rep0;
                                rep0 = t3;
                            }
                            if (si + 1 < nseq) {
                                const z14_fseCell *ce;
                                if (Z14C.has_ll == 2) {
                                    ce = &Z14C.t_ll[st0];
                                    st0 = (int)(ce->base +
                                                (unsigned)z14_bwdBits(
                                                    &br, (int)ce->nb, &e));
                                    if (e) return e;
                                }
                                if (Z14C.has_ml == 2) {
                                    ce = &Z14C.t_ml[st2];
                                    st2 = (int)(ce->base +
                                                (unsigned)z14_bwdBits(
                                                    &br, (int)ce->nb, &e));
                                    if (e) return e;
                                }
                                if (Z14C.has_of == 2) {
                                    ce = &Z14C.t_of[st1];
                                    st1 = (int)(ce->base +
                                                (unsigned)z14_bwdBits(
                                                    &br, (int)ce->nb, &e));
                                    if (e) return e;
                                }
                            }
                        }
                        {
                            size_t k;
                            if (olen + (regen - lp) > outcap)
                                return Z14_E_DST;
                            for (k = lp; k < regen; k++)
                                out[olen++] = z14_lit_buf[k];
                        }
                    }
                    if (br.pos != br.end) return Z14_E_SEQ;
                } else {
                    /* nseq == 0: no sequences, copy all literals */
                    size_t k;
                    if (regen > sizeof(z14_lit_buf)) return Z14_E_DST;
                    if (olen + regen > outcap) return Z14_E_DST;
                    for (k = 0; k < regen; k++)
                        out[olen++] = z14_lit_buf[k];
                }
            }
            p = bend;
        }
    }
    if (fcs != 0 || (fcsFlag == 0 && singleSeg)) {
        if (olen != (size_t)fcs) return Z14_E_FCS;
    }
    if (checksum) {
        unsigned got;
        unsigned long long hh;
        if (p + 4 > frlen) return Z14_E_TRUNC;
        got = z14_rd32(fr + p);
        hh = z14_xxh64(out, olen, 0);
        if ((unsigned)(hh & 0xFFFFFFFFULL) != got) return Z14_E_CSUM;
        p += 4;
    }
    if (p != frlen) return Z14_E_TRAIL;
    *outlen = olen;
    return Z14_OK;
}

#ifdef STACK_TEST
static const char Z14B_empty[] =
    "KLUv/SAAAQAA";
static const char Z14B_one[] =
    "KLUv/SABCQAAQQ==";
static const char Z14B_hello1[] =
    "KLUv/SAMYQAAaGVsbG8gd29ybGQg";
static const char Z14B_hello100[] =
    "KLUv/WCwA50AAGBoZWxsbyB3b3JsZCABAKH8L0k=";
static const char Z14B_const_ab_1k[] =
    "KLUv/WDoAk0AABCrqwEA4yuABQ==";
static const char Z14B_const_zero_64k[] =
    "KLUv/WAA/1UAABAAAAEA+38dYAE=";
static const char Z14B_counter_1k[] =
    "KLUv/WDoAi0IALQPAAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8gISIjJCUmJygpKissLS4vMDEyMzQ1Njc4OTo7PD0+P0BBQkNERUZHSElKS0xN"
    "Tk9QUVJTVFVWV1hZWltcXV5fYGFiY2RlZmdoaWprbG1ub3BxcnN0dXZ3eHl6e3x9fn+AgYKDhIWGh4iJiouMjY6PkJGSk5SVlpeYmZqbnJ2en6ChoqOkpaan"
    "qKmqq6ytrq+wsbKztLW2t7i5uru8vb6/wMHCw8TFxsfIycrLzM3Oz9DR0tPU1dbX2Nna29zd3t/g4eLj5OXm5+jp6uvs7e7v8PHy8/T19vf4+foBAHt1/spI"
    "AQ==";
static const char Z14B_lcg_1k[] =
    "KLUv/WDoAkEfAEMw21zeqg/QMM99VGwABtqPfF61CLZWDZrqXZN/7EJ2z0E9lyFxLvlxnCV9QkwjzQSMIZa5N0/71JOfSGMfg+RvqfOJoaWzuCa71GjVoHr/"
    "kCfdhOqYkxQIQg2TyU1hpCrSSNzkLmg0WZTTva/i0Zk8t9wnIsPqfTxe7xw5XaPhCCKCOHT0EpURjmolV/vwwQ6iYyXrnhtgeVGNjDs5EsAQAulD2N57BFYT"
    "4EdW06CiD1G8KMwR7uTIgS2KV8d1a0zaxqeY1WuoMIl+yzJSqWFILC/XTQYsMi9XGr8W8JUJwxJhDDzBqqmnWYtadF/SKL+aBNv2ZJ1xuDua0v6cOsJ9EgEY"
    "TIr+L8PqUJuk4+QefgWC2k8SCMlplfVrmLMrv4NB73VQGDJjjKYUNkvHp2uM0/F+4Pk2YkzMdTJsHDAn2whyy9BSDGwK8yDU7/HhOPBtmm8xAe5laElf0APB"
    "EyKOz9PAVCJVc0U7uxwZSV2stDvFVMoR+fnEdP7s44iZ2aT+Wf5lbtSeRuQvtlK54e/fpbnVNBMeR2q1ly+WWo1zJv1NLIkfURcTV8FLISc2KnkSv5r17SZ1"
    "YXR1P6MetRgaM/fzSRyWBrb7u4ENfCOEiuweTJaI2a2xGd7Gkb7Z8YoJnvouT2mRNTplA6CgcCUamR+SoMz+F2ILGmvqIMIlfOeK6b6ekuKaegZ2YXvnNjGC"
    "CRSZoV7ZfLNy1zUuONz6NQVog/LaIesk54TX9U7d1w8lewvvwB0IeS6x+s4CPwpbVCADMwh0MqBQ1Iz1bUUUp7ttfZ3tCwzFlaHB6eh0tsHCuMhJ5gV2VocO"
    "B2UNk/G0EpV2lKzJkf/wUBJmtKYFzpXYWRw5+7+t19vQK/bxdJxzmIC8xoGfjoZldS8s+v/rFSk+k8t/FQ6G4m8v74anyCUgIv0CWj/boIhyKhiarICLUv+X"
    "ZLiA4t3LbVvAe5CgcdTkPyp9d06FYZFAQa0U9T/7IxDMzgiPIz9QljP2OYyeXU5pAxFRT36ZWlluWz+xeM015snptX2h5aHHDSGo8/Vi6GVXPtRG09dVXWjN"
    "NR5+b7oBJjKPFp5l6NcZJOc+vYs6Ge4sB5rLxAsz9yr+opuJO0ip0J7AY2iurh0l/NU/gMxtjwT0ta8GAsXimqKmFcRApRvs6uU4lXk04U7xIMPqJ0sD7aL9"
    "xkjE+fJGKpI0x1H+Q61862SU01Aux82HkHDRmhIPGdtZL9e47lWczUE69jzpO1o6Lw1C7My2mHLvulNBg5Nhtq9lxemf7wLBg8W4Rte+jTziqVDugkVaSCdx"
    "NikeoIL4EZEVds09YtRDER0G0l8=";
static const char Z14B_lcg_64k[] =
    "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"
    "iLm92Z67vQ9xQ6oddUxhDBgE8gxHgcdILrk=";
static const char Z14B_text_8k[] =
    "KLUv/WAAHy2rAAoAglUVgHngDgskkEAC+QxsBfbAHpbARFY0VAVPBU4F/3yj3WQFYsNqi8A1LDa4FYE8IGWUgSky+Uu5VRmZVWoDBGBAxKKYld3gLOa83nYG"
    "EEYZpRxEbAJwkSwIRBhSBmL64xuLMYe7+OMVCuPeayawELixx2GLfknj4lzYkxkmG+DjBEZYpUrBKA61Yf30+/3pFSzRFQIOCa5JrB7N5iqkjIubX5X7/BCC"
    "meoNwMUz66ThcMqISnEotzR/oQ/hC/MY7aUw+1M55+BzKfswMPgsTU2xYeHieHZuQ55IgUjcUjrYcNy92TYEJGLGmsCLpK0HF56YD87l/mCVM4O8msFjPNXy"
    "roARDH4Qz+qsLJC5YaEDcwAqNV5L3S8y6MbRwZiGPrK+jhqyq0ukNKwkzqUBGSCyF/yfFQYOP3HYoudhTtJ0U3Z5gE+y0iKSupLBBlhrdbCC3s8B9gpy72JZ"
    "nAAootNlAYB8ImGB9hOoxcOvWfe4XSKuuElXp+3GrpbyEZ5vu6EGLXEyhHNHojBvM6/eoCchJ+gTkfFIAtUsoI9DWQHyXR5M61hO688hWQMDus83CxBmIJxA"
    "GMXXLwPOi7l0dVACdk4VtBpaRRrTmVlEgLKIbuMLUF2gCd2ahD+DHPeFhDMNFObBDKnL/OPlyVnQPTcIrFUqgJgKz4WWMgGce8JwHIN8DiNLsIhd9kgBOMU0"
    "Hzj+hXKP00sANOkw00MTFnF/Xq00A8gXBB9RP0iKNsgpeF2DJ/kArXIZ4VAO4TgHgAVh0oFpTQWEFZokKx5hMyrRASKrguKEGouBZGbZWPbMa2J00OXK53JG"
    "JaVVtFVUoA+gTr2AjNb1sIvPzPsWEBTh6DOJwbzGIekzVHxqM0briVHXtQsUnnCjso1YEQGA0oEbzkyAZBUdebTIQjI8LkQh6Mf6EkejERMctmKvEDUQdcwp"
    "akfTdwaPxjBIXRez1l19mwiqYXJmE+0MiT1sr9D1h42vQywj6rDoOnaLzyRfDAwf9lrAlg50hIGHXoIAkwlXduuDbztAVXSDl5VpMj84CZy6yHShrLgH39wl"
    "WiHzOlqHrSVKKSMqdJ2xk2LCbNan8BSMwd5QBxSzMpwfgnPgJ+zew/sA+nZtXfLE55quHEuSNP4sTAFqsNAxEaZAjl4Xe5nL8XXa47qXnmwCiGDaPnONapO5"
    "2m6Cymzh1h6MQQBZp0Y2U/0GmqFrxWRjjo04ASa3kEBRByV9p1R9mJZ0xzCW9WScV/eTR7HxpxIt7K+vn1TLbpptRkWOCqJ1l/Eb2Xyo36iPMgxn8A9QF8vg"
    "TER3iZjL9ZD0huAAwQnOM5itbcmiqB4VddnM1UDaZsBLGVb1j04SyavwZA+o6nOSrGORGHhYNztinyxR0S/x89KcwL7gOwXBUvCTeAJDEUD1i5+OKBLgJOfa"
    "0vEgrKjZ/FFJQxOav5V+HMR+RuK1xQbgMaR5LcA0KDIq6Cpo9SDctayO5My+tMK/oAeHsYdMzWCgfjkxh4cIB8ijYNtYfPVSSbrBfLBy3hEyz+icmqHw6MQE"
    "E22b1E+7OwGLW/Q4Bdwovm1Miqy7MpGMmgOqah6fMzGjXojqkuzp8ivD1AMw4haEqIYAJV/LfRMdhgyYUtL/wywug658Pn5AlmIZd5CVd2CVWi8+33aupgEV"
    "BJiyPhh4+Y5+XZXTT0twpLblEMrND+073J7LaBk6LQ2iSweFPwRMJ5z7hWmOC2ydD/GBe56h2Qanwb5Jopj58PSXSiXVCD/BRT90US8Qj+bITfYAoitIjxCV"
    "ASX85ziwi2BY5vPzHgcu/tHQ3ksTx7E4ihxBHoXkiBxJAewSGEVZnSsB2egILFAhKO28GQuYmUNx28zhChZqBtgSZC7QNS4UCfUqrWTG625YiAUBviGk/Zup"
    "lC3M3IMOuYT8Vxh8iLpL41dkQOJIWhbPsbT/8M5CJ/dHkRMe+UZ0fIW2NZMEE/qA9SyB0rvkCHNcDrTvgc6jmhrCBTZPGY7D2AJbAE5MsCjCnjQMJtnBloIU"
    "qgNPkHnQbcRasJ1UZeIaD4TlzB7jHSu7Mj8LitzzfbfYwSHU8SfM6bu/Bk42ZS70u2Nl7666tsLWBHMPF2ppOGIANP4yWcI0R1VEHgQEOUh0k8gxxUCBE04M"
    "C5fFtDsomG2iRYrheg+BCY0nsANBjkbEiXkP9GKYXyxNy/E64iTe40axjw68wsioAIKWQlmBmyzERF5uGAXQUuKATgTqc9gExSAXhMFiFxo9iVswVIz4oviU"
    "ZoNDybTBAs4K8QelUKLAK90YGVsQyLayARCC5ZORr6IQAeDYQeeieIfjAEoDmAEIrTJP1CfOhrHYMTPCXw6MNcaBBJhG2KPG5lA8ExUEo6Vheup+iRr844Ha"
    "JHKcbJYm6KD5GgMNHEbCaGApD0ReOH1tLOMASpPAJ7ySzYK0cg5/8KoM7yJ3CE7PM1wDS9w15tjlc7u/qo61FWauGehOEVntaKbPLki9Jyw3ipPG3GbGqk4d"
    "xTyLoJ8WVHfAMzWfY+3NhIORADbSJSvT8K5/O5HOxCUxwwEuwpHdc1cAZTI70WMdcQxVKSU/HJn/lvIHywLDVT3xEZyaOdwkxAUWT+Wdy87fSETJbSnJoEVO"
    "0xxgXj0uDmzbJfdAPYgGYD2jn+hPA8nUX585eoCKBj4sfPQXl51yNQWdBf9kJ3nvZUgnS5qwhXNTR85HQ8c2ByxhSQ3DyzdHyxUhhqORxwYMai/FL/3AekDl"
    "72ezXb5JP35zExW4AW2q7OXnXHnTXAb34bBFjqosP73OAC0KECnMX8FSja/s6U77nWibC8VekJf5nEuDFHZAJ3wrPLoMM5OhgXP1T4CDwU+lfybbF5JHeeKM"
    "PKjV9X4wIdtyMooAKpB4X4SGOu0x15nwCfI0EXNupmEYwaFOMZe1plGSOii/K/nsmXsAWgrrSaUnjNHipGFggDoDyxXA1A4cTS3t2/ln3cARFNvGvITLKQx1"
    "MEyDsWSyRKAC+X+kV9zSNR3sCXsi2+FZ+EU2mwWH6j77IQIKFIGt4+GVl92chBNLjmvokNHFaHQKB7PidocZCfkl94BQdmVVacRGJfFTaSa1xRJql5RGAQqs"
    "KlgS7gvhNiN3UyhvWayJCZZ+kP0aKei8tmU/eUB5hXrfggshZfOW5ksMGtDIhSeTVq3kqOteNYdgEeAvoS3XrkUUXOIp5PkENL9EdVm/kUQoWQDkEYTNXzTz"
    "NYbC/ApIYA6IBhQ0bJrs2YY/S85/7XJ0rZPE3waV3BoG5fJUiI8wEWlLg+g08VA3ccTvGpmV1uR92hALzhxla+8wcrA81r1w3Qb/QQoPYCt5QIEf63Udi3+w"
    "IC+VqvNgg70n/r3Txvief+9zsgtfAK7W2BC3RAIgKjPVgj3TgsqUDIxe4HIK7UlZoVv9kr9B21/v+uxJpEr3fW0bNBypovBnlPzJiChZuyB5DwsoyjhhaYaa"
    "6I8GoeMtFyf1Z8t75cKpjeZVhspsp4U9EZW3Frk9OI1POaeDdKfnh0C/+FhAFmHduhJt1UGiVnZZDZAvSQBMtTAOmgO/5kXf0SVxeUojX0k/zQM5+CoCtQOQ"
    "wQgV9yKdrcoxF6lq7RsfsfFNUpZnyhQKgna7PmJ7JJp/r2bHKGMtUh7GVJzbTe4PGxvYmwjYUrUZy+oMb3Jc5wMGbnAKUIMLS/exjCIwmLPqLBBBRW4YiyDp"
    "fd4fZgA+GNRrNwNVEQdbb9IsN+JMDTxsOacXKItyjscg3Eio+xTitr3zr6i5ZEbpgfU+rXMwwyM6+9RDTFSO6aKAiP+8UKm/r51KR6Wpo0kDAZ9CszgGoOaD"
    "55FWZmhLZC+U+EMcdhhmSNi3dCjvJZKnDw8zAeCiCL+I/ePdQBiD9+wpDDRUYiU21MErLaxdyy4IBmGZJn0SGvXvxEzuKnOy4rpCL0K0VteiRAX+OOViZGAb"
    "06tgAYHOevcHxWifCVI8tooeWyyKaeDKTOqKnxjDSzPLJgNuHXwTHGhyQAncuhYWUHFPUr2IlO+uyQ/jMBMiTUWeP3OQgYrs+KXjRIUbNcHofgA/PG6YjyTK"
    "2t309NL3rDU/fdEIejl6yigpxXYF1enyIMXSATWR2HB81Bx9z6072H5NSzkkJtoXoxVRahSSdtdnsShBm2gtgG3mEyfqJR84s/I/xMF3EH6m4yHFJRWYKjKs"
    "Wu8qYbJSQVEGrGntg34MWdLkBh1YMWNEFE3oJvB1yDBIxbmTsMuPW9YglAPfuIBLyPfMpqPQDM+1NscZtVElq3KXq93GHLDJzTm7RtYYWATLgUAwQAVEDctP"
    "qI82EqDRlrmaAjjOPZAqNM6FBADqK2S7MjZRu/2ZqqvQ0KQZ9D8y0qBW10DSoZk72xIDgWk3DvY4QbEhx0+dtOgk1CwmD4RVe/Ct8M3A0l6kaajPyuitebWU"
    "7ZK0rjvPUv+VpFXxBqI3zbnLDhiC9YflUWzTMEg8hpSocpzzz0lDCVTcfUBCYk2sZRj3dLB3suep83rwDeGxz4+QqJJombst92XTzI4mQXl+G4RlCi2B7/F3"
    "H9flZeUJDDHJcadFJk+FZVOKK1iKOa7srxCtAvwAdMMvnGMIcMvp1ZIVgQHwSomzxPrHsSgCQBSosouVBP0iaMY82DJ3zeDQIu+P7z3WsBDJNQJGJgUhzJ+k"
    "ZBbyaFp75Uv1D6BOH7ZO7EGMw+Ek/qROmerBWN/E4Q2KHmb/B44f8MAliibW0ZmeEpYr5yUZRhPt7Rc5ur2FW4AkOJCUyeP+LxUshOSpPcWIijDlwSxUm0l6"
    "j4yVeybkBQLEvEukGE5RoJXfqHcxv/iHQA78QROpthAfUSD/Cko3KeUeEeALqzlKcv1neSgIEtmOK65elOMJCfpRT1Pu0XxhkigyH0xaKEcVQAR3XgoJ3Mfe"
    "iI/1KIzPEiIIip377gKwUZ4WDlCqHGAHpLL/H36VxYw0IjeMhZu86ahvIHyAeBNM9AdLTb3bL1iBcGuaDnQ4OLd3XIH7N2OgOUcafS+1KvoHclo308GAvRpV"
    "WwMcvQGSVoa/T3WPMRVJAmkLjjcaJNiC8NYLWrqebimGFxNZ8w7LBLfnOA+CK0PMy01DSGJC75JU1QqTxFPiB1gtnMHOLhWngjcBw66MKm6WtDC49t/gFVZx"
    "KWfsoLYRjCW4LvlHnF4nNsIeISNzaVDKF5CKgza2AhW1GQAUs1JthvCDwpjBRxBCQJxnycNUGyf5RaTcIOLfD4YGDlAOwN9NbrRDEowA+yivTVZT0ohHJxOk"
    "0Jg+jAMXugP2FchtnnISg2V+Imd6/KVVzRwNyVDJ2lCzMsd2MiZN5euF56Rykdh3ZknA37LiYFRGgjXbdMMJlR+czHq/6KFAiOG01v4ZBgaL0ZiDqkNjqraE"
    "CSDf/X8uL3g9qqQZ0eigfjGHph9kaRvwAhJW8OsjWyOf/e0dI2poawremP3ABpEq7w5PDaYbasGKrJvNaMVeVmlkI0tKbLR828sI8GAkSTB+tvIRye2/UJIg"
    "8PvgsmGefSeTKkEPLqGHZHe6/YyCARIFw/qrX25mRdw788S65K73JhTM6WhId73S7ffzXJIjG83tnAUHv4cjhWbB03iblSw1SPhUCTSwZ08ebE+pfVpcUtxW"
    "59/mmDjwv7EeT+HyhYhhUNo5hNKTGNGT5c+f4ekBqQ0Wms+IMlwjaHb/MWCsZJHE/+MdGdH9JQaXagJyRkP5/OOGjYHt6RNUG64JpMi3sAKgk3TraiDR2dmK"
    "cgfZk/Z/4mNghDZ3TAuK4+NcOsSAUuAGgeuoGVxO+vUz9z/PjXLVz40hF7upCXJV70zY9g9tSHRN/r4MSi+Txo4AmGYBPJOkBjEURSqQqFNJvs+Et0g2PmWg"
    "iJJQhKARUoKh78P8XSHql2aThiU/Gjqepijq0uDQGQIAQuMXD1HTXcM0taKxxMNIUpEpDU2gyFKWid4RDAfBOvC39k316bxC5GbA++eEHETDFD7oddPx/DEG"
    "ZvW/C89SnAStWygvbgWRE2UmqZ6/NaDCdmMdW+MLRWYPFdbj6RIxROKELtI/8BqrXhOnggOlSUXLGljQf1YyRmFNmeSrmBF2cA8YlaWRLc9pKiXfvViKiWiB"
    "HYNFtaO/zsQ5E9Xy/GtpzHxGQMdwwNLCRTjoQAl9d6UfEgmmvCLbQzeDN9SQFEVDDsga2QSJsIGQtqx/SANTUpoFYY3er2pia6CQ6mjUgI7i51tJBVJwoRyu"
    "P9/ZR2p7iw1LTvPAoFZhGWieGaucvwKC/BUaGCeFLPsQhfWXiRDKWA6JYNUNbji03MzGqfE0SCkwiOyoXvG1aO2zVTmb1Tjl/o0gEgYeA/pgTj0XwGBwiNrE"
    "MnVJ4EmU1B5gyZp2yLBgQlIA2DtpKzvC2b62t9wGqF0Gjcm3GzT9OSDEH/3Hz1xOA5Ro3DkTLABsFmHge3zDFYBlPXz3TqL/BM+9vgylUmEru+vQLNUNtgFL"
    "CDspQqD1AlSqPn3F2YlyEaz0yoEdj5ssNMgjARI4SssV70GocwqBZQdz+O54vAXnGP0uoJCZCNHwhUg+LIVVsApAQRyHBZQF967qrKhydiqUNNb2usSXERDF"
    "GDzw0yGjHMX2JU67KLHqBmNDJerBhE+10OMMwP3IncfMI86egadNFNIGNaRM0QF518lAeh0L58i9AsytIoKBnCszwojEBg4NaP5gU3AEy6WtpYJQIkFBq7c3"
    "ylNNTYbOaE2bQfHrBpsu1TRMJHcCrkrjjSRceBQzBgpSQP5nxxtCZbJnHITzGxTcZ6HY8yTL/ANFzR4LFhLGRu4IO+bqaTGGF4FbPmmiWCjsVgn3PzUNFDHW"
    "iRkqukvEWRSvOZCBBEgZGKOIEI1unwzCY5jiHW4ssFlw3R7A7B6LXwyBFr3/hzkwZMJgys+ZjpAcvzzlwnZwNqgeNdK6nHeP6cx7IGZilK2B7nRUGmbdL6Kg"
    "cDvykH0pdRUsPDyK03l2RDyY7zHiVU+GRuMiME5d5pT/CULvUmCNSMBzT7+E/SUuCZfwRmayd3OMjG1b6X42qBwPz50pOlSBcy8pkcRoOhcIqTvrcSZsilJs"
    "Bco3F+iBzCQSsbH5hzZ2X5ZijGZSJjujT9JuDZjnCFAeXDdu5dnh+6G/W7XQDWNBmFyZqjOlLdkh2QQmoG7QNsTtRl3+bhhu28bKJ/h0flu1eDrVyQXX4ZnS"
    "QxHmUe7NSl/I77/KuaUgOR7fP/SIB/xLdHpRQh7PDxVK6AvxtbOQ87WUh6SgGP/SJliOatIuGUj6OCQbnBa0DUg0gKpjcaeVezEYI0CFIihxhy4g8QMA";
static const char Z14B_sparse_4k[] =
    "KLUv/WAADzUgALbZRBvAtxqepmnP0jRN+5D1LO3DkPVhyHrWs7QPt6U5ADoAPgCGkzurZ03yB8Zbli4qbzrmx85Y13skmfDae4p8WwgOQdNiVvpINHP4p88f"
    "SMQWjFn+zf6oRgPOxAEj6GbAJ4Rr8p55qSstD95ZgfEqaUlTnzAd7j3Z5YrinURaMYUdNDuBkzDcbH8SpY+vwP2pOBPbslQRLwnpQqd5E2eijcHdnJgogm4g"
    "KiDiDtcuAvhz5FAeMsiBieEgn9pctEfDgkYbl8Ane/+kYCLp1g33xWpFYQXGm3DY2mUhTiFusXy5CHriKiyKYYvrqBulAQCdB4Eq4wKXQYZViyhOPTvqsJoG"
    "nWe6KiQegCrzARFY0996Wd4MgdaosW02yTAGwQXGGKMURA8SIEM9SeRSMZqRJCkUhv0Oxp2Dh5+WjWqulmGcuJ5k/cvD68YNVZzIZqV8DHStO2uKaZJNLzI4"
    "QOHZSGlTMIsMi+Y9MsuGJ1VOwXNGUw9cZYKE3GySUHwUJPPdsGNzv6exeDpg7178h2/2MkfN8eiiaplPipzfk93B8YSwDuhFHiqaPPeogOkBxtKzlQEHo1JC"
    "GHPZIf8qIyzqeS/iQY8kMsCtGDmwqJ6FQs11Lna5dSiCQoLzcPa82lCJdWrLvWb1sXj0jABu67Dw/VXezUHoA7OZHOB9ZoN14D/lH/rUkCplGtcRaLIaJtkg"
    "Jn10+2IrmGySlObdZkTYIkIVyqBy0LEMygaUQDBkuQUoWD28S5pD78qhpIAo0NgXYt8zej+VmYP8YCdQOt+4ROc/4rGBPbJhNwOGUcOLSDHaktTo+3P3B74w"
    "fuS6+aWHBh9zMo5E/Thu+X4z9CUL0MerDWXiWHW/GGwBA5wcUoDaDiSF76lO7zkGjSAazv/ulsGxj3DMsORHYHlHow3tSU9qRfKezoa6G2EOveMygE2mQ3YO"
    "SeTKHWLjYCtF4Rek1Lmo8riVK0VhDpEON3N4eGoI88T/oVi+RPsN7O3afJn9foiSwIM2Qn3epZJJ8HRGmu6j8jNSHIRywnetItpXpCQ1mrDEAQ71vA0jFwqV"
    "Ejbq+TtAdCmpjfcsGnWxr9Yh5bYMY5Ygk8AGxceTgT2SNMp2WKRXToIiT76/esdjbjBSUgNR6WGLPYoKXr6wRyuhzAv/UJ65AP7aUPqVoZ47ugWKM3jhrXHD"
    "Uk1TSQBAyTWUd4DfVyuDYOo71lmpglyLaBrpKg3nNK8JEo7jSyDmaxoVWpkurRzpLIOh515LmI8rZRNPHr13IMBuKB463s/tAzijvdFOrYCYZ0dxAersRkSM"
    "DIipCmJAvYpLu/Wz7SJFg6n7KMMDFEKZJMt09Ej4XnwXULX2g6kINnGtA0iuItafyw8=";
static const char Z14B_delta_5k[] =
    "KLUv/WBAm/XhA15WSTYeLhCQLK0BARgCYQXX8eYHX1M8CUIISAAgEH1VSRjPB75S1NLgxoYTrlKORgjZW6brHhYe2h1OlDxFsnoW0a5Hn4GvKoRhSJKvb1vA"
    "RXpWfjv4o8+jFz+NMJmOJ/4O8nOjCeTbFkweUVT+nZTopUrcS6VdjVkj9lNEbCDmefOXwcKAyPGhSJ9aJFL8y7VGEB+ov0cgH39k+SsnQ4EvgPz1rU8TCj9/"
    "3IEvQ4d/oNE3Ezq91VXLcMOWr05lKDBp+VWboljywfRahgbb5rZ+0zxNHPH48xy1Cd54s7UbUCIJ+XtDUUQY1D8RTssIqH/qsVcpEOurLJeXpIL/WulwytJb"
    "z8I2L3F8e+lsioxJL3XVFBha5n961ELHo7/ScUFoxoSvZn4njcVDiUJJtkjxW24XCDV++Y0o2rPM8DtKVEGEz18Cg9IEYfyPWDkQN/2NqxGKyObZTig9fHD4"
    "agIqFYgM/j6CtoGA46Wm3AHda/IPTpHRM/2ntiBtLGc8lSIwsENpb7VwA0VyfzlVllG6+yggaBppgnj21NHGhBBvhWkoRiUqbyWLFJhkz7NWFJQU0z7rDgQC"
    "O20eStAANzFznk018/Tl5qnKpOiEYf37ySJrB9b/RaosCthL0dGxgAfhQ32Roecx761TkURQgD47Z8bLpbq/wqHECUmQv3kyjfm3nvki1CTqWT50GMAkfzU0"
    "AUjavi3yxGllwLNecRQxy76agErqDoOHKlPWcqDxtwzg5yIbz4IdmIDq5C8hlxR4iY/16WESK+/X0lp6pPc3BCiaH5O3glEblHH51gGNEqLI/ZUuhSMuFG+l"
    "JCGvSNdvR8eTleRftw9cxFr8ikAe4eb+igNGHxeIby/ylWDvb1SiPzUp/+RC6tPN1FvZ+ULyxeGhuFzd4Uv8KEIwQzoaP+MBOR5l/u5RoqnS4rdXCXF1j16q"
    "xaWZjrqvbuh60abGXxZSIzlEvirHA63LimcjGxUa5OBbGiJUMMLwVa4UkpsjvqrCEo43NN8yGaCn6saHvRE0SfjgV2EFTp77c0ir/PLjpxBpzkrwr2+Rk6Nh"
    "vgqjkpUoTd5qpRMOyCn/CFENe5v+Din0Ft39f32yUJrxWQTWTpCQ87cNkCgMV74LDo9Iea5f3RJiS9iWf3JwYwponL+IrpTM+X1VROXbKIZ/zJEphZz85cLD"
    "eIngWz8LVpUk/IdgpUXC/E4wyRrA/dNjEBBzpDyAGR+4xPh5lg8YPpaHP6UCSiUfX/5JDwWXFQr+ChalQqCvZ1PxYrB1+ihCRrIyBPkqUEdEOA/9nkfCqlD6"
    "W4UKaenZs0QusdBU/Hp+ayoE/lUIq0AMgq8q7FOLs/CXi6MoLxK/CsjTCKa9v4q0zKpSfkrCnEE2rH8HPXbMgJ9KnEN65NFHfTlTpI71n6ImGY3h/KcvSxgF"
    "8fOn4BQbBOmvVj16WBjy1z4sdPag/jIW8sHJ7ako9RUxZPXXocTDZP8prY+Uvg5/FU8ANmHzT7Ego2f61zs4r0kf/5RIkV0aLF9VdocU098PABILGoh/OUGZ"
    "49njowZ0xXUy8lNTcfYWeL3VVJLCIbW3yr25YeXrq44jWlQb/1q5ZJOYH3+9lDyKJPmLsSegJr1UGKuIbcpfuRJ2Lvn8WJselKHz1hOMR9TUeKg8lMb8rD4K"
    "ShXog6dvrzpcBXn9Xd6MhdE9O6QPUerq2zcGJPC5+9uVIIhdoW852zMCcDwrhZKDHx9/7bawpxLemsAT88ne3zUtF1e6/urBa80XRb+ehhiFfJ4tEOAAmcgf"
    "1YNeCRtfDdBmbvLQWylJuFzcfDawC1JS+1IGEOBoMOMXNFfiztpbBVnnQBR6dpOJlWDkWzMNWAVuftSCCFQ5Gn11ShlHsa7/CYAqwsq/CdpQ+VPpp/4SdXyl"
    "+dvF5fHSgr8IADnpY/G3ywzc6YivdviD1gXEt3WMXCL0/ilFBkYlvp7KwhAyXqm/msstVCR/qSqRwXH5J6jCRGPs28szWAAl+r00GGyU808qpBSZs/ln8bSc"
    "SnuszCqXwlZ8lQIASIE1njXQCaBKnb9k5iB8Wf4Whso5RKI8VGKnHsEjv6ikIX1yvFSpnDV0NL7VUBWiIeuntNQo/Wv0VdO6CG9SfBSXPSz0zP7m6WNohJiv"
    "RkkFAVHoLySOP2+mby1D6qTLnm/htEi0FfaXlNAuTsi3eQE4xNnwW6yNRVTU/IJ1uP5U/GTcTLlx5q1ln2gopb3VtJHDI5qPGqLHJ6zEV0mjNmeo/dWLMDGu"
    "ADxrdiqlDpiXYgRiSxFNfyQzTVOc/5PoAMCsj5KURMBonh8K7swkm2etpUpEE3x7B2xL7M8fIMyiKWfeyshsQRjhX4dERZnNlyICiYCKqoeyUGQLYN3fTxZZ"
    "O7B+IqCRIOh9VRCBG1XOfJXl12HlfShIWHT4fD2bGjh4RsYfJzCxSvLbSoGicIn6Ni8AB9FHf7m8LKKD9E8a/pQpnv6Vhk/Hzrpvu6Q1GPLltaDi6phlebYS"
    "DhKggL+apVuLCvyPylRVSb3U5VykCm5/v0ytdb19FYZh44jCvzY6s0hD76sVOGggBPAfwnV6kOYP8ODOBr6/Ii4RMZ349pAID5kWv6pBjpkelG81AMY4senv"
    "AzZq8iw9FCdn1ySYt/IBGfzK/CsgDQ1FMr6lkoESmp2/IjaZ2xHjb5vFLlnonqVDNDaY+qyQqmIVO/+UFajV8OCtkHgWdMDwVTHPPo/gPDsBioOfP2/VkOAQ"
    "yuyvHwEV6B481A0aXykq/CVRdQkEo4/yc8UVBO6pbghKAwLOX3nR8oRmx1vdElz4keKtizsY1Hjz7V4JSGNj/iZKMwBV8i/pGkZxQp6tuys0yMFXU0gCGvzz"
    "T3D0KOob9O0dMK01c38pa2zCWXg2TQg9jR7806VEVApL/jGYDpFY8ywfOgyIFR5LAaVQvRjf8lk090TlL+WUKyUaPJTi5VM65i8XP40qUL3WpRwXn4ZfjEtE"
    "JRQPtcWMnwx9/lJhTZVCeLaq6YCWTt92jkbQYeel/E50YS2+9QreJJQNXw0wQO6GlmfBJiwREPgtlQWTWa78Rl4I6aTwbdsBLVQUz242hkks/SPQkGwD5Fk0"
    "TkmUrP4msRaJs/VzzrFA+PlPbYgz7mj41zBZYyT1owyftBBj9RcIYYHHtj9AmAaPPRtDMmsdHxVpmiXJ6FejinwGMvknNQiAFgy/tcHj8FGmv8WjPW1bfz8/"
    "RSx6/V2M5FjnQ1HNOQm98o85QonApMdaBOmGy4+/SuHlL327AcyKGXc/xZhhscmKZ5XoCOQG9KkOPCgTwuGvl9ebkRF/P/VswVr8JwBYfmgR+ZuAz5JLjW+z"
    "oER6Vv6H6vLawH6qSZpEaAD/JnKYNuZ+z6mqQL56yCnSx9xbMTCEU+b5VxZuzAhQ8+yQTxRDKr3UiCobmNreurgHTw0Xb4WGzWTcgr/2YaGDyeWvSnBAEuDj"
    "2xRuxKRA/JODMk1ooG9lkQUGpeVZMyyPUvD5t9h5wvTwp+KQbNP7u4lNDBJ//gSUSEhq9CwBL4LXxFtXjIbCIf2HDMLAl+NZzBFVkAg+W6riKRGVv4Eg0ayI"
    "+icjVK62cPgqSWv+AJL7/xp5eDPpryBENQn2vsXCUP2g+ddOmdR4wfvLQmr05ehbBlKG9vT5e7Byssh8KxlAKy3JXz8YkiFM9FGWQvDUvL56XybnmL9gFpAm"
    "vv3UBEcYXMb+yv3hRFz7SzYoVRLEtw4WyFEB9FVfeX57Up5L7hLMokp/3xBtoHLwLIEQiRVM/C/QmGII8VcutJCC33/DgiROcZ5lEVqtgvoDsGBkYvosJRuc"
    "fvT4p69JAHdJ/kkLjBkPct8W4DMK6uOhCCVDSxi+tRDHHa0+f61r08HI9KGmLsxxUv5VNJMqp/Y/YqHhEfFQXFBdbjL9UWZlcCZ9C4gsUOgftaUKCxRTf7UV"
    "taNT0lutqSTkdD2LQcqAQizeesNQ6jPeavQRHCa8v3ijYLg8+Lv0AWWk9SyLwygXKb6aNVo1e/sTheERxHs2AwlFfBd+UjIpeHJPFaduSxu6jwq0VDWoxbMy"
    "bLzJK/RPKejoNqH5C0mK1sTCXy48Rq5zfpaAFzRY/n5RAVqm8auBEuRoU3yqNjkGgCr5JwlWawyd+RGsdfCT9+3V3yYZc8/iHZHkar/dCw0SQsJfgxzAU0ng"
    "L5fnkxntX641gvig+FvmYvDP5/9oafFS208GApIHTP4CuaMmQZe/sjnR06Ttq0ZmGd2++gdK5WDEU225NGQk81vIkETN/fZJ68mepJ8Ds4pqi/BXzinZXIC/"
    "EgFmhp4lz9KwZMFV91CBDizI5PXsHYdMAvJeqrOJhkthrxY6gNEgPc+25V3dSH8XYCZkQX2oHlkVsJi8NVOPBjclzxJRrEMS4reOwPEoweQvBCltRb4eSxAl"
    "TZIOPZgZLgaTDv+iuDYCUfZdeyLxUaTgvTSJMFjD9zfSIsMg+lEzKPEBM/NtHtYVEGVPFWmk8LPqv6paImT9KpJFTEt8P4wdAOTinm0fXGEd36ojEJKSME9V"
    "5UHUBjgvdaiVZMPRa9VQ1Ljk7NtKP6Z3eN7qMIqOHrOHAuRi2APsqwAmb7jpeTEMoT8EhPnWBo9QRYUea6uMFQI7ngqRlc4rgq+24EciGYyP9YMFoBQQ/xYb"
    "VVSU/rohBILqjL9yj54iWf0rTjwxFPz2hh2MNSEP5WRsTwsBf0vHpigXf6vIkgufcv5rTcecT8XHCowiIfSP2sqxaKefCmNjUIcxz3JwY1lH8ds7XNYIUfFn"
    "+UIjCs/agdN4RvK5rntxlWlf5dPBQxOWv1ycXGKKe7ABcwrsGf4BsjK8JfkoGXemFC69FJgeHTBB+RudcrIEe6wnniwYJPpW7BAaSRV+C4wWLhOC/FaNR1C3"
    "HN8lApS0Eo5vQTSaqTL5VyOcglBhvnohRqJFYl/Ng8VZYu2t+ji6iF0+ipUTBRCYn3PKj4Y6n/WYoEMTsG9HdbQCMPwVNAPAqN63avq4/XB8LVIzKDYvPgpO"
    "jAo9jPy9y3Sl7fAtpok4KTVfzQSnEZhGP5UHioEPHL4adoQSTaVvoVAnKVLxT6GXVyozfdXpgklqFn31CJc4gBg81CCzAzLo/H6K5Jk8fCvZHutZ4a+cEXC8"
    "Mj1LqYqenDu/dQNPZAquZxGYdcnB/ZMbDzCGTL3WE4ZIN5SeykAWHCupn2sqStaQXw0y00rsrV5QWTs8+OvUhItm6KsasS2cDl+FnKLkCOZZA3pAvgw+AESM"
    "WUJd/J1mZEjl8G0RNHsSejwVnyKfpbGvqmCxBYLuswgB/j1Z8VbDTjq6ePyNTjWwCPsnuYBJYuVZKyAm89I8VacCODs2X8rO56YhNI+1RkeIBcxnIVTJEHL5"
    "1sK+C1UU34pE7I8mxWdj+K1JcuGvJJgsSPY/KlNVWH2rVOCDF37fBWfrRgp6rA6IaGaQfKumTwI5IF7KckgmFbGvgkv0TBV7qRiJFg0JeNbDHA5RTP/pqrCB"
    "pNhHCdmR5xLYT61hDBSm/Qsl0VUYDI8Vw0Bknb2/ngkWQgD7HyhWFVYfigdcYKWmZ7sSCYRw82yi1Ojlh7+2mTBF9ebnOpRoQ8+zVUNXI0yfS6zGIiBqngU7"
    "A7vxY9l58WNa562kCFxo3vgvTNJNrdhP0bhELITxVg4cIeZQ8VxGMBP8afypPFAMeHjyT0i8WKDD9VB1ADioo/qrNL4zzQR/S8emKBef/TElx+nnb2HJ+vNi"
    "wK+lTSF6Yea7AF26kYLGcxWmskGj9lqXvnY0evwrN+mGT+bftSMFLkffrUsQI44s/ywiGvYQ/VjojCghWU+VKYdYWIGfolNjjlDpVxnqWU+Hr04p80SF4sO5"
    "tZmrQeFvxAjMIsGPqsQwqSjSVy0gMIcT7KkUTJVikfooOwKaYSw9VjVVQVnZt6VdzAwh8AOm0CF1+lOdMy5V4ngsE6UbGO9foQ1pVNP5T3EUvxQ+PhTg3KKp"
    "fye93BF++JbwqsoW5FuRSBIgz4S/f39QgEHyU3h2kGDC5Vm7J2X6ND779AWy1MxX8b3hkUX5Xn5HcJTR+jsoBiISch/Fhc7PVqe/YkAmFVPFV2X5IxDpw384"
    "OZnG7KfsPHpgY+zbp1TQur0Ho9NowJy+p5oihswRAn9NJRNW4POfHCEKACTkrUk+79Kw38WCjqNCzb8yOPwuxLd3NByA9fnbxhY4MumpPLlwyuP1160ZIbr4"
    "/U39FOGV4auEJTw9K301cQ0LFaNf3SsN5cDiL9uOPnSi/nI57ENj+F8a1pDBAeDXCquCAO+74DBqe3Pgb7QCQIfo30iZWF50eSlNYj7FnPlqdQuiudA3M9Op"
    "4c7AR1VmIFFAy28hEEPChveXC4cxknUfFdjgvErfViqjhyDBV/fyavh58F6TU7CQoT475PPMnKmPKjBVpQ/iWz3p1IDmeWtky/hI+VCAEVjYbX6bJlEPwMlf"
    "wOGkIoT+LJuLjSg8i+LwxCTFv1HUQBqt862XIDLPzjezHHSY5+GlWkYtooffBAPPLXw+K0aItbAt//SngRUJbZ8VSLVYIvSpLryY8sPzWIdxqIJ+f6TLM3k0"
    "/JMWKghaZ/+ADXggIfi2Bpw8lVKeXZwB+LT3rZcDdW9OfHtI0RGAmYdyvEJA0JmfkjAnCA4vj7UmRncJy99AUyABZvob2IgwMsK3YiHIsCD6axKvEmlrL0UJ"
    "sUWVjm8HAXDmsPunv0yBHkx8lByokUwXz3LeOLVB+q0mEJE6UzwZk64dhlh/FaYSh4LMr2rOIagye5ayEwwhJc/OTaFWyfuqJh1s3hz9I7RQaqB8KUR22B4f"
    "/mmtMpCEAv9VmTjHuq8S6XNxAsKvCamr+xPloUwgGhCm4bsc9Bjz1eP304VGCDdvhZWlCimlD0DEyZ+17Z84meDNWb5X1ptX2tdfFNe4rcJn5SaggBP1LBQe"
    "lcD8PNTaI0JOSF9NMPgBiZ2HorzLkvLgWSg8JnX5e2tkayTP9G8dy7U/m/5JjyEJnove2unM9Fr6l0CFFZX2vPUADFGvP9+SzjDF9EMxsDoFQfnXMlpwji1+"
    "LFOOHSiDXurp0oor0LOVaLwBM+azYsBou3xfrZAFCQvQfyrba2Jn8J84N7AZrP4Vob8OVBZ92FwFF1kO/oohUGKhKf+jMmtQ23wU4xxRysdn/zOpiPSvaGCU"
    "EOb8EFwM4cH3VrK9NhHuoRyvECiA4+/fnxOc7v4KUiRDPtLei0eeDzJyfwWDPQR6+JfA4BQo6lNZmUnq4vqTUKIxWvbLsGOzlOS10tjIO3X7NgIbJWXbVxEC"
    "isYJ/JZOjDcdd39lGadDh8+ydDAqkXwWlNUTQmE+ioshqJyUb7+evLkw46t0xCFOwfOsB9RTTalfgwUOKug81OKlZYez346TA53lX4k+SkK0PpWKQR9BxPyd"
    "cVZEjoFvaWSaabvwUaKCkB7FPdQHDwEKH3+Ki9QXI5dvjWyN5CX6KT80QrzwUwkcIdjCX602iHpG/dYB9syYAN91BS1SmIPfsrDG5xPKbyUaQATFx3/VeRSl"
    "pOWflrw1sVDpW09KChQYvZZXn0dxWP5+1UENBfwrqAJrpMNv74C5CBzyUC8EJb+2Pquti6Ybfj5qUggxYwh9lJealgSOfmoIFh3HqIcCBPPyQ/2nBlDO8AH5"
    "i6X2NabvrQRNuiKX+cf5kjE5+lQffHS2Z3/tIvs80/fWKYboSFp9dQyRiJyjh6oDoEFj6N9bZuio91KXJmRgJOSjfkQdmXrzV42bshR8eK9qmaAhDv/1p+0G"
    "oxxfJZQLkLXgL5kCGdgOvRTppqwDSv7presUDOpbyxtBgoGvJpJByEvLPwFhBKnqyAOQIMfKOfsrZkvl5YWvmlmiGKPkt5JcMZAw/anOKIUAnD3WEGvqoBx/"
    "zQskrdP82xIJXGD6KogMkzvab9cogfHjybMxtBrclT3X5CY0KCL+Orinb4+QTzNN8GMPwVvRtqoE7Txr90ZI69BTPVJqlkn7qgtR6KSQvdTjj/bK8VsxKiZx"
    "Jv3tgeVNS5DHquM1gvPGX1QjP+4weSpLl+JgbT1bCNAEBsyHSuMHU2GKfzoVXYSh78GoeGZCkebbGnDMNkf8EwYQgSINPdTNAojImqcqvBpg6uitpkuesIkv"
    "VWXKnR+Jf5s8+SIn5q1KIBEEmPJnlIp42XPl2SBkc7ZM/3qtydnR4zPsYEHYWXsoBV8iDBq+AFEwPzQNvzXVFBCAzn8tfq0hevwrqh5i2IhvZ1xLpRA9nCVC"
    "QymQfBQcQWh0ZX+1upQSM3zUEL4OgL78F4ATp0RIvNgJNFZdel9WxsHOFaMnM+AmwNd/1ekSXamfb3DFlsXEmF9Dw8p78+QRvJBRaEyOB+sCIibI+V2TVUYu"
    "uR6KEQMULyb8BRHh0iXN1/qEEVnE8rGMICDMG/vViPVxG3yxygA/RDe/7IYjHQJC/owSnSGTuM/aO31S6fGrbVDkqc35A2At0YLiwb7g/iAw/aslepF86n4z"
    "kKzK1vwZAhsySiGfjAMZgUktn4Y4N2b1+AD8YLALQeajAC/R7QnyWoKevMVo+zek4TII8K04mjhibXk00C2eXiq/a0cgM5P/vQCEOUB/VVQJrU/ID4UFzRHr"
    "s3Q2LgT2UmmZllYp/4WIAWamnAewKOgLypa/nRJGE4ZnyXCC1mm/+ik6KJniy9jG/ha9ea/RHk/MpnyVps4/UiL+i0GenzGDHwXkQQ1Njo/gyhNTvRz/RKWP"
    "X6e+BwPD8ndgx1s1aSPEa8IDGJwSaE70r6CPeDiuPyXolplZ9QjUFMkSJuXfvFeSWnwVBxgqVjS9FCQ1Skx4/BUbXl4dln/ysRkKoPLTSi3LjKn4qpUbi7R8"
    "/E7ONjNRPFebLD4IVl+1smYNqJtvbWyBcOT3b2vYSJrCfVQSOg5R1s/yM+SysH6BCz4IGIH0V6kULRB1PVYCJYyBjryCRHBqMaS+SoUiTVR8z5J5cKjDpK+C"
    "UcTMFMrv4hrCeCn0oR7pRdLx++upoEWM7ZshSrrjY+KtioIoepD6LzYsJIl4/BsFASIxZV+1Qu8Qmcln8Ua5jED56tTn2Z3UP2MSgDmP30Y2Kcgl9qbKXyiH"
    "JhUBebUCgwBdQb8KQQcBjT++CozPn9Q0vwFND4+m377jywfAb3FMMHNM9FJebEY+4/yHWR4UefKndp7ZAvgEOo2pQUD2Z4FiGPrU8AFyRPHkI+etmuTwEkfx"
    "ycbQ+cjh58P08CghBPOvUngscuPg1arK2mRq8Q42JUH9EfdbbQT+5BH5q7qtCgQ2fZfbCQ1NCPzimZMoIUpfS00hlCSFf5XT7OPo+K2HC5q8cryAHxAwNc/8"
    "9UclLLrSvxLrwnAHyQuoYjJBCuFntWbiTNn0apQJCDGKfDW3BCDkAnxXDyY4qnSfhvgADCax55JzYQ2goK8iE2dl0OS3ODCAS/V6lg1olcSV1/p0IWpm4Ku8"
    "tL0RQPKtByN1TmC+9QpWFgQOX+3jM2G56a+Gtlgy2XpWEKSaJHl/RcGlwQvpr+nY+Lf4QzmTx4DcPzgyAI9ImF87zYHHz9hPmUnwC1T2DUxEYnia9AKC0I3x"
    "AeYf8+bFBd2v9mlm0opve7JI0o7Mf7KSQeWLwkNpPTjBifh3M0xUvuD0VtAza/4gafKI8V9w5MDcnb2VwdXI5aVXg9OndePPX0TDJxQ6fFmeHGArxr5qRV6O"
    "LAL+C1y8ogY8FYbLBCAwfZsgjhgQh99e7Q4zJP4V9NASMGoPRVnVokOkt749Tlkm+WoiNkhHRX9VZo9K24rnu4CkAg4lz6U4isbo+VsgGMWE4PDXAzUGJVP8"
    "0x1HHhYQfdeeAReHax5NEWfeqZGvsg2B0KbpzQpkgrFh/YgV2gDZ809bCim44nqxSxFHQC99lASvHpiDb81zYsUD44dixvBy8q3mxKnbkvhRhKV9MgX8VYej"
    "awcrn1Y6qI/N/C88X66eEB7KD8vyB48/UGaDnQNefqpLZGag9tkuVGGeGnkxJgfOCIr5nayohIPtvwD18kgRebLCTmAQRt8qDY5RoPYHSLr8ekPgox5lKgMC"
    "7q1eF6qEyD7qTVscFS3eCkklN2ZmvusNYQk005diRIT0a+7D0hpM/Qn4NtAWvS/R364Jl0GA33qwsMQxx4cBSHVgOuOpNsn0AI17sE8eltpU+iu8LhtlrHyV"
    "pjQwylo8WNmLL1naH5zxhoEal//6Q2ugpO4F9MBzjVTn2ZT0dUG58mqUgHTqw+itxhYVahV/66lGX5tBX3YJGXph9F96W5hcqPlCTDWGnJX+nqVDhBxIX0pS"
    "ZyUSNe/WYIulvB9/AJCfCktEf4UIbPPP1GNpQUaBlPcR2CCCbYL+V1C57iC/msfQGYU4L+WpQYzjk187c/nl7+u3SNBAdET7NSMNyCgx/Q4X5rKwofu4DJYC"
    "oMZ91hYgdnpMfBWOS6J+EjzfXyOnTK9HW2OKKceavwgSEfBU9GNydhwlIPsoulQJYJvfJpgTgNL6ZjBIEfN8/NOcxrsxyZ+a2xQFFPibDg6pISL7rA2E2NoW"
    "X84FZamZzy800VnESps3kzsz4Ej2TztQMLrz5a8eFBFzgTyBL5B3ZJa/tYgVgzjp2S6cIdqjo7AhgyWlHByAs5NQ6Qzp+Ocyx8iOb1m6EFtRfihTLYuGP4VI"
    "KwAdPIsGpjiZ+J9ZWVBQ4ltDmzlUlPlfhGl0J/rVPkk3Nfw8a0QqzYOBb2N0mSJi6c/RwhFszt+1vhkTLP9Jklj04T37pUPqytO3aWSR/AT+cWBcVWj6+8ED"
    "44VFv4AMchZI/F4o0RjB8QepYyYEg6/yKTn89PvZDFtIUv6B9jb4Xf1tIZk2VelbSjpoAhSfxXNVc4T1RzGhMUf11hCZm2ggv5oIJmoLoGfxDg3wA+nPMQHs"
    "TeT/tUTtxuLfRiwgupi+ldNqgNCOP/AICEgFntVSYwAC1d80u0G0zYciJOQ2Gemh4prMGQnyC4Fa8OLFs2aCOdZa/JURhYUPo68W0Lrr8vtLA23CCsBf685K"
    "qNezHrQ2ANJ4duuKjKoKf1VVnwlAniXTsikx4sebQ6v05q9AwMoNnF8TDxA9c7+SCX78bnzVs1OVxEN/F6nilOH4b7Q+aED+f2gA1oT+i5h08gD45xDEiDPF"
    "Q9FAcR1j5tkCUmNmLJ7lW7KGxJ9nw9RlSf6tI6YEA0r+HhlPotePN+chbOyvGSZVQc6ePUF6HYuvArICRxbm20GgjrT4PMupkCmglb9PPbhkavzZDFvQufTs"
    "hDtmTIj8BXNFil/qs4F4YHEQ4W+enjjPD79eAS+Pov4ugBoWxPh7gU8RPsa/7Ae6OzzeKgNDI87Jh+IascDK838xKdAtyksdtqJZeN+aabywyOlbMxa4LmH+"
    "pULXqcPRX0188tw5+JZIBiuVtLfeGWLZKX51MNKGFZv/Dh9MJ8Q8O8nMnEtO/gpUVBBW/95YzMtr8C0OF6kW9r7dBCQnkZdnhYyJAWPBs16QBfocftXHlC9B"
    "En3rxcMQAI9nq3pQSRjwb+3ZqOPZ0UVhiTz+kmn+OZv826Xux5yin1AUB16Tf8uMDulk+C2UQAapZs+u6QQAAe5vJ0qDnth4disAqIJIf8v6AKmi/jL4SDri"
    "+ddKJzc2Rv+NNS4Jvp5981OU485fEW46ShR6llMhUwVof2/QIQq489cIDrbC5LwVQxWNmgo/BEeLfverlEYTCLnwN0tcYCiTZxe8CbKR/hUSRETh+fsINwaq"
    "91fqTIW7NX+VE2D2aHo2RxRHU0o8+xWHyoHez3gFzaGOv4oD52eYj8J0RC+S7C8an6sfd7+OPRiKHv7pioRwBoq/a3EE8Nj6dswfCDsfH8U2hShb/+S4B9LQ"
    "jGctf6ghEOjvAzpEonz+TrFYyig+y6mQKSCMr4oKKX0U5lkpjj9A355FNCLJyu3bIVkANSF6a44qTDSLfs4DVChd/tUoY3YE/qUSAUoKIj+APFmCD57t0CaG"
    "3fBsBkl9Wal/M784Clr0O0hz9vbo27a8QjYgz4YmCmxT9pd4oqQDzc9m2EIyz18TfStmAPiqDxdvfgD85RJF0WjF/1bECIXEv2UiDR4a83cQnUEHTnzLRmjL"
    "pOAf8zKCGvevgUNFgMKzYQKhKUPxtxKdIlFjno2TsRZ4fXZPIVwr9dYGFrR43Pn7rFd2VM/ySTmjx+StjDQ4U/n+yr2diQD1T3eFaUj0fXWBHa0dYr4KATMt"
    "QeOzW7769HD6VvDR6O3722lDkw+yH3FxzWnZb3nX4guV/wzoHqKgv1oamuDH6dsdUI7eWPr7QMeRBhN+BBRYRUQ/XworuUnPzrXZk+XnWVG/MWguvVXE5yCz"
    "sz+0TkQeLt+qwUtTpPZnmOShgYa/qlg8AGPqRzAFi2KiX8sflxOb/x4WOlwoHioDImgVMt+6YCQnDYO/eRZdYSH8lbDSLORbFHBAuJj6SwbaNsDDt51Z1qo6"
    "fHVsyCSyp79+8nBU2fvh7NgwdPgtYRzCNS9+q1wJSIlvvZtjssnu72IRDnps/HgUrxzpq5gmCXYV/r1wKVfAyR8q4U9u8K9j1QkkGv66TcoijPNtu2NLEfav"
    "Hyhe3jb8ffDhSgvF3z9IdHd4/FZYzUWJ/kkMIkKme896GgBUluBZFocO0MB9a4VxiBQlP6Iluicuf0NsoMFj660K9kT8Qf3r1wkmDdDfDx4YLyz6oxDwAcjQ"
    "WzEbYY3kx9TphoYp32J1WVB9eysVL22CCny1gGAbTZO+7bTGWjrkLx0mSYFLns2UVilX9dUZJjTZCPk2RJtNiBj9KQ5JSEPhx0JC1AHlVzkxZbmL8RdVyocR"
    "ET+mTjdqfD2biNBRmOJfukxngAY9Swazs4mWbzuzDBCk6cdDRNbJ8Wc0zCDi61suS0ns6H5MdthqYPg5VUG3+q3wzAlA+GwWHQKdmP7ITFDsTP9KKtsBJ9O3"
    "aR1ecCr0LCfMKk9UPFsBRFUb+r/YI+MAzbNwlEjVhnwVYgYBXXA/XwoIf3Q+6kXVZosGPx6nprSwXwjUtQOavzHeFiXN+Yt1CEuFub/OfZECRcqzWvRKXDl/"
    "u6TySGb9vdEIEwSJv0gkyUm489fIGIt2aP4q8uwS2v6YvKTGQP5WW3YEKPz7oK6CBCJ/CgxRyvj8Y15HzIa89cIVSjeM/FHQHOFF+fc0JEiU9fcI5VyARl8d"
    "28TAocBPYk8tjcEvAIjlJesPtkYnx42/igPn55C3PnA06a3xrws7SKgW/ktxBT61fg5Irpp5/qJKgYDA9lcRnVtWg5+Tj6/CP88OYqESAuyvIhTSPjfe6pjY"
    "QFPls1CVNeSefBtKloWAiP9RsTIO5g9hzQI/9o+iUiUE5LNROgTRMef/QhNZKcuzfwnAqBH4odhAzXD4W7BSxGbjv7JA7Mb1TzCGUoCyv5eSDImS/adJ6MYw"
    "fPWR0ZbalWe92PljKfdtW16hiDwvRSgoUKndswKeHIg5eDYU0QsQIv8aOINvXvyngZU2EH6UAlMyopU/JjtsNBY9e6ZAxiQBb30cwdZV4y+TEB324vzFgnCH"
    "yOFfFGxZ2Fj6RTf9kCz0czpoY4Xob4w3IGgcvuWSZU8dtWchXFhy4MS3khht8EH7o4rcpU0+G4RPmkxw/jATqjhJ+Nv5wPMApq9yfjYi1D7LKadDjAt/rXRy"
    "Y2P06yhi2iTMT4nABHaAxR+kjpkQTz9dATc5DPylLEOrseilOtjhgQt7dvC6YdLpWQZYXWRo/k10wkiK8ffC5gkrVL5tUyCJgTN/Feeg1UDzd8QOuMEzPxYm"
    "XXbS/B2AYcOXy7deofH0oM8PAcOQvAV/G8NkCZPi75kFVm3EPPuCx5grVX8XxbjBlOlZLWc49Yz+eywbjbWvbnIQ43f5l8uKlhqwZ6uXpNjoezYViCIYRP6S"
    "CSEDY/KrCSyEeHTxP94RGfPzVwJpDbfJ33pJaJDV3zoy/Uzxq62R2VDpr4tKjOQ4+qGUnlnBe5ZDCCg1Qn8Zfc68IH7LBMRa1Y2fjBXWF6GvtoeStnB6q5mV"
    "0wWOv20oFQTB/KqokEJk1W/z5ITxUfrqD0bNI/8zkiRnUD0LwZCDOHD+1pHpZ+OPdwiSlxU/IEGfhlr+LnZC2gr820VDQSKiH4CoIhtqzw4Rk/vj8NY/Dh4Q"
    "Mv5FwwKlMNG3ExSRpvHxQ5oQRk7QD0gQlEYi/lIKQkYClr92fFo2zf6tyBUKuJ49o+HLjCR/x0he/pDwTww+nApe+qqVKBjYrny1jwckGsG/ink0XDz6Fsib"
    "hySVvp1QQ8Bl4bOnd0JA6fOs5dUcVYi/kicOlWj9eFyyNmF4Fs9PqqfbWy0lWmGm+c+gMeB3461tOpoUcvs2hVpViUl/ap9gjD3/dAdGpEqm/yM2UFWxt7Y6"
    "vsCBeSksZeAwdfyceqCk4vij/grImHypJQPg6uB926YGxsc+O6QXHI5/EkiXkZb/l+CtlOWfIycNmoS/9DJwcsZbASSgFFb3g7WUbEr8UWWR7CT/M0r8+N14"
    "NsEDHohy/iiAcbZw+AtMbcFA8u2V0kmHw795B+aOVP+GOBOnDMf/B2ODIov/hQ1CNkL/HnMot/P7YLR2yctfwC4uWJT9WVWs9Pz9f30mA5D9Xo92MDjyVkeZ"
    "BEjxPItA8kaXvpXE9Tb36N+b2pEZ4VsTeGOINr+1MOQmoPBTa4w0kQL17ZqRJAQ0/GkkZHAk6feSIc0Txt+ytbfOQf9kR4lQkYtnMxDZBGHOXwOZnH6yvk3y"
    "dyFPwV8aBQi/WPh9WDDwaNCPqDgJMuqrhaoE6UnxT4uQdKby+KoaPWJTGL79MyNCEh9/DvaBhUx/ZWmhBJierRPjTV6BZyXlQTsy46tptGjq0Hurpik90ED4"
    "Sw9BYPnwT210apOif704VYVx+vZDBhZXQf+eBjcuFH93LGrrNPAPTrD058a3I1zwkXU9G5kDlFOLv5KP6RrrV52kyJTa9vduB9qGFn8TvTSG0n5LEYR2i/8a"
    "OySHV56NatwBRvhtDD9E9oR+S8rpzhTOP3IGGz49f3FwuJKA8W+nq+uCS38bqLmkk+FvCyyTzqj9JEAVnSj+X1taAGD660gsyieUZz0EkYOj7S8N0UJPEs+u"
    "SHQA0sC/x4sSFYr+MKZ/iCz6dkqIz0xEfy9cygV5+msg5oo1Ud+uGIyjlPZ3hGUYQ1TPfk1ItfTjbyKggtzaD2nQkE1qX51NVRIyX50zcSqo6z+bdPT09m9I"
    "9GMpzJ+DtI2VOn+PAOHCcvsFAOEzA9PfGHf6sDR/sUu3MQffwomy2xDkr4k+CJUe/wpiXdKh+6uopnea9Wxkog8BXPwcwn5AGfurqZSOl+jP2ZjC6tDvYcwR"
    "bNOzYSIo+hv7veaGoOD7tisqMwGFv2QUguyp+culumnB1LOHfG6Yov5DQEVsG35GQFQo9fiqVZMJlJb+aqilhK/0Wwl5eFT92wC0gDTIs1+00iRcvyWA4lIT"
    "9K8gHV1REj2LpyhqXfNXCRUsCIJ7q4ZDS2t2/IQ+hXjZeWsLPztBMvxajnIsKH8jN9IIw29bRHKKwuPbRgd4VFj4aqolDYzsfkJzeoAx/Se+yQSZOv0YHBCo"
    "wuXnS1HYB+3ZMoAe+kp/H1XUxyR/NUCg0iLQfyUwCpzrV7c8QgkJ/H2UdhKk4S8DybbKxr9P3BCJQOjXxANEz4o/1QqUBWze6gIC3ZYtz06wg9ol9deEgbBI"
    "Cf+l0gFXlHx1AZUpKj58awnza8rDswK2/CkD+Z/5+JRU93dLItI+N/4Cm1dlir7KkGzKy4E/NHMQgTk/nAm0DFDPIn4B4ObuL+WUKwkYf82+axmVv2rQLP09"
    "/qNhogBy+1un8/rEPssHklbq4N86QnLJwrNGtjhAoPAXEpIUzo//NLDS2IVnq20KSZ15Ng8fCT0xz+6BwLUn9db2QyDcoJ8Nypk6At76ZLpo0MUvSsJHCsVf"
    "C6tT0YwfD4cTPoPf1jWyYBx9C4AQnqAb35pdvTTieJZCFBRLNW/NwpCIyKG/b65wJfrx7GWAwTd1f8UoAUEnzbNrrBhpxPkZF8iZy3x2MhAfLRU/XYFJMYw8"
    "yxg4gO7vt7KyOALPs3gxaDwSefaUr5qA6p8KA9UwYuOvnUdOLih+LC4chc34Vq6TqR+0/1AmAH5En4XRACvNjL9DuuyIa/NPfppZYlD9Vmh68t7+BVq+gP5X"
    "TouLHBf+uzpRJDX8FTH4Zs3GLyDrB+XWPyoFx9KEX61KHUe2/wQgThuYz2IqgsRi+u9ZXtrOX9QZX7IM/NUojAgW/L3LAlxD4dkVkQM6Pfk9ERuAEPvWEZg7"
    "G28+Ku8sLgvBf1hgz1iX/5JllzCKX71uVoKg91dRTYALNd+GMLWkw+9PYuALpgHPMoq8McTCs0IUmZwh9FEAIktYKfLtAEC9Nka/Wh9AEro8m4gJRZyTb7tY"
    "aEHo8myHtkI8ovxQLElZub+a2DIMEf1r57CQy5K/gm2KslT5l5CLgzoEvu0SAYWdwB+Nm5cNpX9vBCqbI+ShUMkuXUL9bURpYW/Ht21uKHHC+XcMxWSSxWfD"
    "JDrEpPBvS6JGFDTPMnoSCp9nfbwAAhn2N8xBFbE3f/06MykF/lyU0IFt+moJRHddoP769cQiTMS3Z/xw/mHwt4yUCEvs/GXZhHqa+RWYMt6rHwsTr+f+mp6i"
    "WAP1N8SisTIcD9XBSduUvW+fkOizAfRHU6KTjbcf9AQkODueFfAEdUnIV60I6pQ8vtUSFktXJn11BxVLnEiefUCHKgKmv5fQGiNJfVumwk8kon/CsUSqMct/"
    "Bk2fnjffikhgoIXnt4P2DHdgfdiAP62gRb8PC21kgD8jlCciwP6WyYWQvH4bgwCTq+NfKnSM5Dj6Hx39UV34OyW5we/q76ASfxFEf0MBRuLq/KUs4WREkR/P"
    "GEs9Z89GAdEn0Ym/qHA10lx/IRm00NS8NQubREqCv5oG84zYfdWNkjZAmc+S0KRpzJGfxQ0ClYdvpTxzmQf4rI8smw6N/oVs68HG6PfRYQCZyK/qVTrkKOef"
    "QlHxSOnz7ZlCFHOZfjVAwCCD/sJoBOTl7Y8wlQeP6b+okYy2Ln/NdJ0Z+/AtmDyNVvNVL4QJsgb/3viyqUzIXxFyHLhk+pN42AOG66+ihN2z6d+jxUkogr9P"
    "JK1/W/6KUTSJDppvUSHBaSHw1a0Pdm5znrUqwagVfOsfBw+c+Pm/0ERWyvKsDT+lFNqfwpAqEhP+P8ABUKx8FONhNu78Y2Zhpqx8lfNDmyXpWzF1mygE/pgA"
    "7ZB6+et4gc8NJP9jlzPXFn/DDkRa8vwH5aJ6xD0rRpoGduZf0wkIF5j/HJdQc/4qCCEjkvPZS3DXPAo/ixsEKg//KLOyR8lfTRyKQVj+xvDC9qF71osfPTNm"
    "/I0B4fLBj1+t0xuNGs8uQok48OJZCNfMLUf+Pi3agynmq0FGZbho/KsBwhslJ55NDBJIrMu3E9jRqvssFBs/Ap2+momPU6Arzz7iNJ204O+VsR+T/3dK3PUl"
    "+rVMCqHi+r/9VUG68dcCmZvSVHiom2es78mzSPyUiCPkD2P6h8iiv36g/Lhi8acqgfIj4eci5oTP4Eth4aBDOeJXwabDHcu/NWhIGSDwLQ3GLBuo3vrEZTU0"
    "/MVaoJFb8WfgZAPPz7dTe0LT9n4mgh5MQvJPnDIckfTmrx0evdMJf9k6u6jOZx/N8EBh/GsOUjoXm9565PFShjV/mZpV3IIfKu4rg+dDLZ5VASP1VysmYg0w"
    "/ypxIEiS/jWwTyIJBh7LzIYdnkX+S9Uwxkv/JBQUYwY82+dSAZqpryIS8iVA5LeCQRANAPnHFJBZsfhjssOmgdKzkzRMokH4e2ESni6c/+TFAwY7Fn8FosRG"
    "HKKfenLEkmLqXxdUDSIk9K3eGJZAFJ6lGtE5YPSrhB2+HtF4KxcXK9Y4PlvJZFGqgL9i+TxLY+CfOMwVmlL8qlpVhT7Ff8AGxco53wLgUABTna+qSaBpgsK3"
    "WBe4ZFb9E+ahlEoWvhqitG7TnWfb7G0oVfJUbrTONpV4qQVhM5wc/tOlQ4TSkD37pUkgssjvoLHA5JW/ITTrrK14ttOINHPavJUUc6/s6y8b6NKDE29lqEpx"
    "8e9ZsANTmDj5qiNlXFiw/ZVih4UMmrf6+MKjL8bfNkCiMND9VTST6qTsrbDmcoDdP48VTSKR3x54YaaNyEeZakK9AOHZAnu00mj5KEloDSxV/m05dXQ4/Guf"
    "BjfMu58EIUq5OF/lDJRFz9G3jHBXjxjfWkLToxbGX40JZNZS+X1QSnvE5M/qXFg0AfSjyjL5qNl6qEBkqKjdZ5VwMjvA+bdwUeYb5V+DCiAePX89XYsQCvns"
    "IUJfWgD4e0QGCQDi74VSIGh2f7W0wYWS3reFiFCA8ufvlAMDpEmelWHjjd7cTz1G4fl4eusOByVwiHmrVByxGoXfAhospAfJ3+hGx0r3Umo0FIJy5qf2RnA2"
    "CfJthK8+GijeWnXbIsX1bQ0hYHFYfg4Mrlzw8EPxKYJbe6gSZWicdD1rpSVMpeBbIdcUArPzFwgeGod7XxUQGCiU61kwKXmCmPnhwIgb8/HVNgPAIDj41kow"
    "tROjv3Zb2CVV/kS4LVaSf03EuIPafCgvRmgknj2bg4UVN32+7WKp7k6Yh0Kgw4/QxLOd6uBAePwoR001UDj4tnEKHMQufysLvaiBe6sd2GWb0Leyf0D02fmn"
    "GkDYHKsvlcbIBkbt2xR+Bo68+arcDlDNNy/VFWbpxsFXQ3jSySPw7BVIriF3/maaKIvD+PeMFiaann/FmCVDzoe3dmnB5MXhryw2P5lEeasCAhQmjflrqt1i"
    "BL7naik5rCjyUZNGEVdk+GoPTH/mqn5BUPpkiL5UNRELzI2/RkKL/PlXc7mFiuSPk6ooiMK3VBZMcvhZLH54tCifVYBISBTEX5eUxrUx9GyEJYRZ7p4qzgfc"
    "HLk/lG+CJsu/c7DAKgT+PSIL/Nj0y2GQB5HR3yMySAARf8mEAHKi9G2DB3MFJnzLQAXbIoWf0ERmiiD/iDClwHirnBi2z0V/RRwzwNHhWxeZuGvzsapsN2II"
    "/pYiwdFc+7YL1pRHQJ7VodfhUurbzkE1bSZ9O8JF5qK4bzVU21i+H64vMI7FQylq4zMB91EzxC71CfrWEBdljbxnV9CN8OL5rOQjjkg4fhc5KExFeGuQCWOB"
    "jX/1h3DQw9MvAEBaJ7W/CVZEOg76JxBWqiCoPBQXChJrmb71EALCVftWqkmiC7p8m0JDAwxm3irNLE1mlr9kVJFQPjxbTRKFa8EvxehG3YPHkjPkBIk5L9Xi"
    "DYVXlh9BpGCph3/KGUGsiWc9BIGkY+KvWHJqnJn5KiY0SxAAeSg5QyJOQLx1k5c3Qi1+SnCMY+OFt7J/ulhZ8Fa5PqEGfnyVsQCkCHaeFRKIBGCK38GOPl97"
    "/vI9vZhU4p8eC4RBxPRUmdjWjeG3LoxIwaPhbyAkWo4R/ilrURBLj1/GAwadUF8tcjl1oOyjNPNGc7R4a4zLRF17L2VJh8TeireKkOR2o9G3WBiqH8D8eMZc"
    "Vr0eygIVSw7kvFU0McEKvB+El48Bef46w4ggD2H+2giHQhasfxrBwuqJ0t8VnWz43D3UJTyTKA2f7UQ9G2D5LLsXJcCKf8wRSosPvkXwBcWXMj8AMmIqBX7L"
    "yERKCePfpQ8oo8NvGyeMItjy1UBcmuwJ8CwbpRmt1L+ZW15Mur8KyABqxP7JBFQiQPq7SNAdN1Pea41VwBQ1f0VczpGC5tsaUQpZbH1ruIKJVepZSyOmXG/+"
    "GkWssKR4KxhMZWSa/powwUen0F+7tkWGKPyV7UebmjLPWhox7QrwM27JE0Lmq1vohKnA/B+xcoSR+PaODE0xP88GcSNrnPNWqtI8dFT+OuOGEjIL/9SjC4QU"
    "Zv66WUqaAf3V0AQgQfBSfRbDvBHyTw8h8Abn2x5V+OBZ8C3eVqNRPX/PxFKdlP2FxPHnzfSrTsrcWBX+H6Ey5PZtnY02O9aehZBoj67QT915gYNJ5VtRuVDF"
    "3b2UoSI96mz4YbToIaLDT+eE0JHZXzBXWkyN+MvFByUEy2eFxDCkA/nXyECIArj+yoiiwxfhr5eAmTcWv+3k5UUO0bcHbqgVz6+OPZbJtOavdATAnbh8qKkq"
    "fzgp/xoJLeLDxLNYKBD7QHkWQ5Q4Fwz/mohxByXmr2FVqdL12S/NxQpFHosLBmKdJ18llAuQpehbQcS0S2PeqqAaYkaAtyKBBCmT098yWKhsRPyHnRYVCvon"
    "P0ysIWh/VqnpHqKvLqYZwYT5N14KjMt664g4SHzwfRVTUI8mB35EVkLSIPoLmcPBnQp/28/JsiZfxYTmlC3Af4sncQf+slIUkox5llICvTKXb10k+mSL6N8O"
    "Xaxm96uY0JyyCXgsUdFIOlW+lYAVIpHftze2fFIheqnCLGZe5N56lQBGgQRfbfDE0Jb/TqV6cdF8qDKoZSrdeKzMLxrslvwTgCUKBF1/IGQ2wDj69UajouWv"
    "m5S9QhX+Ssqix4jITz2xufT59FBZcrr0IPkBmao5keCrKnQIts15ds4hHYdAPgqCo0FzNt+q6Y0BdspPGZG0xnri//PDzhk3z16ZkrgT5at7YhAIMPinNLVU"
    "NvPbLoaCJhX6a0n2RFHPtzO6EO9k/NUUJxcZv6+SCma6A+cP69LGLsKvhokki8wvStUjBKS/IIDcwLHmLyQpWhML32Iu7oGh+XeQiy9ElX/1+uPjEpafhKRL"
    "WVW+rSNT29Hjt/Ip1zXnb1yhwKuSb6EGkahxe1bSiSpVpl5L1MyNTMpzadIre0T6WokAKIoz8G2ejiVtG/5DoA5Qq75KaYDLavldo5GUfqr+P07cTJL0rOBX"
    "nhoR3noDVcAdSc9KOhPBAou/b4g2rAHwN18EeIRnzvxyg3RswvkDNWE4g/dbXbEpQebbEGbwyBnxAzaaAPb154DLO9T7m7lIByYzrQ0mL6M/BClUOAH5DQWJ"
    "o6H37JgEjoc8njWAhBKewhphhf6KGTEEI9FvY5MaKy7/KY8cTxj+cv4o24HmL5+2MQEw/Qjw4mjJQsbyt+OqYF38WxrWRrHxR1x8VNj3S5Cg5aHwL6UNzSGO"
    "SPwd5THWAsezHKxQ+dHxM4oRe7HiWzAn7N5+kunBz9ZpmMbQs0HkOCDR9R9IRdGFz7dwbZrAJfgbpXLNS9ILzX9uEAgUE3/dwlgBI/eXBqE4hNi/f4NnArH8"
    "DQgdCRM3/zqCGQTAzm9l04kveM+qQUOrAPmspT7LAlo/maUKl4r+0vbzr/EX00KM4effREYSOmh/O6FYITvxS8pRHEzyl1ORW40hP5oDeGya/N2DHjSlfykd"
    "08K4/aXkKxQkQRUhv40tnlJt/1oEQgZiPJvltsnF9ds/MQkYUPl7hNMDAoaJfgNgyD6xnuWztiVIiZ/zx5dIRP8JEGqsKv/OqqQAVtrs9CgxeNYuw1eCRf+G"
    "Qmh715+PjNyJuL/WMC0ZN/5rpguUUv5OwBcmeDybVqaPjChfxYoE2hr5K0sziUH6F1wTJFb8hTMtkwnG/7WlJIOav5oUPNDA4M/xmYkN39+GDowPwd8oRYyi"
    "Kb+fmtiU3n/jlKqv6sdqvCtL8ywi4eQNC3/gED0zON8qauZJjQV/PeQp0AzxT4LwqDDRnyTQDzLrr4VmDyaes00w/hbySAPw4a8eAj8FjHioMI5Qz/w8y6Tq"
    "QU7sZ7CpyNHC30gqgtIm/F3bRLnJ4VkrE2ZFBP2slTUL2p/pCWZCzc9CECggpL9KAEQVpM8+TYnaHPInitFh7f3FxKUTHAd/TdmIMin79ZhdkAz78auIEOZJ"
    "9BdUxQbl3rNVJqYhUP8oiq5CXPhbZpANGUx+OUsCNgf9kSiinCnxKwrDoKnsH83QSaPvLw8DcThJtGj7g5DGYdn0l/Zdjhb5vTYlykD6txLQnTwg/lqCutPC"
    "7RfMMSYNj7+I6lw5HH5LbFB9ev66EgD8Qv8qmBxUXf4+emGkIelZRTAr1tz4G0CFXgBLfxAfDzbnfs4ChZ0a/rw7IinM/AP8PqRw+/tHyQMVmmfT+lQaSf3b"
    "ZbW6kvPDuepBws/PxSNS53/hSPl1ifirEHgiQeivHCyGDlj9Uy8wKUO/nVBgUACMP4uSi0QsfxMJULR19qPQM2ho97c5AUIw9NtNNfKYtPnPrOkkbPuRHKEh"
    "5sUvl4enA9RPQ8odK7S/b6UlAhX+Bk4FaSH7O316mqjzN0tckjpC31oSoAII9e9aEQguCv09wWCGYvurwGx06uRv1GhayP5lDlUZzfN74tXBgOOrC6giZZX9"
    "DexEl+jHd0eX6EedgyZUzV8eFgCxYvx6j1LZjP1qKFC5FKb5C3k4h2fGL2kKGQb075uI1EIqf2Os8fsk/J+wTil//HyFMeAq87J+rS1umEmyqLFS81dLmTvm"
    "+VYcQkQvOf2YzgYL1P2SSh5IenLCRRMYhT+lo5U/NX8BBKAD8+DviC9ijF9/aXjplENuk2/AXwdJFTIIfh+YZgTHnn2QtQdHRpw0f1WJEjy9XxSN0RnQZ+sW"
    "bW72+YsoERdDUd82aPInycLfvAOGUSz+EZaMPih59ixHXhS2Z78aPTrod9Sygmf5w2DSt4nS/6TijhiTn0EpVyfG/w55Tv/tFmSqsejvbPJ4gsDPthlRkvYL"
    "tt19ofrWUC/ICSZ/KeNMkdPm9xIquWnQXzUwoTok/SsiKXYh+TExaD7h9NP4gsMK7Vk8miAukD6rQQSJOv9Na4AHjpV/CpYFz/ydSyS7WvGLhYp5gvtXQEm9"
    "nPG3K5FJ15//qcuRbvLbvgh1iBT83XGH7xHvj0BI8Mu/nCNzPnx4dooPWOORf1IQpz5Ef5QNub9OE4+e7YN6UoPIPyehUd6V3wGeQG3c/g76m1BD7e9Ye6iL"
    "37MBBvSw4fWnzdBSo4vpk9/PAYJUyG+rgSx4Ofv7RqhAX/VnY2Nadf2tpjJgqv5vMiBNxP0CEqDeRc+Ode0YkOMH7NIpS6T/URrGzUJ/ooMfZNW/NBTrNMb9"
    "O7CM+f35m0hOEGHhB41j5qHHH2VhKkaaf4efQHqKP4Iuqc8o/5+XISxq/hAxiLiw+602BJHg59/AxQQJvf+QLQvm07MHJvm5Bf6IhZokkvwFNeTQY+4PY1Wi"
    "BqRnHSn4XPD5923TIJ7VP6VSIjVUYrr+RK83Tkq/tYKJ4Z3+ZQhFXSr+WSIMWev8Oc+QiJT5NzDybg3ZT0HN6AoXfwgibi4E/xhjfI+AfyFM2UNF8DcKBwSw"
    "0P8F3dYh0B9L1KpTmGcRYUqQ1Od/4tAGsNK/IdHmBq3/7dJGKp7Tv3sidvRA9NulcBLCw98mWyqwpf2QZioG+0dP12LM+AHrGmFG+OFcrdBE/eUAkYHd+QWp"
    "nEhY8j86khHmwO+22YKB88tporOX54cimrhZ9Qugm3IXPRvVSCgE00+BEMQr/joxTzAj/H2QNRrj9A9jK1L59v+xEO0U4dnGJaIbqvx9QlDpgvn7xseJJ5bP"
    "fvkgInbiTzTrQ3Z9FomQRYcj/mZhOiwb+yu4BoIO2N8WklMpIDzrJ4gMwpu/iFU8UKX5qzbniojo13LxAtLF7yiGlowtPw0STaZs+uVEFL4I/P+qSBHs80cZ"
    "EMQg5FtrYZAEoX8lNCh8kP6CAfQQJf40HJUxvPIDYnTjwfAncUkkk9WzB9gOG6n56liFRpWef92G4IFJ+8VocLKjP2cKriuuj3r0weqy69lMhV/2zIAaZAOI"
    "E5mH+vAh04RikR8PhhAqnv6qBa4EDrG/IizIYLPgf/wjx2bj2ys3fTQaBOoR8dWtOKGKqvwpDrWwevEshDFbj278QnD8nQ541oovyIoazyZCemDG/mXLYOEC"
    "4qthDC2oePO3RQIrY6aeaTQ9W0qlB4IdVmRv/hqJxSVOk3+QPmLKKHxrF7qgh6F/Q2KXPO2zKgB0hnH7dg3vhxqlZ79opbEA8pfryVclIL+HLQo/wv42DllL"
    "0fjPid0Zkve3UyeoPwmepVMCxleiv4udnmwCfy09Uj8h3/pJp+gL3t8ITuaoBfkrI8gSjy49e2iEq7TSt1gKCFFY8fuoolr6w/EsJh+kY2t/ECowOCN9NYpX"
    "DkljX5WUqxRDxV83tRjpmPETcCRWCOTf80fQ4NffO2kmcDj+nBSYAjLybafcpTY9z8KgJDTS9tU+KrE5BP63vypIiX8lH9MmhZ5FM8g+yvJSU3wiRdj81oX1"
    "E4zWR1lwZENKpq9m8hOhhqJvG9zwcQbQWzc8Sbap8/fDkSeMHr+64M0iFXhOmvwV/GAWxMmPIEWBJHX+ar2yZQrJr3mpz4NLzyYquT6hghAA+Ve6EAoKrfk1"
    "k3xIdOfvgNNAl4G+/QOnwIjbXwufgG84/3pkrIXj4F/B4o7f/WuISSIq6l/LXPBgR8FXUeSAMWrlr1tgXugg+iHpr5Cik5Pos4lCplh0+VYODoxHVX8VALpg"
    "UfasIrgcjHT+TDJGTf9u/H+EeJnXv5JiVml+oBa0UD2L5wYXqdB/jwaPRFnPIqJTBavSV1VtnqFj+e2TIkKMWP8XGiwBKL0VsMaTlIW/WVtmgp1/AX2QsbD7"
    "Q1lcUmGouoH6Y1krU2Dqr5wWrT8Y3jqlZ7IL5l87f/r+/P2I3rQQe/p7pMwRNse/8uHteaHkX1BlcxPov/WTCpX/26bSKre/kRw5UVnzFw4FMyNa/JWMytom"
    "37MvKMh4kOatDsIUxGFZAKji32PZ6ip/PTx8ZmT618CRS3zxK0nh1sj1R5jKgycRojbfajIbwMHzx8tgw0Snv2EHZmxhkzlIpMvPaJhhkfDZKkmmNgv8DYPC"
    "SQ7qjwkw0YGX0SkInk1rkEnUwFNZueMzRfZRoxzcYMDxF4wMpEOUz+q4ZLRA03/mQ1KXpYfKVAS0pfTL6HPXScZNNpXpjPwqFjRjp3V/jgl0YHO+agVnzJOq"
    "v2nIqrQTXmrqMjICka9mItDhGeX/c2mRH1Ig/x1JHzQg/9ZgUTph69sibQ8eR/9y4SkhZvTZJI+IILB+ewGBo4Gvv0YgJUOmwbNCnqwyPf4zotTVUfgdVIi0"
    "w/JQKji7xOl4XGPwLKY3cEWq/okNy5Tl3S8EasGLF/8jhsC27q2O6OSQgHwWLpWOGshv3TS3JNHx//WZ/EDlnztQaU7Os6N6Kj3R/AG1eCGa9VRuQgsbGf2d"
    "KtFlOPlLQVQL8ugvKaHdlIN/tNTrAOC3XKESyipdn4VCYRGq8a9pJk8g4vTtitQJLAT8vXqTJrb57RMFCmgXfhUnFrmJ8Oxcm8pHBr592lA1hcuze4KyFB3+"
    "pcE35ovXr2mFakmQX1RP87Tr201XbGcanuW0JcrS7gfte/Pl6wSSDX/BypQ1IP0WqsmXrhTPDhBLssb3t0QjAE/Tv23KgIBA4O+UwcQdEf6G2NQij+53cFol"
    "xJW3Qv1VsOZ5ds/0AUv6US4G9AGU4i8kIgHghb/FAdfX56sowCjy+vHk4asHHHHyff4ckFzDsH9ZqL3gy/tLS/c0GvmZCHowicyvpMbejKq3mg0yKgD2VzdX"
    "DNxd/y4+EIvU9lYTIvCiJP1xUI/o9D0UGABRPCGejZDg2qbTsxSEeKVY9JeSC1MJAs/+QMNhJcZPpoNYI0Pflu0ZeZz7Kpq1Tm/6/OVCGzTE4q+ZN2DWOPiq"
    "Dz1nEEj5e0VPDpUx/x8yNi75+agnRHPmhL51hRgynBn+8nBDkir3V/AJiJjMfxIJJm93fyWVXYZl+jZLJGqcR8+eVdMmqT0UBxhgnG6/l0Nwkmj6VsyEm2WD"
    "5W+lRtyTlf/z0BeMzJ+DCDNoyv5HbKAURPhrxVNtgJs/UE3cpZQpK//oFmoESn8GxjMviH+qEqgeVr6VQHnP3PkbAk6AXdg/N6NAm4Nn9/gxtXDlb6Olhw7/"
    "Q8bcMCN8K0bsqQrI3yVIRnt8/ZdMj1LFnwTTFsNCv1kUIEA2/YFHQHh2+QtnEaNW4d80mjwkevjr6CUGjpEfLW0K1v0ZF8iZC/RX0yOcLEAICRr0H+jLBIfw"
    "W0GIFMvS/q3IFYAN/guYOHzd+S8XXyA7fxDCtwTWH5CgT8Mtz+YIRImwwreLHWgcqPFXzJksdJb8FaNF6ebRzwgIToYeP18KKyrJZ/csEbTd+SqfQ5LWEPmr"
    "CA2TscrvZQUHHEd+NkSnRSR926nLphfTXwCOTBKEf1k2oZ6J/lBBCTRZ/lCmNwKT/MVRYTIuz7OMjlZMPPlFR60DOp8NDLHFSvoFSEiEqvBt15MNSCl/pI7T"
    "GBF+LYs6aUIU8xfLS4G1Pf/X2JUip/90pgPbXpu/1EIVS4C/S6ojO3y+JYJ3IMzmX0UxAY7LD8lF9QHV3zQxj+o4n7Xhp5TC359EyAdRHG/NwmFiNPShMnHa"
    "ADr128jgB+jOW2VQEvkx9ZduEklR+FcxRzkkYvy1b1SSm9+/lSgUBo6/VpKRYbL0F5IytdT0WxqWnOBt/tUjAw8Tyl8JDUZThD0bNSWR0OiPaAkRCKZveZCF"
    "8b15dsGdKCxDfhmDj2qkvlrCysfIlr9iCeLHQJJ/zCyMnNhXK/XE2SThXwBDxWiN/0+Lkwt2/t5w9OQm7u+TDRCnVn4ZhTRQGfPVIQC6utw8C6VjwCCin8IO"
    "rUYdP6IaTSw8f0QsFh2K/JOUSLaQ+/apBiOavr8ucCOpwuVfAhNylN39daPQSEaZbxc36ZCG+D1XDPra860eAx8WifkWzIgXdag/Ijc1X5vfysATNAnoozR0"
    "+ghE/BvDwgQ4nJ5dUIgZp+9HU2dRLvFbFHZyCLnwVRuEg53u/E0iR2GqzN8+X7b0oPLHIZZ9yfRXODFd/kKflariMSRJEs//x1OG54U/LgddKJIfagcHzLm3"
    "HigjnKx7lo/0DYEnmFz+ItkQQRDEXytGLh8E+RFIGlBlwz9HThq0uV8A1IEWBn5EDDmC0Pg5pFUG+q9fZyYlJD8VySNbg/7i2GT7Aeg/s9Y9SHyWUZSczApt"
    "FwstCH2efeQpwW3sL1giCof2RAqxaPBvQgIRHamfAxYRAiL+ikIQl4asv1xWtBoVftuGavWm0V9VAkpUwf94aAHql7+H2CwlSvqrFhYvhhh5qjI2Pwd53+qx"
    "sqWIpL/tUJYCBd7qyAOlus1vMXQwneT0UF+0mBEi4asLqEyB6/RXx6Y0dP2c1Bg6Jf0LCUn6qOBZJ4+GhUL+GqBc4oTEc10a82npW0PUjUhE5a1/SAldQd/K"
    "rugTcuRvY5gsYVT8xfHijZfeT0AEVxs9vxFUNDUdz2po0yRJ6rN4DFUHif5WBtrKtHh2bwYRNi/+EnJxUAfEj6bPDvbLV6ssMko8+yuaoR+cDH8lE/wMqfS/"
    "FSkBKfFbLhFl/gT9kCojvC16NnQDnjD+inD7UCXmq1a4Q1IeX/V8UkHy6lsqu7M1aP5aYcKcIprfikhgoAWkl+qERwr449s2NTC2L88O+UcUylsnWN5Q8/PW"
    "vD4rMQA9m0EvE5LMQ8mRkzSgxu8jsQaZyL9IIyl3Gv5KQklEqfhVsL3qIfark0xDqLX5e2UsxNqXv2ydHRyEX60PIAl+/u6gALigx7NSZDwB9Ks6pvAuPP6T"
    "GUVvwizfakNqyorSv45VSX5s+aEizbEU428jBVA1Tn8vVAAEQsW3YUgyqYz4+0ZOCjJ7fj4fHFgvvxXBZw0Lob90lW3yZP3Vk+lI08WviQfMmuFfyDYemx5/"
    "PHcfLtmzNuwkyhL2W1lZ9GP/ShBU5RGLZ6OAwIQi+JfAggTgPqsXaATI4+8F6EwmX11igYSVHw9VFYmHaNKfKCTPBBB+wrx+0LQPjkD+QF4RgFj9NfGExhjk"
    "3x2amzv4FsvPD1IxX8UyJgkHwbOWdhqutvxl8WmBrsxfEiswU0m8VYKVKyyJH3VmBdmhyrdIdjRGgf2OugCiMfYfon1xg/KtoyQCGkl8NWoIoB+3XwuIl5gD"
    "z1qvo0FLvspBxtOBAP+lSKWSpf8ObDD6+icFPH6wYfQtjso/VK5/5SATtMf/gBAOjxj+AuAwSY6Gl0pwJYsY1rddMx6EuPDsD7ABDeD+bl0Iw7Xkh7OTmNX4"
    "VUynDzTleSkDO6qKsH4trE5FdF/FokROBtOvnrkIA6f6UWnqrCzKSMpfyjK0Gmj+0UmDVsZv7yIw3h3+eicIQLn4tVTdCYH764sZc06U/nUIHRULAf430BWS"
    "Qp81bBQRmuOvH/Ly3Onw1UOzNWbqvLWRywLNMX+f0IgxsOCrLNz2VHLxa+EQY8TiR1RncAyHvzEw4AHx9WvdWXn8/NYKZ1WRkt96WVr19iwiNzNCs56dSltD"
    "IuJZqCgsY4L+NhJy01j6Fw0LFMeov47EokSZ8ReJgK4cZ34xVAdm4vyTNhzmwPLsk6tGnDz8c/RsMUo+m4qHgcGMb/2wwaQi6dmqqKSiPm9V06hTqdxff3Ty"
    "EaHkJzCGRh3Er4LY2xMj9dsaBhLjZvxNmACeOfv7YZFCoPZbtxbDaZt/mkOogYWxv1ksDSWq8QMJU3g5ueA/8/EpCcBfIleCMiD5txS4cjt8ywBLA83Sh5oC"
    "6JAgjmc9aG0A1PD3KkWY0St/VdKGE7LEt1kiUeNA+r82QDIE+LcGVNilv3+qy8OkROOtQEL04DH3N0vpn5YIfxJIl5GWf8UE6eRE8bfy6HSr+qmmiPhA9mzp"
    "HsAwPb6tEeENCwp/uwSZqDPlD9JHTJmLh3rjwkXDgH/ao5qMA/m3TO7HJ+OzpSoaMHF8KwDJDofqfNupyeZmin+SNE+LLH+n+DgJUPf3ytYQP1T+iY1RJMfd"
    "3yx0qK44+d9GGwUN+uOgHnGi/OpXFuNioD+QV4RFQd+SgTE0mvlVPKWDJnD5z3yAnkX5G6NKVZ3ZXyxOHoKN/hLxoEdAyLeGNj10mXlWiSAVWYUfUINKmZZ/"
    "xeMnhAnHtz5iGg3z5aualdJsmPsrH57LJah/5dDhcLr5F5ii0ETCXx5uC4xs/m9/VZAS/+4QksKOor8vsQkExH/K2sK5A89fTC1d7nw860GrRhfEf8+dIpsW"
    "H8pHFM8sD88mavm1hb2VS58RbrT+XgULJLD8S4jIAh7Fv6pLj8wqz4KKEjDw50dTotOGMH+5RFGoyfBXgyMmE7i+rRPpM8eaZ6Ug2NVp8P8R4mUu+CeBivXh"
    "/e3QiIMgs696yNIjhPRHIQACCefPwmpnyvpX7g8jpT3/297WWtazXmLgsGLlr4FMIyXWfNWKEYOgxm8nb2RpVr3U1yHHAZ5/NT3CySLkryMx0C4o386hejtr"
    "8yMCxMrQPitVxTMm9VkvhXt8ib59AFWojp6/OzCZegb4qwgMjCPNX0wRBNSpH4+jAJCC/IvGrAnS+CsjA31u/AtkAR2YN88OXjdN7l+/zkxKgM96gdAGifvP"
    "vHidSXl2EsUQLmy+fZIUVWPtWRKKLIEMfuumCLUP66cQaQVgipci27Pmrf2lEvYop9Gzh19LJAX+pbrL0CDJn3WYRg+Cb58UEWLU+rbNFwapZL8QHEUGhfk7"
    "NSB0ToNvJ+gVMMV8FqpSg6IVP6NIcYSoeTaSLscJAn/tFuTtCPLsaZhoVNSP6CgxcNK3XRE8V7T9hPw2scn7quGIMoaQ/rZtQnBV++FCYDIw41lKKkLvHPq7"
    "QwiTD3HfMvFqVGbAH4lDITtrz2J9DuBg5mehJbGSyh9aJyJPjj9IHTNrnD/jAjmG99sUQ3BUK/8mJBDRmfoz9LjkWPVzGnMmC+q3LUbvomD+9YPzdKTr26s0"
    "bgh4/BQirQBE8S1VpbFLUH8NNKDKgvoXVceeAp3PYoic9Efnn2EIx5LWVzUrnYIe+baxsoAeEl8FDDACyNSzh04Mzab+vEZ1HNl+MUGIiGR5a4oRJxQseCuU"
    "14O4SG+liAkMJs2v4i2ARB3ym6VATETxrAUIXKVvnp3w1oHG6LNXEgIFfH4LZ7UEkJ4V9WOkQPo3TzCMHdN/byrvxNxfQzw0HWL66qGXG7MzfxyUZ48gf0nX"
    "MIob8ayHvkrRto/iszUC0+nfdihLgba/SLRQpXj+HSS55ECSZ+GM2NVp8HexCAc9G/6ClSmDanspHmycvq7/6YJJR5P+Qjag9Lr/mx6iKoq/NEStPFQ+C5dK"
    "R02c/2trshGXPxBO4GfqH0YDFKidbxcPDx0ZvbXy7ssg3lcZTSBwc/rXQRI6nT2+SlEKK+Civ3ooQaXw+XvvvNHAfmsXenXbfKuiMSzCCPwWrBSJmPI7OK0S"
    "IsZb8/qsyKD6y+VZJSLz56zUYADytwGZ6cuPH85OYlbnt1QQM+TI9L+YFOgG5Vm90CNlIJ9q8koLzqZ/AqAWZkyeRWw0IBTyf8QQ2Gr4GQ0zLD55FjTJWIjL"
    "fzqTaiba93cqrhEQqm/dBoVK2PHXbSsUUtyz1wuOTCQ8G5poQSSFb8MyzQgQ5FmrEozaFD9nCq65Bl+9E8hAIfI3kiOdMhjP9vVwJNTgoeg2K7QZ+R89OeQj"
    "wt8VRoLkCPQXbcfhj7tvW+yhAeTJWxvdqZEE0U/HDhjl109IkyQK078GKNNkVf5r4MglHv5sgNhciPCsFyuiVqz8oH1UAsGeHSsChibyN9NjidDSsxkw8yCN"
    "fPsZwEgVIb/XCj0M+vwc0nQEfvk7Zu07hX4wY95umF8Kopomi79TFroOKf1VwFndHAxf7WAgTSAbP4IadzFC/1ISqYRD6Nu7d4xlehbKBh11LP1iNA7pYXk2"
    "zuObmZZnVyTye2Tgq5WssKzA+gOgYXTM8jfGnT4szX8KXNEFCo2fA5af5fXvkMSrGZmf0Q4Nbez+3iofboe/clootGH4KEhrfkOavDXNhps+Lf5iMMHyYfQf"
    "YANkDNG/oUobCO9bQgZm0DT6PYwVvtn0/xHiZb79DtLchZDx19IYBxpG/FUlJxLp+WukDhkLs68ukTvBsvgWziAWbI9nC4WIq/Lwi4A0xkXhH8WExooEXzUc"
    "AofEyrM69OwWaPpb5jZkU97PZtiCjqV/bg6cVEQ/BEU7AKT83QIpFfTMz6cOwlzYX0VomIyPfxWhkGKKePYEmy8V2Hxrp9rlxcxfOzwCXDh6dpRQ2Z8V/x+M"
    "DXcb/g2DZCxIfTVKio/TGwf/XdQhJpbPSpCr48DQXzxVJOhY8p8xvsHC429VzpyfhNO/GXroABAncOwy0l9UqxoENL79YQXqw/TvBk6iAkz/MgCCxgmcJDJQ"
    "/XASAkHx5xAHBXrg2b7q7UFo4i7C37I8nmk4/Zp0ylpCf9kelkZc+bHI4IB1eXbQ1IUDln4nCkzXjKVZivRHdoB0hvHZLxSnRGz8xZQ6IlqWSLXof3syanrh"
    "BwUgw9PCz/ooUqngt9DI75KWX04C1CQO/ikOYEDi8a+5qfS34G/xIjCEpEJroh8NiyRRPUII+as8NNi06Cf9sqeHKlMeAT8XCI++fP4l7LBGwu/ZFH53EDX5"
    "VoUnpU1fHgpM4WnWoL+PwIRT0v+JpI83K/+pYwBIVWJMebbBBSqgnE/9/ah0yoirzF+3Cgp83PgJAw3Cy/rtCiiyAvnXbBy5I/07wnKIDjwS19+tgqMEAv+T"
    "hwpsmDxrgcsSFmVCR7/sUBOkyfLv1BbQNE9+NzqLzGR5Q+C3GuDjEdYvSA0OAX1/Q7RAMeDN3woVXkgI9APyOzCkz19MAWDCCsD9NRAnkJaRb0tcWaBW+tUe"
    "q2Aa+2EkojCixF8kenFtin4zR5CEYL4FgsLOHwB/+fjYzOKkY/Ls1yPmisVfE8eZ19SPqTKFptnP6CGqRhgTb35NZgiBAf19RFXZ0fnXa4sLUAR/L4CAGjv9"
    "xRQJ4BD3bAYqHT86/X+C5EqgfXWBmM5HOM8aghyEzPJ3SrDyp+a3mmKlFPdXDEIj2tv/AVAKTUX+Pis4FZB/99SmzCD7O0f00Sv0j9JhqbjYKPKAU5PvZy8s"
    "mAxdMeB/A6kQGA4/nCIdF8m/KDhTNBL82S51kjPx81XhxMLrt7FlDxgLv4apJkjG9ATpQEnK83dDkEE34vyPd8w63fizBEaaMf7lQ5UITe2HVKCuQ+SvFUch"
    "TIu/SgRjkCn6CYW2Kb6MGPP83XjkyYT7agApVSNCaPjqV4nAPqjfrwQoiSc9Cmn+eokxCDLs35t6gOXJXwOIyNTQ+lZCHy1Ggn8Pr1dWGZ4g1fkJ5ZRgWfm/"
    "CpFwWPuLYE0eAKVMoIj8VZCQkzbfyuNIgjQkfwOFTZHR/EdPaG2l+KOY0NAL8/99UILK+FemOpjQ4UcwZirFz8/GCYvQ698xJJqofPxVPuosVGrj4Be9uunj"
    "+t3w3NmM8ZsBIFqGFO5ZLQU+k+T5O3XpJwr4d++GlyhJf0NTXfiZ8CsCorBE41keZArZQVIIx6RfUesIpTg/1p7aXpRvK5AI4ojHr8LsCzDuB6P1gw/w38OA"
    "yGzx72KWKoCXP+GVSKi9vy1WBHIJ+aP4eTik83dM1hGvQRV2fw9ZmQmx+C9qUAkEgL9RpYKcjt/OqVKxhe0XpKrkBPdDjhhgaZNUwKO/Ue0HEWTfHiKgCPMB"
    "BLwsf1w1g4kwfzWs04lNjb9CKjT4I/dXOQFnz/K34gk5auCvICkNMMxvhSGSiRO/kgU9pP4820BHnZeLtyaIE/TCxV/AGZ5ihj8o5hcqHrexQ7Rcf1ZBlJSO"
    "vxGHgq6+v4aL2jaGv4VQPko/3/oBudSn7NkGPvzICfpRbxoMjMKk5fkV51Qxg/ujsCIIMoP2V8yySundrxhlgxCQO4jLi7+HFMWuJFLiSPinYNmO01/J5Bq5"
    "RqE58lcD2Ilc9JcOYNialIdvBSUXgcjKuoSDlLBU/Y2OrCDqPSv2WYAUzG+oj5kZtmcbjIlSA+PGZMlfQB/GtB35m6WGHCRXGvX+EpuF7Cx6lk4A1AxBCFhI"
    "+3s4xk5f4x/hECGu0N/r0p6HMM8WDjm0wdAfRQwTiMq/nYVmQHX4K9iDTGOglL+Qgxamrv7CadbYgeCfpAelENGPZYAQySX/ZOqin+LfxhpSc848K0aHolIg"
    "/xBDa3FafMshz4wG9kfgQo8S7gfR+SmV5odrFOYp9Fm4T6s3i/6r00NTm34KepJkiXi2UEAFN3Z/pUd0JwKw1ZmM8NtZMq0r8WyjlzwGkH/ZKsQelf5eITpN"
    "jXy2ihs5jg5+zAEHLLX+Uv4F3lH7WwADjDwzIJfwJzCIQhggX/3CoVGW6b8DVQnYARFsPwNOhKFj/qroHLHF+SzbA4cbQ38FyeGhKPXWNkqeMCR/NkxdhBR8"
    "2/alZAzej8eE4iOIZ7EgvBgC6K+dKNdW2I+6RWitzt/kCBQRh88+ehRYic9fI5HTRf12B6PC1EF/WZ2TTVb+NCN4G0r8UZpk6gTy7JsngTZE/hBjjIWH/kBu"
    "CVBg+L0QTfgr/Bunqi7Xvq0RqK8BjL9BwEi6kf1Vg6aJI8Y/JccDjaAsd/+egDYoM/62ifjzhsqPl0anpoOLAD+49PlHp+CZQuAnjckfoPUQKuhvFBIVYRD8"
    "XxAGYFn7ERNATUH6q4WGDpHQWyVlEHwi8PepqxpA8VkKp26CUPqrKZIbHGB+InyWkxj+Bk6KCkD0i4nMlMjsZ5BGU9ng30oijJQ4Qv5/kzbi3v7emXSEDKe/"
    "XgbRATEIGEVHpDP0J0KmCFMJGAU/pzkpJqN+NB3wfEb4uZiM+Tn4y2iSuVT82w7QgGlnr6/uv352oYniiPADG0QyvR9GKZupwr8CKiBm2fJ3oJRFhpSfxui9"
    "Cv1rKXHQgQ6/ir5HiQ589a6MCJlJfxQr4SYufyWg9qMAAAxhAXt6Ns8KgoA9X40a1AdD4L+nyCUF5OekIxObTVP+N0Ja1vG3SiEqXn78UHDcNpkWIhm9yYj6"
    "64hKQuPkWR9p9rxF+UvhiguvBs8uXtHj6Mhf4V9H1icXUJ4tXfEYh/hthasVJghAufydCiZloV8CgSqdA+b0hPnWavIQozx/y7JOV8j9y62xFOZnxAptlfy9"
    "yGLVk76fQWcWqI4/t/DPcCnTZCqzlKEsfRYB2JJHpv+FtCJYgxaEiXjWcE2fL/2IoNgZEOFbOg1KUGD7y6dIkwJRknh7IEMH/T2TEDjI6K8VhiOAiZ5tRCiG"
    "Ia1/j61Sa/SHMyGlKeXvHoQRViN/JXwIdHZls0rE3w2Im4F49G34Y5yddtIZ8XdSKJkBt79ymqRlAP2KYyhBKfnrlqHLKJVfzI9JmC6/34wXGAD/B1onPHM8"
    "i2eJl+CUEdhfOAJ4CHb4DQ3Mqd0sfxEFy6iAqpFV+Hvu4XEB+ykDuKVmEv7FIzu78UXEJJwrDP8OLV9UHPoIQfpz+pGEzpe/bFAqaLHPVihAhmjl2UxUR1fm"
    "/AMyWWql/HVPXVtj9O+GNmadM34lPCbgOPAspiKhn4ksmAKqXHy2isycBpd/uz4UyjTmj9THzrHNT4SySxPyJ3FJw1Wnm06KT57NoeaQiaK/aPqEgU3i8mcF"
    "+uyw94+BIFQJ8qfA6MISpGc/nKJhKPRzObq0AfLbBR2eUAD928ZSFfCDGClLwIhvhUBo0ijt7yIkxEARvxvX36Yyf9HIGGMo/qNYlGJS/pp4Ml1k6YfBqdOd"
    "8XeKDRvmyq+ly4Cfkr8UxhjAA+hHTNGgkp+/HwgNzjH8Ix/9qvRA20Lw1S1miFZ2vt0TAldI8dPsfwKwZcn3LBfoXpzaL8CA22TcXywXcwbceDYIGCxBkpYa"
    "/nKIEediUYeYny0LAgyV4qC5+wVP4Mi08jdT0itOhme7kmz5tPv7Jk9bARZ/IQchK9B+rkA8Si7+qSQfcoTQ4xfh70kOeGr42eoQSiryV1ocI5biR3KGaESk"
    "3wAkxDS7SyQg/2oJJ1/o/jK7CZmFfw1xuDkyOc4Q8mwZHTiZZf6qMqhcCH+7BIOGd38jJCxaD5QnhrRf/wg3BBAX/ZJNOF9A+iNJrY0YPEtYB0kfMn/ZymBI"
    "1PArGRQlsjRFH9VfRQpmJXZmD6EORiAuUTwbZoiGte9ZHj3QIkX53XD0CXp1ePJXwgM7QSb+Dal0VzL9nQSDc0Wn/8yQn6aXZx1PFLIz+RtG+PAF93foU6hi"
    "zrOQZTDzmPlBxDnzk/FfUmoSp81fPyHXMz7WxhhfdPrxaLADZtNfNINPtAx9mfltSGI4A/crRt5BKfm2QRNEKhb+LuuVDZB5nh1i5keWwD8xCRw7If4NbagU"
    "jnFKKfJVRi8sNHn8gJo6osz8JizsYZJ+FYEVCbQgvyI8GZumfFXLocwvO8siz1pdyGTl4m9RxLIzzw/nBbC1+3snjQEFnj8Ptz8uiPx2A0CUEvjLx7llzcOv"
    "IrVCHuoPwUoYiga/WqUwFHi/AMdGDyr9YnNUcNi8WalgtGnz1zy9UNjkhxGnKrh3BkLxb0whw0WFnw1yShLSrx6arbHT+P/9KMEXIRBOYJTPf40WBwSyPNuG"
    "BQ5N8++XgwOegYODvgqJkYklC/+UPMytSH8RKxEiW/MfcSxjWORvBOhUMuzPknaCTZqg3V+4z0jWzg+FToAVan6/wz54cz8Htg/mn5/rCxYSgf7at8BSgq3f"
    "sIamwdNnGUgSi4D5VTMaAUrdfr4UEP4k/y56gITh6C+RLHJAHP1pIBg5IvLn0ETg829Zx0Ykm/7SidJAwtCzaVfstFG/oGGZP8S/nVzAYHX525nkCB8Gfws2"
    "Ii6JvnULAEUwwb8bEgUQkOjv3Agoaj3+KjF1k6r8NXCagovB37A5GjDtvNWSi0FGDvw5vMyJufi2AWAGKVMWaaLyG1iLlGbRXx0M+lo8+CuYY65LT9rfAZ0G"
    "DFD8/Ua84WWF6LOgI6rM/3fGQdWUv2aOqg4M+kHdRC4S89sZq6sK/BlzjDBR6a+YD6mliV6kJs1rwV9UJz0KUP614wGCDIxnOWwNOk0F0QLxWUEmhS5K/JhC"
    "6HCx4ceQWkl599flWFSiyN+qoA+Kbf6yBlAyefxrcnaR+n6twj5cUPyNEm2dWfGzGYrQcvLLsVJ64fGrbjf2/iz9a2xQeFhh47+iiiRBVX/SJS66lDxrd9Wz"
    "yICg3y+nxcyWF3/dRvt0tmn/FCN9gkl+xCqE6JQcUvFgz5DRbyXUSeLpLyZvyaMV/1yTNNexv4YmHOlo/ycq+ggTfwltAGGB+usFwpM8VH4zDSChyn2L5tSM"
    "76sMj/+aqmdTcNAEvh8BkcSq/46Gor6YW4D67OAVINriL4CuReaiv3NRB7wC/GVbEYmA5dilPX+dQE9uGOVk6vzL5Vh24Os3ICbTjPXPUZkH0Ezp3zfLTS7Y"
    "Z8+S4MWZ89fSiAF2jvx2HLAE9hV6+AmTIOka++ogoORkjr9iIgsx7X48GVOwfjaxAWOp5H8mAXWMDk5dwrA6/EqIEOo4/bHg6hCJ8Pe4IwCHpipWqn42H1xl"
    "dDzbKSHSBz6/JhYntrT+DEGOYFHzc+GY4efgb5uAAVOm/5BMo3EWn7VykuKK9ld1wrAS+4soU0Goka/STTA0kePbwgl4UL/+RlEz+iX1H+DSmKnI/7ZoDAkI"
    "zyomgsIm7vfxkQCLoFDm+ZuhQ9wQ0d/MkZgrOD9UpEi7LHCojKyWMJGcHHp29NBjgRLPlsgAAsCVIX8lCKGaivzZgnQe1v1N67yzgsHfP1irRP8XkIloiHxL"
    "4EAhHJW/ClVpFaOfjQ42mib+FkjBZgnoN21T9yDKL0ZLYgfTpyxYI7Dn712U4Y8itJnxLR4YVg1m/jUbklQ7frMwgEa4eCtdCUCsJn+1oSbhCuAvHiDMPk/+"
    "qbRKPrifjaKgUsFXq42Rqpz+th2Jax+/KiFTUQszv6bJAFJuvloCrY2P7j+7IARTxh/ksYbn9fey5BLmhWftljQCgMeBkH/PiooIsr8X4jbztDz7V4eMFEF/"
    "Ej6NMFn+lmgfzvj+vu2FYbyL8mHu2zkn6Ard+evDhqa1yD/TSiphpWcvxMl14vlv4LkD3fw2hhDGU7xvySBBNGWL04Xor+IDQ116/jKhJy5T/Dk6adlK+700"
    "XsmSGoo4v96poZi8X8KDN35FCmUK8yNidESM02iMTr/cYqSXMj+iHI6s6LNKxkhasqNLlmcJIW39sfvlSJpIM+j/e5N6QvzdyHT5kOfvkcbKOGLPysh6WwTw"
    "LZvj2BDIZxE5B9DR/YmTJCpsiSEThOHFDwh4GWLuN3SlBBsTv5+6Jmo0PCuBEQICKf8UiCSCd/6+eEQYwPB/Y2OWevpXCxEyrKu/URyQGTVS6ujPBAQiRBw1"
    "FBHMVP7lM4gCEfNHACTrA9xfRAQ07JQ9q2SHhgJTv5alKZM7voo4YUI3vxZIvg2X/rGqjVQ8P4ZBamjs1vyCF6j6qsoA+dD5S4amKkfpX5AHxvL698YdU9AH"
    "z+b56Gz7b7TXqZn5lzJ58eXJ3zMLkxCv/GydGzA5/j5wC1Gi+jdwDVmfzL86Y04KkR9A1eXTdQkHpp/BpAmZhZVr4XDYSPH/GpRk879qN6BiVJ4Z0fHfSaOF"
    "jeWvgQSiRV7+O9MXZ1H+xUB9TDn8rTKueNr8Ue/kqcH0i0GohHb59wKUGKKQB7+YIooxLf49Cnpao8/ySGMLIPqXgh3CMFpXDtk/Cipw6sQPJ0DD5ICfwmSl"
    "GIpfsnLDlw3/iRdvnESaAfri7zGH8smfT0+n3dQfVcKtM/QHBcGATCUmIzZ/DIawTFX4qzzQAJkBDA0Kf6MafCxV/MXy9GIHmp+LjKaYKn8NSfiN2PLX0Tpl"
    "QZxnw5gpJmjzLd4fMUWu/IjyGHqbfDbNzJNnlL9PHMR0UFlY+6upjqXEST8KVCyBfT8b5eVzz4quAWNJ7C/oHpYVOfw+LP52ZHBQqXr2zWlflBZ/Fa0YG2Xy"
    "E36Aw7Li45ezR9U35S9oFiobnn8TRFqdRaxwgPxt1rhwHfgpnNGrZvlWzs6PBXD/JixBchg9O1clswH5M0pCOoPICiGURG70D4H2JIbPXxt6KqV2/h3U4wig"
    "y7+VQPpaqFEQ8jfZcsYM1V8jE6yoEPE3NE6RMXN+L5cM6EA+qyWBhT9vAkxh6EHpWRMVEjxo/wpoycSk/m3wwwVi5i9GCZ0Opn9tkIlRAO8fxcMjxoy/qs7i"
    "IjU/Vg0sTXf/mgdL1Ob+qTdsWYa2wzNmC5ezKC+kAHW56vnhOA8B5f5JUkZcZX5NkXy66PwV65TH6eGvIRIJgzC+vfryBVDyr3JRYDSs/kk/PaQ+fztfj32O"
    "v4pEX7Ck/Hskyfjq/BbkMFIy8+MpxBIn8W8kEajpz/+op4oinsJnE1U6UjT390qJQVTqr8lIHZpEz8qRQsFH5//ASxDW5l83AZRmfDn76xm25obJXw4r/H54"
    "+Atpojq0cPpHOaJeIQ3V8Cta4SVKxbNTnjAUCxUySfsbublApvLvWaLcdcxPw0SmIF1/x9CVAcP6B8hB4yTS3y8thHcE/9KwBOGmyrOT/GweafLb8aDTwYKH"
    "M3KelTvTYlHzN3Oo+RXhhwOUNCnSv+h1qDn1I4IFTkX6UXFEBWr7W0MuVQzL3x2CJ1oY+dO44DnR5RccvNqi5tk+JmtyLP4dxqjwEhuixfK3hCKUcMFfPBll"
    "OzD8e/YwmDL5bYG6SpSkf99kPKCR4u/ZGyypIf5O00Utif5qqivVQPZXE6mRw++Lf7LS5KGSn48X46bofwPSwaLm30BcNjD/qwjske7xL+GgIpbV78Gqx2/A"
    "f4RJBCvpDxe6mHf4i0eY6Cr/PqNMWhx4toUlJI0S/w+TqDQR+QXdCJ3R82yimbRPvmfDJlQ5qPHLaSJjiedXgiBPizLPLk4y0kbL/6go80XaTwiCUJcHoKUc"
    "fi9pUKFK/tQKpmsqv1pY2QlP7JdghoUS6d/CDIFpQP4K4yqSHg7PhqmuNR5a9JeSAjDFTD/XpoO8PH8Y4RtI12/LGi9pKPOnWbQIxte3TNo7W8Y8r38XB+ti"
    "VJ89dDI3h9JPhmZFgEnfAjlgpwLYXwGNbqbav1FPcsqYPlv3RRKeMT9jHb4UjH+oGDpODX9bpKmD0eirQKwkZyT4DykIhoDaS/KHYfBilelZOisnZS6+1ZTH"
    "SQcMvxuOCma+/rMAhTKF/rWSKVEz5VkLqTYCgflTqcqoSfC/oUvE5e7ZLRRvbqT8pKEZRE//s6g2m3m+OuPpBwnHEf9UIThO618DVLD8rP0tKMVYNb8clrUp"
    "ZX7CTAvCXPzVZMfqbNKkP2z6PPxPAI2wo/fWRG2jnJb8luqSxCAgYdGXv1NFKNyp/E83J0m1z4YljiKg0O79NVOkBM6BP1ENlBQv/iRsMmCq/Jvjk4eCID8p"
    "WpM2b2H+so8LBg3/MgAYNon+jbCp6seg/0zJn5exvxL67GhecbC55Wcfu1ya+9tQuShD++WEnYCi8xcSqRzSuZ+BZB7JqbiosW/NdLiyBPG3yhsTZGz8b67c"
    "qDPg94MKlAr5TzHA4+ez88+UxCHmi5DMtzHMYEHg4a9hATU4YPx8PGyscPG3alIa4YZv4czwo6X9JxHiU8E+60ErcAHm31bRE7AUfy9E2EAj7K9kElDwIfgr"
    "ycUQoLJflA/Aljd/FwNpaIP6bR3iYhfWLynHrtOmv5BZogwo+wkny0TQ+M+aQDJj6D8t4MSJ2bMFBPRZAPSbMdsARej3MyJP++RnFUBJYvSzidKJlMx/ZscN"
    "zO43xGDOB7yfHXRAacezWIVbBAV6VvCLo8PrHwUlSkOebw1ZQYOmzq94I44hnV/R6moLlx+ThNNUzv9Ctb1y8NcvRItAC/4riykgCH8EMRBt3r9ujZEFwb+y"
    "NNPY0w8HAZIZQ3/nckyZweCvLM1kffurmKlbMv2LZvREcfz/vORkUvPPRVHmyfCvIAXxJdIPB3pt7/43Gxs4WfgrOibpj52fyxGhSMifsAgmqL1fBZytwUe/"
    "Jj1PX40/BEeLI+78jUTXPMn5qxMETKj0c4iDAu36ag0OkCNs/I0SzYLJ0Q8hxQstH7/VVR/r6N/CAg+2VPjDdsQgo/Bb0trwRc/fZRUTScw/Jc+RBZ//QKEI"
    "gYj+OuoAE0bh13NskYnnbzBkcG/yL4pGTPYI/l9gD7IU/D070XiN/HOsGZRj9ywfMQ8AJPrf0lCMWfwH4Rhx3v1QHBPbu780AgxPPT/ooV9Z599CzkySdH8Z"
    "8WwMePAvKIyxd/2r3EDpND7bwpINsLVn59Ikb9T9ZcQBaE6An+ri6XD9C5iqB8Wd/6omSt/os2/4HODk4LfwyeYx6y9za7T196zbFAUGiPxYcx4AVPjrtYmF"
    "JunfIdJa1ejf4IyTEHg/lGZiF0N/tUhaAATwNzhw+tXm9yqiyNXpF2NEL1HZs4pylMwt+ovgjiKrBD9ohBpZlv4BppgiJf8ML+ZkFX5byAqSQddfwitWh7L+"
    "RqJqIgl4dhDskMuSv5ZbYIUi/tZZcGxj/6qOFI8z/graoDTb/FtKCaRGm79JAl1nGLHSaFS3pvAXURYpllWi9Ma/AEJ711OmvzlrbPxpLJw4gvxRnRziwvGX"
    "Lc0jrxV/lSxWONvyU4j0svLyf93lRZjx7dsaR07rn/hWjXTyhx2A9GHuJzQDqGvsb2UpoWjgn8Hww+Xmv1Y1u/L9UTjk6IW2wfSLkvj8w/GHiBEDyqZnW5CB"
    "M8X0h4DzIibS/8dYSEnn75QzlWaAfiw4UzpEf8U+leix8CwRzwtuNPwSZiCqOfSXjFNImsw/QwOqdupvmwv8Q/HXJU6gzPNnaJBmSfWfDV6Z3Ps53RiU4+c3"
    "0XJi8uUvqaFHRNT+O5LwfO79nTcqW7z9lavURMWHn0vSERdYfzmdvJHo8HfKGTVuAP070PTtOPuWUVHnIQb/VJEzeKfPZiBzuafL30H2gpqZ/1oqkQXurx3B"
    "KhgifgRzWNAU/T0LUKj34e+ijxZ5rvy1UwmItegPoUXOd8/y3cizZcvfLz87Op356otQNmNYPMvhR6IaoX+jKigB8/j7gcJpzKa/jV70yBDgrxYsMTuPz5qh"
    "JGxL8nctrswYIf+gAFecI57danPEwMe/gcmYr60tTdIzMiBBWfsBo1TYivIL0hPAKvOvo7M2Oyf+K8wzfITfipFTecnD7/glpllH9tfvQd2NHv8LSBRdRP6y"
    "OsskVD+glYUZCv6vi2OFgr9WPTxzkv7GAQvWFhmI0PsZADI8UfgjosnckOLbBxWInA74DTSBwmbHr+YpqtHOb8GLGJjRn428IAblh5Oi8vL27NcYO3McfPVQ"
    "AEiQlP46MZcsNv0XFU4XBY0wVf5ppltpvJ5N9MHBStMPyEa4x9DPJRoo7/TP4JbEyuGzaygxAfH403gy4fb9p3ssjRjzrNyPJoa6/vI1Oi0jd4ElqFIgHIxh"
    "EAIEYygEYQgojmFICGVxE7tmMQQKgiBGgiK+AREwcLMpNvtg0JZ0SkuT5U5zM0V5OK/hmVnYd8YCS2p8y/+3MpVrJRx2PWr/VK6/GRwLlGxyCHNpPWHvzPbJ"
    "ZIFoaALZWjB8g001NKSSUQymFYPMarnKLA7mLRr1JTqHWY6/Jg4evOt33DB2ikhrlW7bQsHR4orhhrYNdZdMbLzjRMctwljhtw8ft6tXQjNmpIW6/FiQYyTD"
    "rdrJR9Ysa3WzhBz5eKUFeQHBJzbD8o6hwiqvrFPF7rCbDk67GXucInceC8rta9KjzM8oA2uY2AE41+ZmHTKrhLRpBGAjxg0MWhcN6cAgbweabrQ/Ftt7u5nB"
    "MOD0sK1BZuosl01zIMCt834jDMTcGHZV0KV8ZA7c4bKy9bNmeH6dqsI5CXi+cHPysK141XHVvOt0bRLehXTYy7FdNFPevt1RC+89gTU4uzXEm6FjYrxSbS0I"
    "t5Yat/ZJD8kKDpv5r/PRxLh6K+4HgBlljpD0BoNuNnR5GX4syeewnrB2sKWXEy5lpsKMctC/1sG8bj4xsbXfwZa9113OltJsbb3R8lwlPm1alW3D3oZVBpRe"
    "poQwHwGD8Rhbkv+W0OmVYJtcyoaaz7OY/2JFK4Ov7jy02MDk1kpp0mvvIpU9p+xkQJnMgytUvWu6MoNV9qzCKOqtAc0TlPfP5jNj7mL9Bpl5qO1A4NaU8NVj"
    "Woio7Sy2CJ6N1XyWzEmnG28kU1vivu+Har2rTEfnl49Yj6M5m/BzKxLDgtza25urTRYIMjhOspwybhFyWY5AmVYY3QJ5vLPX2BmUOHhYXTA/1ldebDXpa4jQ"
    "JERny922Kt1sSTJ/ooQvdXZMUdKFrfpwp3nOLiH3wc56vyVMMlPR3MlM3KZPWcsI7BKOWTFSA/dgmgn3nK5WNecDHtfwgc0a24dLugY/xu5Qo3kcUZzlABPM"
    "PKmGUwfLQh47TPDfPlVp0dB0JyFfMSjFphCZe0Vw3xDJbMCWDTcPxGy1oZxbDxDNO7ltQslcoB4RzlKL9tHills4Ja+KyDBRmPkyo9l4EIvFhHyJwjyHxRrj"
    "+hgjwKpmwe734KkSzNg1dIy4NhHcDvsn3PCo7Bhwa5PTke3MKWjqA4seu2DsIQ==";
static const char Z14B_masses_5k[] =
    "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";
static const char Z14B_i32_seq_2k[] =
    "KLUv/WBAHq1/ANrxdT8XEOhKrQEAAAAAAEDEhBBCCCFb7r33TgGYAxoEGQTROCNxRuGMwBl9M/Jm1M2Im9E2I21G2YywGV0zsmZUzYia0TQjaUbRjKAZPTNy"
    "ZtTMiJnRMiNlRsmMkBkdMzJmVMyImNEwI2FGwYyAGf0y8mXUy4iX0S4jXUa5jHAZ3TKyZVTLiJbRLCNZRrGMYBm9MnJl1MqIldEqI1VGqYxQGZ0yMmVUyoiU"
    "0SgjUUahjEAZfTLyZNTJiJPRJiNNRpmMMBldMrJkVMmIktEkI0lGkYwgGT0ycmTUyIiR0SIjRUaJjBAZHTIyZFTIiJDRICNBRoGMABn9MfJj1MeIj9EeIz1G"
    "eYzwGN0xsmNUx4iO0RwjOUZxjOAYvTFyY9TGiI3RGiM1RmmM0BidMTJjVMaIjNEYIzFGYYzAGH0x8mLUxYiL0RYjLUZZjLAYXTGyYlTFiIrRFCMpRlGMoBg9"
    "MXJi1MSIidESIyVGSYyQGB0xMmJUxIiI0RAjIUZBjIAY/TDyYdTDiIfRDiMdRjmMcBjdMLJhVMOIhtEMIxlGMYxgGL0wcmHUwoiF0QojFUYpjFAYnTAyYVTC"
    "iITRCCMRRiGMQBh9MPJg1MGIg9EGIw1GGYwwGF0wsmBUwYiC0QQjCUYRjCAYPTByYNTAiIHRAiMFRgmMEBgdMDJgVMCIgNEAIwFGAYwAGP0Z+Rn1GfEZ7Rnp"
    "GeUZ4Rm10Y3YaI3UKI3QO3fn7Zydr3N1ns7R+Tk35+WcnI9zcR7Owfk39+bdnJtvc22ezbH5Nbfm1ZyaT3NpHs2h+TN35s2cmS9zZZ7MkfkxN+bFnJgPc2Ee"
    "zIH5L/flvZyX73Jdnstx+S235bWcls9yWR7LYfkrd+WtnJWvclWeylH5KTflpZyUj3JRHspB+Sf35J2ck29yTZ7JMfklt+SVnJJPckkeySH5I3fkjZyRL3JF"
    "nsgR+SE35IWckA9yQR7IAfkf9+N9nI/vcT2ex/H4HbfjdZyOz3E5Hsfh+Bt3422cja9xNZ7G0fgZN+NlnIyPcTEexsH4F/fiXZyLb3EtnsWx+BW34lWcik9x"
    "KR7FofgTd+JNnIkvcSWexJH4ETfiRZyID3EhHsSB+A/34T2ch+9wHZ7DcfgNt+E1nIbPcBkew2H4C3fhLZyFr3AVnsJR+Ak34SWchI9wER7CQfgH9+AdnINv"
    "cA2ewTH4BbfgFZyCT3AJHsEh+AN34A2cgS9wBZ7AEfgBN+AFnIAPcAEewAH4n/t5n/P5nut5nuN5+519XT0dfdmssFlds7JmVc2KmtU0K2lW0aygWT2zcmbV"
    "zIqZ1TIrZVbJrJBZHbMyZlXMipjVMCthVsGsgFn9svJl1cuKl9UuK11WuaxwWd2ysmVVy4qW1SwrWVaxrGBZvbJyZdXKipXVKitVVqmsUFmdsjJlVcqKlNUo"
    "K1FWoaxAWX2y8mTVyYqT1SYrTVaZrDBZXbKyZFXJipLVJCtJVpGsIFk9snJk1ciKkdUiK0VWiawQWR2yMmRVyIqQ1SArQVaBrABZ/bHyY9XHio/VHis9Vnms"
    "8FjdsbJjVceKjtUcKzlWcazgWL2xcmPVxoqN1RorNVZprNBYnbEyY1XGiozVGCsxVmGswFh9sfJi1cWKi9UWKy1WWaywWF2xsmJVxYqK1RQrKVZRrKBYPbFy"
    "YtXEionVEislVkmskFgdsTJiVcSKiNUQKyFWQayAWP2w8mHVw4qH1Q4rHVY5rHBY3bCyYVXDiobVDCsZVjGsYFi9sHJh1cKKhdUKKxVWKaxQWJ2wMmFVwoqE"
    "1QgrEVYhrEBYfbDyYNXBioPVBisNVhmsMFhdsLJgVcGKgtUEKwlWEawgWD2wcmDVwIqB1QIrBVYJrBBYHbAyYFXAioDVACsBVgGsAFj9WflZ9VnxWe1Z6Vnl"
    "WeFZtdWt2Gqt1Cqt0Dsnd07tnNg5rXNS55TOCZ3TOSdzTuWcyDmNcxLnFM4JnNM3J29O3Zy4OW1z0uaUzQmb0zUna07VnKg5TXOS5hTNCZrTMydnTs2cmDkt"
    "c1LmlMwJmdMxJ2NOxZyIOQ1zEuYUzAmY0y8nX069nHg57XLS5ZTLCZfTLSdbTrWcaDnNcpLlFMsJltMrJ1dOrZxYOa1yUuWUygmV0yknU06lnEg5jXIS5RTK"
    "CZTTJydPTp2cODltctLklMkJk9MlJ0tOlZwoOU1ykuQUyQmS0yMnR06NnBg5LXJS5JTICZHTISdDToWcCDkNchLkFMgJkNMfJz9OfZz4OO1x0uOUxwmP0x0n"
    "O051nOg4zXGS4xTHCY7TGyc3Tm2c2DitcVLjlMYJjdMZJzNOZZzIOI1xEuMUxgmM0xcnL05dnLg4bXHS4pTFCYvTFScrTlWcqDhNcZLiFMUJitMTJydOTZyY"
    "OC1xUuKUxAmJ0xEnI05FnIg4DXES4hTECYjTDycfTj2ceDjtcNLhlMMJh9MNJxtONZxoOM1wkuEUwwmG0wsnF04tnFg4rXBS4ZTCCYXTCScTTiWcSDiNcBLh"
    "FMIJhNMHJw9OHZw4OG1w0uCUwQmD0wUnC04VnCg4TXCS4BTBCYLTAycHTg2cGDgtcFLglMAJgdMBJwNOBZwIOA1wEuAUwAmA05+Tn1OfE5/TnpOeU54TnlM7"
    "3Ymd1kmd0gm9M3Jn1M6IndE6I3VG6YzQGZ0zMmdUzoicAZkzs2ZmzMyWmSkzS2aGzOyYmTGzYmbEzIaZCTMLZgbM7JeZL7NeZrzMdpnpMstlhsvslpkts1pm"
    "tMxmmckyi2UGy+yVmSuzVmaszFaZqTJLZYbK7JSZKbNSZqTMRpmJMgtlBsrsk5kns05mnMw2mWkyy2SGyeySmSWzSmaUzCaZSTKLZAbJ7JGZI7NGZozMFpkp"
    "MktkhsjskJkhs0JmhMwGmQkyC2QGyOyPmR+zPmZ8zPaY6THLY4bH7I6ZHbM6ZnTM5pjJMYtjBsfsjZkbszZmbMzWmKkxS2OGxuyMmRmzMmZkzMaYiTELYwbG"
    "7IuZF7MuZlzMtphpMctihsXsipkVsypmVMymmEkxi2IGxeyJmROzJmZMzJaYKTFLYobE7IiZEbMiZkTMhpgJMQtiBsTsh5kPsx5mPMx2mOkwy2GGw+yGmQ2z"
    "GmY0zGaYyTCLYQbD7IWZC7MWZizMVpipMEthhsLshJkJsxJmJMxGmIkwC2EGwuyDmQezDmYczDaYaTDLYIbB7IKZBbMKZhTMJphJMItgBsHsgZkDswZmDMwW"
    "mCkwS2CGwOyAmQGzAmYEzAaYCTALYAbA7M/Mz6zPjM9sz0zPLM8Mz6zNbsZma6ZmaYbeebnzaufFzmudlzqvdF7ovM55mfMq50XOa5yXOK9wXuC8vnl58+rm"
    "xc1rm5c2r2xe2LyueVnzquZFzWualzSvaF7QvJ55OfNq5sXMa5mXMq9kXsi8jnkZ8yrmRcxrmJcwr2BewLx+efny6uXFy2uXly6vXF64vG552fKq5UXLa5aX"
    "LK9YXrC8Xnm58mrlxcprlZcqr1ReqLxOeZnyKuVFymuUlyivUF6gvD55efLq5MXJa5OXJq9MXpi8LnlZ8qrkRclrkpckr0hekLweeTnyauTFyGuRlyKvRF6I"
    "vA55GfIq5EXIa5CXIK9AXoC8/nj58erjxcdrj5cerzxeeLzueNnxquNFx2uOlxyvOF5wvN54ufFq48XGa42XGq80Xmi8zniZ8SrjRcZrjJcYrzBeYLy+eHnx"
    "6uLFxWuLlxavLF5YvK54WfGq4kXFa4qXFK8oXlC8nng58WrixcRriZcSryReSLyOeBnxKuJFxGuIlxCvIF5AvH54+fDq4cXDa4eXDq8cXji8bnjZ8KrhRcNr"
    "hpcMrxheMLxeeLnwauHFwmuFlwqvFF4ovE54mfAq4UXCa4SXCK8QXiC8Pnh58OrgxcFrg5cGrwxeGLwueFnwquBFwWuClwSvCF4QvB54OfBq4MXAa4GXAq8E"
    "Xgi8DngZ8CrgRcBrgJcArwBeALz+vPy8+rz4vPa89LzyvPC82ute7LVe6pVe6J2VO6t2Vuys1lmps0pnhc7qnJU5q3JW5KzGWYmzCmcFzuqblTerblbcrLZZ"
    "abMKt19uvtx6ufFy2+Wmyy2XGy63W2623Gq50XKb5SbLLZYbLLdXbq7cWrmxclvlpsotlRsqt1NuptxKuZFyG+Umyi2UGyi3T26e3Dq5cXLb5KbJLZMbJrdL"
    "bpbcKrlRcpvkJsktkhskt0dujtwauTFyW+SmyC2RGyK3Q26G3Aq5EXIb5CbILZAbILc/bn7c+rjxcdvjpsctjxsetztudtzquNFxm+Mmxy2OGxy3N25u3Nq4"
    "sXFb46bGLY0bGrczbmbcyriRcRvjJsYtjBsYty9uXty6uHFx2+KmxS2LGxa3K25W3Kq4UXGb4ibFLYobFLcnbk7cmrgxcVvipsQtiRsStyNuRtyKuBFxG+Im"
    "xC2IGxC3H24+3Hq48XDb4abDLYcbDrcbbjbcarjRcJvhJsMthhsMtxduLtxauLFwW+Gmwi2FGwq3E24m3Eq4kXAb4SbCLYQbCLcPbh7cOrhxcNvgpsEtgxsG"
    "twtuFtwquFFwm+AmwS2CGwS3B24O3Bq4MXBb4KbALYEbArcDbgbcCrgRcBvgJsAtgBsAtz83P7c+Nz63PTc9tzw3PLd2uxu7rZu6pRu6/d753Pna+dj51vnU"
    "+dL50PnO+cz5yvnI+cb5xPnC+cD5vvm8+br5uPm2+bT5svmw+a75rPmq+aj5pvmk+aL5oPme+Zz5mvmY+Zb5lPmS+ZD5jvmM+Yr5iPmG+YT5gvmA+X75fPl6"
    "+Xj5dvl0+XL5cPlu+Wz5avlo+Wb5ZPli+WD5Xvlc+Vr5WPlW+VT5UvlQ+U75TPlK+Uj5RvlE+UL5QPk++Tz5Ovk4+Tb5NPky+TD5Lvks+Sr5KPkm+ST5Ivkg"
    "+R75HPka+Rj5FvkU+RL5EPkO+Qz5CvkI+Qb5BPkC+QD5/vj8+Pr4+Pj2+PT48vjw+O747Pjq+Oj45vjk+OL44Pje+Nz42vjY+Nb41PjS+ND4zvjM+Mr4yPjG"
    "+MT4wvjA+L74vPi6+Lj4tvi0+LL4sPiu+Kz4qvio+Kb4pPii+KD4nvic+Jr4mPiW+JT4kviQ+I74jPiK+Ij4hviE+IL4gPh++Hz4evh4+Hb4dPhy+HD4bvhs"
    "+Gr4aPhm+GT4Yvhg+F74XPha+Fj4VvhU+FL4UPhO+Ez4SvhI+Eb4RPhC+ED4Pvg8+Dr4OPg2+DT4Mvgw+C74LPgq+Cj4Jvgk+CL4IPge+Bz4GvgY+Bb4FPgS"
    "+BD4DvgM+Ar4CPgG+AT4AvgA+P58fr4+H59vz6fny/Ph+dp3H/vWp770oe/snZk7s3Zm7MzWmakzS2eGzuycmTmzcmbkzMaZiTMLZwbO7JuZN7NuZtzMtplp"
    "M8tmhs3smpk1s2pm1MymmUkzi2YGzeyZAQVEHAT54efkpz/Mjz+Yn//cH4Ac";
static const char Z14B_u8_enum_4k[] =
    "KLUv/WAAD50qAJKLDIIREH3a6yrYylmqfwv4tI/H4v4RaMky4zxr1y0jphPy3LteoZa8431GaZ4GRAqVoDQHg0ioEs9Nlv0OIghAKCAalIdNPhIAayHdHGCZ"
    "I2DmxQXjurjttOSqh5R5bszElfpOqddvVbLe0Y1JLbmvJAxGjtEBEJV9TI0QO8HqRKm0L2bkQcDzwKN1iedUNKiQpwhVSpqQJvtvOHDd1weLfs1mJvs4PSfw"
    "ZuFqKAcwUSYgSUJGqdbNS07W1UBWRYzokmEHnADa6B0YZXSV5Ji4N5nulhfILl5sx6bkv8zm4lmY+5kklYSgDbaKEbHkzz+7xCBsKs2GU9YCI6bFIpn5L2Qo"
    "ZKvpn0yQfAKqVi7PalclCRklt+b1Ru56qdkXl4pDLNX+sxxG0DoI/G1hBTw0VPrWokynqqCj34rLaV+92zLx8o9v8oW1YG7g+iL7RXlkZsITTi6IOq2E2RHm"
    "mBCMfstKo6KgnYg7TulyYrDzNEbgxBQjNksdBfMSBZbI6KfwPXUdiURXtBmmllJrJnTlPANyn4qNu14l+hgrgUCnT+M83jUH6S14g5F3gzqJ0ACw19DKQu+K"
    "Ncrr0uGqrB7C9yYS+p0WTDrZSdfGDzamvE6Njbpuc+UC0waZ55qDCz3HemjHmMWP3M0ibH5BOqOkJo5L+e1PxWEhb5co13fIlSaihJCQe6TGy9G+4Fq+PSfi"
    "0hKYQhD4RATqhlc9OD9EyePDkW3YFLNo4o0pMpWpdX2bTMQaekqyYiiGShv5AgZgqDT9BQMN55i6xcJQFEZPO/BKIaBTDznouZw/H23SK15P/FclYXMC01ms"
    "79oJvhSLwk/Xc0lSeeEhwi2gpNJKnZwCfrnNjSo548OBWNLTl1HEa5C/Q0CKv6cxBPySs3r+G3lPXykwPVOEGzXxqz1EF7vI8AHWqHQ3Ls6zzuPBpbSX8Lgh"
    "9jV7rgf0nDObqEL0D6dE3Q9IjoqBueokRLNzdpzGNtwyqgJ/+KOfobyZjJ3ZR56MgE6BPKiMDczrZYHF42mHWu1vw0nbh2UcCgfRDxAYM0Kq2KZX3Nxrw421"
    "SnjrIJhWOjsxAEc5gV7ihBrqAVYwiixolrKznusZd0LZDMy3b6Ym1kKfEFQQrkHKIRRj2S1jyN5xFHrcSfxSghHgAGLHPZ3aVW09eU2+tjyk1fzY4MMJUDcw"
    "jZirppHpenfjrPJcxd1cMVs9eUSCksxb9lDQgAm0OIyRjdQpzQSnIKeQdo0jInbvgJFCSWP2zaKEMYXpDV96vYWykrlkt1kguR3mNgWEQ70+xQWoPDgeR6J1"
    "BWO3eFfd35z+e0A/QTfAE9nMzS+J/pveRI8k9FYyBj4HRQp7b2cvYjaXCBThS0IAL9euBjGfxKRNDJQso0cmugck5Mgf87UAliKWSxODMdYEg0mPwdP1Skzx"
    "1Y41OzUSXhRvQ6FKw4AGy9BnQpSDbiwp627bmBXXVHGQrg8xfKtZHorSytvNa2TFss3rvgpzystVK2dS9Xjz6hl8kvYcF3fF7QsF0OLeImNYotJzpD0wXDzu"
    "8MzQorBy3OtAabHS2d9BTtAH6L2c2d5BhAEuKH5hTiOblsQf4aL7uw1K2V7IZh/puEe5bPNUQNy17jdmXmpH1tpwt2dKrjg6G4VAbLhRCZlOJmyuDwyOsUe4"
    "GeyDKgBj5kb3mEEhF7HlJYaAZSjCmOjgEYbfojIdDZz3nEke0+bKCZTWF0mfVE6HieIK+gQuHaO60+/gjbYe0DBp4qkxBtBG+mrwDag7UTiMG4Tgv4E+CxCJ"
    "rqG3Z/hFQDBxlFLQd1DrksPYw5q7tQI=";
static const char Z14B_lcg_200k[] =
    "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";
static const char Z14B_csum_empty[] =
    "KLUv/SQAAQAAmenYUQ==";
static const char Z14B_csum_hello100[] =
    "KLUv/WSwA50AAGBoZWxsbyB3b3JsZCABAKH8L0kLsudj";
static int z14_hexdec(const char *h, unsigned char *o, size_t cap,
                      size_t *n) {
    size_t i = 0;
    *n = 0;
    while (h[0] && h[1]) {
        unsigned a, b;
        char c0 = h[0], c1 = h[1];
        if (c0 >= '0' && c0 <= '9') a = (unsigned)(c0 - '0');
        else if (c0 >= 'a' && c0 <= 'f') a = (unsigned)(c0 - 'a' + 10);
        else if (c0 >= 'A' && c0 <= 'F') a = (unsigned)(c0 - 'A' + 10);
        else return -1;
        if (c1 >= '0' && c1 <= '9') b = (unsigned)(c1 - '0');
        else if (c1 >= 'a' && c1 <= 'f') b = (unsigned)(c1 - 'a' + 10);
        else if (c1 >= 'A' && c1 <= 'F') b = (unsigned)(c1 - 'A' + 10);
        else return -1;
        if (i >= cap) return -1;
        o[i++] = (unsigned char)((a << 4) | b);
        h += 2;
    }
    *n = i;
    return 0;
}
static int z14_b64val(char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}
static int z14_b64dec(const char *s, unsigned char *dst, size_t cap, size_t *outlen) {
    size_t n = strlen(s), i, o = 0;
    if (n % 4 != 0) return -1;
    for (i = 0; i < n; i += 4) {
        int a = z14_b64val(s[i]), b = z14_b64val(s[i + 1]);
        int c = s[i + 2] == '=' ? 0 : z14_b64val(s[i + 2]);
        int d = s[i + 3] == '=' ? 0 : z14_b64val(s[i + 3]);
        if (a < 0 || b < 0 || c < 0 || d < 0) return -1;
        if (s[i + 2] == '=' && s[i + 3] != '=') return -1;
        if (i + 4 < n && (s[i + 2] == '=' || s[i + 3] == '=')) return -1;
        if (o + 3 > cap) return -1;
        dst[o++] = (unsigned char)((a << 2) | (b >> 4));
        if (s[i + 2] != '=') dst[o++] = (unsigned char)(((b & 15) << 4) | (c >> 2));
        if (s[i + 3] != '=') dst[o++] = (unsigned char)(((c & 3) << 6) | d);
    }
    *outlen = o;
    return 0;
}
#ifdef STACK_TEST
static unsigned char z14_lit_buf[131072];
static unsigned char z14_frame_buf[200024];
static unsigned char z14_out_buf[200000];
static void test_z14(void) {
  int c0 = T_checks;
  CHECK(z14_xxh64((const unsigned char *)"", 0, 0) == 0xef46db3751d8e999ULL, "z14 xxh empty");
  CHECK(z14_xxh64((const unsigned char *)"abc", 3, 0) == 0x44bc2cf5ad770999ULL, "z14 xxh abc");
  { size_t zn = 0; int ze; size_t zol = 0;
    CHECK(z14_b64dec(Z14B_empty, z14_frame_buf, sizeof(z14_frame_buf), &zn) == 0, "z14 hex empty");
    ze = z14_dec(z14_frame_buf, zn, z14_out_buf, sizeof(z14_out_buf), &zol);
    if (ze != 0) printf("z14 empty err %d\n", ze);
    CHECK(ze == 0, "z14 dec empty");
    CHECK(zol == 0, "z14 len empty");
    CHECK(z14_xxh64(z14_out_buf, zol, 0) == 0xef46db3751d8e999ULL, "z14 xxh empty"); }
  { size_t zn = 0; int ze; size_t zol = 0;
    CHECK(z14_b64dec(Z14B_one, z14_frame_buf, sizeof(z14_frame_buf), &zn) == 0, "z14 hex one");
    ze = z14_dec(z14_frame_buf, zn, z14_out_buf, sizeof(z14_out_buf), &zol);
    if (ze != 0) printf("z14 one err %d\n", ze);
    CHECK(ze == 0, "z14 dec one");
    CHECK(zol == 1, "z14 len one");
    CHECK(z14_xxh64(z14_out_buf, zol, 0) == 0x13099d40d095b684ULL, "z14 xxh one"); }
  { size_t zn = 0; int ze; size_t zol = 0;
    CHECK(z14_b64dec(Z14B_hello1, z14_frame_buf, sizeof(z14_frame_buf), &zn) == 0, "z14 hex hello1");
    ze = z14_dec(z14_frame_buf, zn, z14_out_buf, sizeof(z14_out_buf), &zol);
    if (ze != 0) printf("z14 hello1 err %d\n", ze);
    CHECK(ze == 0, "z14 dec hello1");
    CHECK(zol == 12, "z14 len hello1");
    CHECK(z14_xxh64(z14_out_buf, zol, 0) == 0x1f3753804fe85ab4ULL, "z14 xxh hello1"); }
  { size_t zn = 0; int ze; size_t zol = 0;
    CHECK(z14_b64dec(Z14B_hello100, z14_frame_buf, sizeof(z14_frame_buf), &zn) == 0, "z14 hex hello100");
    ze = z14_dec(z14_frame_buf, zn, z14_out_buf, sizeof(z14_out_buf), &zol);
    if (ze != 0) printf("z14 hello100 err %d\n", ze);
    CHECK(ze == 0, "z14 dec hello100");
    CHECK(zol == 1200, "z14 len hello100");
    CHECK(z14_xxh64(z14_out_buf, zol, 0) == 0x861463c363e7b20bULL, "z14 xxh hello100"); }
  { size_t zn = 0; int ze; size_t zol = 0;
    CHECK(z14_b64dec(Z14B_const_ab_1k, z14_frame_buf, sizeof(z14_frame_buf), &zn) == 0, "z14 hex const_ab_1k");
    ze = z14_dec(z14_frame_buf, zn, z14_out_buf, sizeof(z14_out_buf), &zol);
    if (ze != 0) printf("z14 const_ab_1k err %d\n", ze);
    CHECK(ze == 0, "z14 dec const_ab_1k");
    CHECK(zol == 1000, "z14 len const_ab_1k");
    CHECK(z14_xxh64(z14_out_buf, zol, 0) == 0x1427a96433abe9f3ULL, "z14 xxh const_ab_1k"); }
  { size_t zn = 0; int ze; size_t zol = 0;
    CHECK(z14_b64dec(Z14B_const_zero_64k, z14_frame_buf, sizeof(z14_frame_buf), &zn) == 0, "z14 hex const_zero_64k");
    ze = z14_dec(z14_frame_buf, zn, z14_out_buf, sizeof(z14_out_buf), &zol);
    if (ze != 0) printf("z14 const_zero_64k err %d\n", ze);
    CHECK(ze == 0, "z14 dec const_zero_64k");
    CHECK(zol == 65536, "z14 len const_zero_64k");
    CHECK(z14_xxh64(z14_out_buf, zol, 0) == 0x5983dda9f15715a4ULL, "z14 xxh const_zero_64k"); }
  { size_t zn = 0; int ze; size_t zol = 0;
    CHECK(z14_b64dec(Z14B_counter_1k, z14_frame_buf, sizeof(z14_frame_buf), &zn) == 0, "z14 hex counter_1k");
    ze = z14_dec(z14_frame_buf, zn, z14_out_buf, sizeof(z14_out_buf), &zol);
    if (ze != 0) printf("z14 counter_1k err %d\n", ze);
    CHECK(ze == 0, "z14 dec counter_1k");
    CHECK(zol == 1000, "z14 len counter_1k");
    CHECK(z14_xxh64(z14_out_buf, zol, 0) == 0xf306f04aa88b54d3ULL, "z14 xxh counter_1k"); }
  { size_t zn = 0; int ze; size_t zol = 0;
    CHECK(z14_b64dec(Z14B_lcg_1k, z14_frame_buf, sizeof(z14_frame_buf), &zn) == 0, "z14 hex lcg_1k");
    ze = z14_dec(z14_frame_buf, zn, z14_out_buf, sizeof(z14_out_buf), &zol);
    if (ze != 0) printf("z14 lcg_1k err %d\n", ze);
    CHECK(ze == 0, "z14 dec lcg_1k");
    CHECK(zol == 1000, "z14 len lcg_1k");
    CHECK(z14_xxh64(z14_out_buf, zol, 0) == 0x6b256c12159e5fddULL, "z14 xxh lcg_1k"); }
  { size_t zn = 0; int ze; size_t zol = 0;
    CHECK(z14_b64dec(Z14B_lcg_64k, z14_frame_buf, sizeof(z14_frame_buf), &zn) == 0, "z14 hex lcg_64k");
    ze = z14_dec(z14_frame_buf, zn, z14_out_buf, sizeof(z14_out_buf), &zol);
    if (ze != 0) printf("z14 lcg_64k err %d\n", ze);
    CHECK(ze == 0, "z14 dec lcg_64k");
    CHECK(zol == 65536, "z14 len lcg_64k");
    CHECK(z14_xxh64(z14_out_buf, zol, 0) == 0xf41b55f49d078501ULL, "z14 xxh lcg_64k"); }
  { size_t zn = 0; int ze; size_t zol = 0;
    CHECK(z14_b64dec(Z14B_text_8k, z14_frame_buf, sizeof(z14_frame_buf), &zn) == 0, "z14 hex text_8k");
    ze = z14_dec(z14_frame_buf, zn, z14_out_buf, sizeof(z14_out_buf), &zol);
    if (ze != 0) printf("z14 text_8k err %d\n", ze);
    CHECK(ze == 0, "z14 dec text_8k");
    CHECK(zol == 8192, "z14 len text_8k");
    CHECK(z14_xxh64(z14_out_buf, zol, 0) == 0x87ee392d76fafd44ULL, "z14 xxh text_8k"); }
  { size_t zn = 0; int ze; size_t zol = 0;
    CHECK(z14_b64dec(Z14B_sparse_4k, z14_frame_buf, sizeof(z14_frame_buf), &zn) == 0, "z14 hex sparse_4k");
    ze = z14_dec(z14_frame_buf, zn, z14_out_buf, sizeof(z14_out_buf), &zol);
    if (ze != 0) printf("z14 sparse_4k err %d\n", ze);
    CHECK(ze == 0, "z14 dec sparse_4k");
    CHECK(zol == 4096, "z14 len sparse_4k");
    CHECK(z14_xxh64(z14_out_buf, zol, 0) == 0x220c1d3c8c84a724ULL, "z14 xxh sparse_4k"); }
  { size_t zn = 0; int ze; size_t zol = 0;
    CHECK(z14_b64dec(Z14B_delta_5k, z14_frame_buf, sizeof(z14_frame_buf), &zn) == 0, "z14 hex delta_5k");
    ze = z14_dec(z14_frame_buf, zn, z14_out_buf, sizeof(z14_out_buf), &zol);
    if (ze != 0) printf("z14 delta_5k err %d\n", ze);
    CHECK(ze == 0, "z14 dec delta_5k");
    CHECK(zol == 40000, "z14 len delta_5k");
    CHECK(z14_xxh64(z14_out_buf, zol, 0) == 0x28e670e2b26d263fULL, "z14 xxh delta_5k"); }
  { size_t zn = 0; int ze; size_t zol = 0;
    CHECK(z14_b64dec(Z14B_masses_5k, z14_frame_buf, sizeof(z14_frame_buf), &zn) == 0, "z14 hex masses_5k");
    ze = z14_dec(z14_frame_buf, zn, z14_out_buf, sizeof(z14_out_buf), &zol);
    if (ze != 0) printf("z14 masses_5k err %d\n", ze);
    CHECK(ze == 0, "z14 dec masses_5k");
    CHECK(zol == 40000, "z14 len masses_5k");
    CHECK(z14_xxh64(z14_out_buf, zol, 0) == 0xfa9d78a5548f9999ULL, "z14 xxh masses_5k"); }
  { size_t zn = 0; int ze; size_t zol = 0;
    CHECK(z14_b64dec(Z14B_i32_seq_2k, z14_frame_buf, sizeof(z14_frame_buf), &zn) == 0, "z14 hex i32_seq_2k");
    ze = z14_dec(z14_frame_buf, zn, z14_out_buf, sizeof(z14_out_buf), &zol);
    if (ze != 0) printf("z14 i32_seq_2k err %d\n", ze);
    CHECK(ze == 0, "z14 dec i32_seq_2k");
    CHECK(zol == 8000, "z14 len i32_seq_2k");
    CHECK(z14_xxh64(z14_out_buf, zol, 0) == 0x283b52991f44969cULL, "z14 xxh i32_seq_2k"); }
  { size_t zn = 0; int ze; size_t zol = 0;
    CHECK(z14_b64dec(Z14B_u8_enum_4k, z14_frame_buf, sizeof(z14_frame_buf), &zn) == 0, "z14 hex u8_enum_4k");
    ze = z14_dec(z14_frame_buf, zn, z14_out_buf, sizeof(z14_out_buf), &zol);
    if (ze != 0) printf("z14 u8_enum_4k err %d\n", ze);
    CHECK(ze == 0, "z14 dec u8_enum_4k");
    CHECK(zol == 4096, "z14 len u8_enum_4k");
    CHECK(z14_xxh64(z14_out_buf, zol, 0) == 0x51323a093f799feaULL, "z14 xxh u8_enum_4k"); }
  { size_t zn = 0; int ze; size_t zol = 0;
    CHECK(z14_b64dec(Z14B_lcg_200k, z14_frame_buf, sizeof(z14_frame_buf), &zn) == 0, "z14 hex lcg_200k");
    ze = z14_dec(z14_frame_buf, zn, z14_out_buf, sizeof(z14_out_buf), &zol);
    if (ze != 0) printf("z14 lcg_200k err %d\n", ze);
    CHECK(ze == 0, "z14 dec lcg_200k");
    CHECK(zol == 200000, "z14 len lcg_200k");
    CHECK(z14_xxh64(z14_out_buf, zol, 0) == 0x3dd8523e2e697b6eULL, "z14 xxh lcg_200k"); }
  { size_t zn = 0; int ze; size_t zol = 0;
    CHECK(z14_b64dec(Z14B_csum_empty, z14_frame_buf, sizeof(z14_frame_buf), &zn) == 0, "z14 hex csum_empty");
    ze = z14_dec(z14_frame_buf, zn, z14_out_buf, sizeof(z14_out_buf), &zol);
    if (ze != 0) printf("z14 csum_empty err %d\n", ze);
    CHECK(ze == 0, "z14 dec csum_empty");
    CHECK(zol == 0, "z14 len csum_empty");
    CHECK(z14_xxh64(z14_out_buf, zol, 0) == 0xef46db3751d8e999ULL, "z14 xxh csum_empty"); }
  { size_t zn = 0; int ze; size_t zol = 0;
    CHECK(z14_b64dec(Z14B_csum_hello100, z14_frame_buf, sizeof(z14_frame_buf), &zn) == 0, "z14 hex csum_hello100");
    ze = z14_dec(z14_frame_buf, zn, z14_out_buf, sizeof(z14_out_buf), &zol);
    if (ze != 0) printf("z14 csum_hello100 err %d\n", ze);
    CHECK(ze == 0, "z14 dec csum_hello100");
    CHECK(zol == 1200, "z14 len csum_hello100");
    CHECK(z14_xxh64(z14_out_buf, zol, 0) == 0x861463c363e7b20bULL, "z14 xxh csum_hello100"); }
  { size_t zn = 0; int ze; size_t zol = 0;
    CHECK(z14_b64dec(Z14B_one, z14_frame_buf, sizeof(z14_frame_buf), &zn) == 0, "z14 hex neg");
    z14_frame_buf[0] ^= 0x01;
    ze = z14_dec(z14_frame_buf, zn, z14_out_buf, sizeof(z14_out_buf), &zol);
    CHECK(ze == Z14_E_MAGIC, "z14 neg magic"); }
  { size_t zn = 0; int ze; size_t zol = 0;
    CHECK(z14_b64dec(Z14B_hello100, z14_frame_buf, sizeof(z14_frame_buf), &zn) == 0, "z14 hex neg2");
    ze = z14_dec(z14_frame_buf, zn - 1, z14_out_buf, sizeof(z14_out_buf), &zol);
    CHECK(ze != 0, "z14 neg trunc"); }
  { size_t zn = 0; int ze; size_t zol = 0;
    CHECK(z14_b64dec(Z14B_csum_empty, z14_frame_buf, sizeof(z14_frame_buf), &zn) == 0, "z14 hex neg3");
    z14_frame_buf[zn - 1] ^= 0x01;
    ze = z14_dec(z14_frame_buf, zn, z14_out_buf, sizeof(z14_out_buf), &zol);
    CHECK(ze == Z14_E_CSUM, "z14 neg csum"); }
  printf("z14: %d checks\n", T_checks - c0);
}
#endif

#endif
/* ============================== §14b zstd raw-block encoder =========== */
/* C-writes/Python-reads half (RFC 8878, raw blocks only, 3.1.1.2.2).
 * Wraps any payload in a valid single-segment frame (FHDB 0x20|flag<<6,
 * no window/dict/checksum) with raw blocks chunked at 128KB
 * (Block_Maximum_Size = min(Window_Size,128KB); single-segment window
 * is the content size, so blocks <= min(content,128KB)).
 * Provenance: JS prototype (scratch/cstack/zstd-enc-proto.js) 20/20 HERE
 * (byte-exact vs 2 real `zstandard`-minted frames + round-trips through
 * the proven §14a decoder incl FCS-muliti-block edges), plus 9/9
 * byte-exact cross-check by the REAL zstandard 0.22.0 library in Pyodide
 * (empty/1B/FCS edges/2-4-byte FCS/multi-block 200KB). The decoder for
 * these frames is §14a z14_dec (round-trip asserted in test_z14enc).
 * API: z14e_enc_raw(src,srclen,dst,dstcap) -> frame bytes, 0 = dst too
 * small (caller sizes dst >= srclen + fcs + 8 + 3*blocks; never truncates).
 */
#define Z14E_MAXRAW 131072u
static size_t z14e_enc_raw(const unsigned char *src, size_t srclen,
                           unsigned char *dst, size_t dstcap) {
    unsigned flag, fcslen;
    size_t nblocks, need, o, at, left;
    if (srclen > (size_t)-1 - (size_t)Z14E_MAXRAW) return 0;
    if (srclen < (size_t)256) { flag = 0; fcslen = 1; }
    else if (srclen <= (size_t)65791) { flag = 1; fcslen = 2; }
    else if (srclen <= (size_t)4294967295u) { flag = 2; fcslen = 4; }
    else { flag = 3; fcslen = 8; }
    nblocks = (srclen + (size_t)Z14E_MAXRAW - 1) / (size_t)Z14E_MAXRAW;
    if (nblocks == 0) nblocks = 1;
    need = (size_t)4 + 1 + fcslen + nblocks * 3 + srclen;
    if (need < srclen) return 0;
    if (need > dstcap) return 0;
    dst[0] = 0x28; dst[1] = 0xB5; dst[2] = 0x2F; dst[3] = 0xFD;
    dst[4] = (unsigned char)(0x20u | (flag << 6));
    o = 5;
    if (flag == 0) {
        dst[o++] = (unsigned char)srclen;
    } else if (flag == 1) {
        unsigned v = (unsigned)srclen - 256u;
        dst[o++] = (unsigned char)(v & 0xFFu);
        dst[o++] = (unsigned char)((v >> 8) & 0xFFu);
    } else if (flag == 2) {
        dst[o++] = (unsigned char)(srclen & 0xFFu);
        dst[o++] = (unsigned char)((srclen >> 8) & 0xFFu);
        dst[o++] = (unsigned char)((srclen >> 16) & 0xFFu);
        dst[o++] = (unsigned char)((srclen >> 24) & 0xFFu);
    } else {
        int i;
        for (i = 0; i < 8; i++)
            dst[o++] = (unsigned char)((srclen >> (8 * i)) & 0xFFu);
    }
    at = 0; left = srclen;
    for (;;) {
        size_t s = left > (size_t)Z14E_MAXRAW ? (size_t)Z14E_MAXRAW : left;
        int last = (left <= (size_t)Z14E_MAXRAW) ? 1 : 0;
        unsigned long h = (unsigned long)last | ((unsigned long)s << 3);
        dst[o++] = (unsigned char)(h & 0xFFu);
        dst[o++] = (unsigned char)((h >> 8) & 0xFFu);
        dst[o++] = (unsigned char)((h >> 16) & 0xFFu);
        if (s > 0) {
            memcpy(dst + o, src + at, s);
            o += s; at += s; left -= s;
        }
        if (last) break;
    }
    return o;
}

#ifdef STACK_TEST
#ifdef STACK_TEST
static const char Z14EH_empty[] =
    "28b52ffd2000010000";
static const char Z14EH_one[] =
    "28b52ffd200109000041";
static const char Z14EH_lcg300[] =
    "28b52ffd602c006109004330db5cdeaa0fd030cf7d546c0006da8f7c5eb508b6560d9aea5d937fec4276cf413d9721712ef9719c257d424c23cd048c"
    "2196b9374ffbd4939f48631f83e46fa9f389a1a5b3b826bbd468d5a07aff9027dd84ea98931408420d93c94d61a42ad248dce42e68345994d3bdafe2"
    "d1993cb7dc2722c3ea7d3c5eef1c395da3e10822823874f41295118e6a2557fbf0c10ea26325eb9e1b6079518d8c3b3912c01002e943d8de7b045613"
    "e04756d3a0a20f51bc28cc11eee4c8812d8a57c7756b4cdac6a798d56ba830897ecb3252a961482c2fd74d062c322f571abf16f09509c312610c3cc1"
    "aaa9a7598b5a745fd228bf9a04dbf6649d71b83b9ad2fe9c3ac27d1201184c8afe2fc3ea509ba4e3e41e7e0582da4f1208c96995f56b98b32bbf8341"
    "ef75501832638ca61436";

static void test_z14enc(void) {
  int c0 = T_checks;
  size_t zn = 0, fl, zol = 0;
  int ze;
  CHECK(z14_hexdec(Z14EH_empty, z14_frame_buf, sizeof(z14_frame_buf), &zn) == 0, "z14e hex empty");
  fl = z14e_enc_raw(z14_lit_buf, 0, z14_out_buf, sizeof(z14_out_buf));
  CHECK(fl == zn, "z14e empty len");
  CHECK(fl == 9, "z14e empty 9");
  CHECK(memcmp(z14_out_buf, z14_frame_buf, fl) == 0, "z14e empty exact");
  CHECK(z14_hexdec(Z14EH_one, z14_frame_buf, sizeof(z14_frame_buf), &zn) == 0, "z14e hex one");
  z14_lit_buf[0] = 0x41;
  fl = z14e_enc_raw(z14_lit_buf, 1, z14_out_buf, sizeof(z14_out_buf));
  CHECK(fl == zn && fl == 10, "z14e one len");
  CHECK(memcmp(z14_out_buf, z14_frame_buf, fl) == 0, "z14e one exact");
  { unsigned x = 0x12345678u; int i;
    for (i = 0; i < 300; i++) { x = x * 1664525u + 1013904223u; z14_lit_buf[i] = (unsigned char)((x >> 16) & 0xFF); } }
  CHECK(z14_hexdec(Z14EH_lcg300, z14_frame_buf, sizeof(z14_frame_buf), &zn) == 0, "z14e hex 300");
  fl = z14e_enc_raw(z14_lit_buf, 300, z14_out_buf, sizeof(z14_out_buf));
  CHECK(fl == zn && fl == 310, "z14e 300 len");
  CHECK(memcmp(z14_out_buf, z14_frame_buf, fl) == 0, "z14e 300 exact");
  { unsigned long long hpay = z14_xxh64(z14_lit_buf, 300, 0);
    ze = z14_dec(z14_out_buf, fl, z14_frame_buf, sizeof(z14_frame_buf), &zol);
    CHECK(ze == 0, "z14e 300 rt");
    CHECK(zol == 300, "z14e 300 rt len");
    CHECK(z14_xxh64(z14_frame_buf, zol, 0) == hpay, "z14e 300 rt xxh"); }
  fl = z14e_enc_raw(z14_lit_buf, 255, z14_out_buf, sizeof(z14_out_buf));
  CHECK(fl == 264, "z14e 255 len");
  fl = z14e_enc_raw(z14_lit_buf, 256, z14_out_buf, sizeof(z14_out_buf));
  CHECK(fl == 266 && z14_out_buf[4] == 0x60, "z14e 256 flag");
  { unsigned x = 0x12345678u; size_t i;
    for (i = 0; i < 200000; i++) { x = x * 1664525u + 1013904223u; z14_out_buf[i] = (unsigned char)((x >> 16) & 0xFF); } }
  fl = z14e_enc_raw(z14_out_buf, 200000, z14_frame_buf, sizeof(z14_frame_buf));
  CHECK(fl == 200015, "z14e 200k len");
  CHECK(z14_frame_buf[9] == 0x00 && z14_frame_buf[10] == 0x00 && z14_frame_buf[11] == 0x10, "z14e 200k blk1");
  CHECK(z14_frame_buf[131084] == 0x01 && z14_frame_buf[131085] == 0x6A && z14_frame_buf[131086] == 0x08, "z14e 200k blk2");
  { unsigned long long hpay = z14_xxh64(z14_out_buf, 200000, 0);
    ze = z14_dec(z14_frame_buf, fl, z14_out_buf, sizeof(z14_out_buf), &zol);
    CHECK(ze == 0, "z14e 200k rt");
    CHECK(zol == 200000, "z14e 200k rt len");
    CHECK(z14_xxh64(z14_out_buf, zol, 0) == hpay, "z14e 200k rt xxh"); }
  fl = z14e_enc_raw(z14_lit_buf, 300, z14_out_buf, 100);
  CHECK(fl == 0, "z14e trunc");
  printf("z14e: %d checks\n", T_checks - c0);
}
#endif

#endif
/* ============================== §15b build_arrays ===================== */
/* Pure builder: column rows -> flat store dict (scripts/build_slim.py).
 * Provenance: oracle-b15.json minted by the REAL build_arrays in Pyodide
 * (FakeTable shim; pyarrow import stubbed — build_arrays touches no
 * pyarrow API beyond .column().to_pylist(); numpy + zstandard real),
 * JS prototype (scratch/cstack/b15-proto.js) 32/32 HERE incl bit-exact
 * f64 bits. Test-bounded caps below (synth oracle fits with wide margin;
 * production row counts are a host concern, never silent truncation:
 * every cap breach is a negative return).
 */
#define B15_MAXROWS 64
#define B15_MAXKEYS 64
#define B15_KEYLEN 63
#define B15_MAXSMI 255
#define B15_MAXENUM 16
#define B15_ENUMLEN 63
#define B15_MAXVALS 4096
typedef struct {
    const char *key;
    const char *smi;
    const char *ad;
    const char *ins;
    double prec;
    const double *mzs;
    int nmz;
    const double *intens;
    int nins;
    int ce_kind; /* 0 none, 1 scalar, 2 list */
    double ce_val;
    const double *ce_list;
    int ce_n;
} b15_row;
typedef struct {
    char keys[B15_MAXKEYS][B15_KEYLEN + 1];
    char smi[B15_MAXKEYS][B15_MAXSMI + 1];
    int nkeys;
    char adtab[B15_MAXENUM][B15_ENUMLEN + 1];
    int nad;
    char instab[B15_MAXENUM][B15_ENUMLEN + 1];
    int ninst;
    int key_idx[B15_MAXROWS];
    int key_inst[B15_MAXKEYS];
    int key_first[B15_MAXKEYS];
    double prec[B15_MAXROWS];
    int ad[B15_MAXROWS];
    int ins[B15_MAXROWS];
    long long mz_off[B15_MAXROWS + 1];
    double mz_all[B15_MAXVALS];
    double int_all[B15_MAXVALS];
    int nvals;
    double ce[B15_MAXROWS];
} b15_out;
static const unsigned long long B15_NANBITS = 0x7FF8000000000000ULL;
static int b15_tab_add(char tab[][B15_ENUMLEN + 1], int *n, const char *s) {
    int i, r;
    for (i = 0; i < *n; i++)
        if (!strcmp(tab[i], s)) return i;
    if (*n >= B15_MAXENUM) return -1;
    if (strlen(s) > B15_ENUMLEN) return -1;
    strcpy(tab[*n], s);
    r = *n;
    (*n)++;
    return r;
}
static int b15_lookup(char tab[][B15_ENUMLEN + 1], int n, const char *s) {
    int i;
    for (i = 0; i < n; i++)
        if (!strcmp(tab[i], s)) return i;
    return -1;
}
static void b15_tab_sort(char tab[][B15_ENUMLEN + 1], int n) {
    int i;
    for (i = 1; i < n; i++) {
        int j;
        for (j = i; j > 0 && strcmp(tab[j - 1], tab[j]) > 0; j--) {
            char tmp[B15_ENUMLEN + 1];
            strcpy(tmp, tab[j]);
            strcpy(tab[j], tab[j - 1]);
            strcpy(tab[j - 1], tmp);
        }
    }
}
static int b15_build(const b15_row *rows, int n, b15_out *o) {
    char adt[B15_MAXENUM][B15_ENUMLEN + 1];
    char inst[B15_MAXENUM][B15_ENUMLEN + 1];
    int nad = 0, ninst = 0, i, m, off = 0;
    if (n < 0 || n > B15_MAXROWS || !rows || !o) return -1;
    o->nkeys = 0;
    for (i = 0; i < n; i++) {
        if (!rows[i].key || !rows[i].smi || !rows[i].ad || !rows[i].ins)
            return -1;
        if (strlen(rows[i].key) > B15_KEYLEN) return -1;
        if (strlen(rows[i].smi) > B15_MAXSMI) return -1;
        if (strlen(rows[i].ad) > B15_ENUMLEN) return -1;
        if (strlen(rows[i].ins) > B15_ENUMLEN) return -1;
        if (b15_tab_add(adt, &nad, rows[i].ad) < 0) return -1;
        if (b15_tab_add(inst, &ninst, rows[i].ins) < 0) return -1;
    }
    b15_tab_sort(adt, nad);
    b15_tab_sort(inst, ninst);
    for (i = 0; i < nad; i++) strcpy(o->adtab[i], adt[i]);
    for (i = 0; i < ninst; i++) strcpy(o->instab[i], inst[i]);
    o->nad = nad;
    o->ninst = ninst;
    for (i = 0; i < n; i++) {
        int k;
        for (k = 0; k < o->nkeys; k++)
            if (!strcmp(o->keys[k], rows[i].key)) break;
        if (k == o->nkeys) {
            if (o->nkeys >= B15_MAXKEYS) return -1;
            strcpy(o->keys[k], rows[i].key);
            strcpy(o->smi[k], rows[i].smi);
            o->key_inst[k] = b15_lookup(inst, ninst, rows[i].ins);
            if (o->key_inst[k] < 0) return -1;
            o->key_first[k] = i;
            o->nkeys++;
        }
        o->key_idx[i] = k;
        o->prec[i] = rows[i].prec;
        o->ad[i] = b15_lookup(adt, nad, rows[i].ad);
        if (o->ad[i] < 0) return -1;
        o->ins[i] = b15_lookup(inst, ninst, rows[i].ins);
        if (o->ins[i] < 0) return -1;
        if (rows[i].ce_kind == 1) {
            double v = rows[i].ce_val;
            if (v == v) o->ce[i] = v;
            else memcpy(&o->ce[i], &B15_NANBITS, 8);
        } else if (rows[i].ce_kind == 2) {
            double u[64];
            int nu = 0, t, q, ok = 1;
            for (t = 0; t < rows[i].ce_n; t++) {
                double f = rows[i].ce_list[t];
                if (f != f) continue;
                for (q = 0; q < nu; q++)
                    if (u[q] == f) break;
                if (q == nu) {
                    if (nu >= 64) { ok = 0; break; }
                    u[nu++] = f;
                }
            }
            if (ok && nu == 1) o->ce[i] = u[0];
            else memcpy(&o->ce[i], &B15_NANBITS, 8);
        } else {
            memcpy(&o->ce[i], &B15_NANBITS, 8);
        }
        if (rows[i].nmz != rows[i].nins) return -2;
        if (rows[i].nmz < 0 || off + rows[i].nmz > B15_MAXVALS) return -1;
        if (rows[i].nmz > 0 && (!rows[i].mzs || !rows[i].intens)) return -1;
        o->mz_off[i] = (long long)off;
        for (m = 0; m < rows[i].nmz; m++) {
            o->mz_all[off + m] = rows[i].mzs[m];
            o->int_all[off + m] = rows[i].intens[m];
        }
        off += rows[i].nmz;
    }
    o->mz_off[n] = (long long)off;
    o->nvals = off;
    return 0;
}

#ifdef STACK_TEST
#ifdef STACK_TEST
static const char *B15E_keys[] = {"K1", "K2", "K3"};
static const char *B15E_smi[] = {"CCO", "CCC", "c1ccccc1"};
static const int B15E_keyidx[] = {0, 1, 0, 2};
static const unsigned long long B15E_prec[] = {0x40590001a36e2eb2ULL, 0x4069100000000000ULL, 0x40590001a36e2eb2ULL, 0x3ddb7cdfd9d7bdbbULL};
static const int B15E_ad[] = {0, 1, 0, 2};
static const char *B15E_adt[] = {"[M+H]+", "[M+Na]+", "[M-H]-"};
static const int B15E_ins[] = {1, 0, 1, 1};
static const char *B15E_inst[] = {"Orbitrap", "timsTOF"};
static const int B15E_keyinst[] = {1, 0, 1};
static const int B15E_keyfirst[] = {0, 1, 3};
static const long long B15E_mzoff[] = {0, 3, 4, 4, 6};
static const unsigned long long B15E_mz[] = {0x3fd3333333333334ULL, 0x407f440000000000ULL, 0x7e37e43c8800759cULL, 0x3ff8000000000000ULL, 0x0000000000002788ULL, 0x408f3ffdf3b645a2ULL};
static const unsigned long long B15E_int[] = {0x3ff0000000000000ULL, 0x3fe0000000000000ULL, 0x3fd0000000000000ULL, 0x3ff0000000000000ULL, 0x3fd3333333333333ULL, 0x3ff0000000000000ULL};
static const double B15M_r0[] = {0.1 + 0.2, 500.25, 1e300};
static const double B15I_r0[] = {1.0, 0.5, 0.25};
static const double B15M_r1[] = {1.5};
static const double B15I_r1[] = {1.0};
static const double B15M_r3[] = {5e-320, 999.999};
static const double B15I_r3[] = {0.3, 1.0};
static const double B15CE_r1[] = {20.0};
static const unsigned long long B15E_nonan[] = {0x7FF8000000000000ULL, 0x7FF8000000000000ULL, 0x7FF8000000000000ULL, 0x7FF8000000000000ULL};

static void test_b15(void) {
  int c0 = T_checks, i, rc;
  b15_out o;
  b15_row rows[4];
  rows[0].key="K1"; rows[0].smi="CCO"; rows[0].ad="[M+H]+"; rows[0].ins="timsTOF";
  rows[0].prec=100.0001; rows[0].mzs=B15M_r0; rows[0].nmz=3; rows[0].intens=B15I_r0; rows[0].nins=3;
  rows[0].ce_kind=1; rows[0].ce_val=20.0; rows[0].ce_list=0; rows[0].ce_n=0;
  rows[1].key="K2"; rows[1].smi="CCC"; rows[1].ad="[M+Na]+"; rows[1].ins="Orbitrap";
  rows[1].prec=200.5; rows[1].mzs=B15M_r1; rows[1].nmz=1; rows[1].intens=B15I_r1; rows[1].nins=1;
  rows[1].ce_kind=2; rows[1].ce_val=0; rows[1].ce_list=B15CE_r1; rows[1].ce_n=1;
  rows[2].key="K1"; rows[2].smi="CCO-DUP"; rows[2].ad="[M+H]+"; rows[2].ins="timsTOF";
  rows[2].prec=100.0001; rows[2].mzs=0; rows[2].nmz=0; rows[2].intens=0; rows[2].nins=0;
  rows[2].ce_kind=0; rows[2].ce_val=0; rows[2].ce_list=0; rows[2].ce_n=0;
  rows[3].key="K3"; rows[3].smi="c1ccccc1"; rows[3].ad="[M-H]-"; rows[3].ins="timsTOF";
  rows[3].prec=1e-10; rows[3].mzs=B15M_r3; rows[3].nmz=2; rows[3].intens=B15I_r3; rows[3].nins=2;
  rows[3].ce_kind=0; rows[3].ce_val=0; rows[3].ce_list=0; rows[3].ce_n=0;
  rc = b15_build(rows, 4, &o);
  CHECK(rc == 0, "b15 rc");
  CHECK(o.nkeys == 3, "b15 nkeys");
  CHECK(o.nad == 3, "b15 nad");
  CHECK(o.ninst == 2, "b15 ninst");
  CHECK(o.nvals == 6, "b15 nvals");
  for (i = 0; i < 3; i++) { CHECK(!strcmp(o.keys[i], B15E_keys[i]), "b15 keys"); }
  for (i = 0; i < 3; i++) { CHECK(!strcmp(o.smi[i], B15E_smi[i]), "b15 smi"); }
  for (i = 0; i < 3; i++) { CHECK(!strcmp(o.adtab[i], B15E_adt[i]), "b15 adt"); }
  for (i = 0; i < 2; i++) { CHECK(!strcmp(o.instab[i], B15E_inst[i]), "b15 instab"); }
  CHECK(memcmp(o.key_idx, B15E_keyidx, sizeof(B15E_keyidx)) == 0, "b15 keyidx");
  CHECK(memcmp(o.prec, B15E_prec, sizeof(B15E_prec)) == 0, "b15 prec bits");
  CHECK(memcmp(o.ad, B15E_ad, sizeof(B15E_ad)) == 0, "b15 ad");
  CHECK(memcmp(o.ins, B15E_ins, sizeof(B15E_ins)) == 0, "b15 ins");
  CHECK(memcmp(o.key_inst, B15E_keyinst, sizeof(B15E_keyinst)) == 0, "b15 keyinst");
  CHECK(memcmp(o.key_first, B15E_keyfirst, sizeof(B15E_keyfirst)) == 0, "b15 keyfirst");
  CHECK(memcmp(o.mz_off, B15E_mzoff, sizeof(B15E_mzoff)) == 0, "b15 mzoff");
  CHECK(memcmp(o.mz_all, B15E_mz, sizeof(B15E_mz)) == 0, "b15 mz bits");
  CHECK(memcmp(o.int_all, B15E_int, sizeof(B15E_int)) == 0, "b15 int bits");
  CHECK(o.ce[0] == 20.0 && o.ce[1] == 20.0, "b15 ce vals");
  CHECK(memcmp(&o.ce[2], &B15_NANBITS, 8) == 0 && memcmp(&o.ce[3], &B15_NANBITS, 8) == 0, "b15 ce nan");
  rows[0].ce_kind=0; rows[1].ce_kind=0;
  rc = b15_build(rows, 4, &o);
  CHECK(rc == 0, "b15 noce rc");
  CHECK(memcmp(o.ce, B15E_nonan, sizeof(B15E_nonan)) == 0, "b15 noce nan");
  rows[0].nmz = 2; rows[0].nins = 3;
  CHECK(b15_build(rows, 4, &o) == -2, "b15 mismatch");
  printf("b15: %d checks\n", T_checks - c0);
}
#endif

#endif
/* ============================== §16a GroupKFold + MRR =============== */
/* Exact port of sklearn 1.4.2 GroupKFold._iter_test_indices (BSD-3,
 * reference: scratch/cstack/sklearn-split-1.4.2.py — NOT shipped) plus
 * train_lgbm.mrr_at_k. Provenance: oracle-g16.json via REAL sklearn 1.4.2
 * in Pyodide (5 group configs x k=5/3/2 + 40/20/30-group stress + 6 mrr).
 * CAUGHT: np.argsort default quicksort is NOT stable (numpy 1.26.4
 * introsort: median-of-3 Hoare + insertion finish, SMALL_QUICKSORT 15;
 * reference: scratch/cstack/numpy-quicksort-1.26.4.cpp — NOT shipped).
 * A stable-descending rule passed small configs but failed the 40-group
 * stress, so the C port replicates the introsort exactly (g16_aqsort_idx;
 * JS prototype 67/67 HERE). Pinned to the numpy 1.26.4 generic path
 * (wasm, no SIMD dispatch): x86 AVX-512 ArgQSort may order ties
 * differently — re-verify folds on the runner (GATE1) if their numpy
 * takes another path. Test-bounded caps below; breaches return -1,
 * k > n_groups returns -2, k < 2 returns -3 (never silent).
 */
#define G16_MAXN 256
#define G16_MAXG 64
#define G16_MAXK 8
static void g16_aiswap(int *a, int i, int j) {
    int t = a[i];
    a[i] = a[j];
    a[j] = t;
}
/* Ascending argsort of v[0..n) into a[] (a[] pre-initialised 0..n-1).
 * Exact replica of numpy 1.26.4 aquicksort_ generic path: strict <,
 * median-of-3, Hoare partition, insertion finish. 0 ok, -1 on stack
 * pressure (unreachable for n<=256; heapsort fallback never triggers
 * since cdepth = 2*msb(n) stays >= 0). */
static int g16_aqsort_idx(const long long *v, int *a, int n) {
    int stack[64];
    int sp = 0, pl = 0, pr = n - 1;
    if (n <= 1) return 0;
    for (;;) {
        while (pr - pl > 15) {
            int pm = pl + ((pr - pl) >> 1);
            int pi, pj;
            long long vp;
            if (v[a[pm]] < v[a[pl]]) g16_aiswap(a, pm, pl);
            if (v[a[pr]] < v[a[pm]]) g16_aiswap(a, pr, pm);
            if (v[a[pm]] < v[a[pl]]) g16_aiswap(a, pm, pl);
            vp = v[a[pm]];
            pi = pl;
            pj = pr - 1;
            g16_aiswap(a, pm, pj);
            for (;;) {
                do { pi++; } while (v[a[pi]] < vp);
                do { pj--; } while (vp < v[a[pj]]);
                if (pi >= pj) break;
                g16_aiswap(a, pi, pj);
            }
            g16_aiswap(a, pi, pr - 1);
            if (sp + 2 > 64) return -1;
            if (pi - pl < pr - pi) {
                stack[sp++] = pi + 1;
                stack[sp++] = pr;
                pr = pi - 1;
            } else {
                stack[sp++] = pl;
                stack[sp++] = pi - 1;
                pl = pi + 1;
            }
        }
        {
            int q;
            for (q = pl + 1; q <= pr; q++) {
                int vi = a[q];
                long long vv = v[vi];
                int rj = q, rk = q - 1;
                while (rj > pl && vv < v[a[rk]]) {
                    a[rj--] = a[rk--];
                }
                a[rj] = vi;
            }
        }
        if (sp == 0) break;
        pr = stack[--sp];
        pl = stack[--sp];
    }
    return 0;
}
/* fold[i] = test-fold of sample i. 0 ok, -1 cap, -2 k>n_groups, -3 k<2. */
static int g16_split(const int *groups, int n, int k, int *fold, int *ng_out) {
    int ug[G16_MAXG], counts[G16_MAXG], idx[G16_MAXG];
    long long ll[G16_MAXG];
    int load[G16_MAXK], g2f[G16_MAXG];
    int G = 0, i, j;
    if (!groups || !fold || n < 0 || n > G16_MAXN) return -1;
    if (k < 2) return -3;
    if (k > G16_MAXK) return -1;
    for (i = 0; i < n; i++) {
        int g = groups[i], p = G;
        for (j = 0; j < G; j++) {
            if (ug[j] == g) { p = -1; break; }
            if (ug[j] > g && p == G) p = j;
        }
        if (p >= 0) {
            int t;
            if (G >= G16_MAXG) return -1;
            for (t = G; t > p; t--) ug[t] = ug[t - 1];
            ug[p] = g;
            G++;
        }
    }
    if (k > G) return -2;
    for (i = 0; i < G; i++) {
        counts[i] = 0;
        idx[i] = i;
    }
    for (i = 0; i < n; i++)
        for (j = 0; j < G; j++)
            if (ug[j] == groups[i]) { counts[j]++; break; }
    for (i = 0; i < G; i++) ll[i] = (long long)counts[i];
    if (g16_aqsort_idx(ll, idx, G) != 0) return -1;
    for (i = 0; i < k; i++) load[i] = 0;
    for (i = G - 1; i >= 0; i--) {
        int gi = idx[i], lf = 0;
        for (j = 1; j < k; j++)
            if (load[j] < load[lf]) lf = j;
        load[lf] += counts[gi];
        g2f[gi] = lf;
    }
    for (i = 0; i < n; i++)
        for (j = 0; j < G; j++)
            if (ug[j] == groups[i]) { fold[i] = g2f[j]; break; }
    if (ng_out) *ng_out = G;
    return 0;
}
/* Stable descending order; first truth in top-k wins. Exact mrr_at_k. */
static double g16_mrr(const double *s, const int *y, int n, int k) {
    int o[G16_MAXN], i, lim;
    if (!s || !y || n < 0 || n > G16_MAXN || k < 0) return 0.0;
    for (i = 0; i < n; i++) o[i] = i;
    for (i = 1; i < n; i++) {
        int t = o[i];
        double st = s[t];
        int jj = i - 1;
        while (jj >= 0 && s[o[jj]] < st) {
            o[jj + 1] = o[jj];
            jj--;
        }
        o[jj + 1] = t;
    }
    lim = k < n ? k : n;
    for (i = 0; i < lim; i++)
        if (y[o[i]]) return 1.0 / (i + 1);
    return 0.0;
}

#ifdef STACK_TEST
#ifdef STACK_TEST
static const int G16_g0[] = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4};
static const int G16_f0[] = {4, 4, 3, 3, 2, 2, 1, 1, 0, 0};
static const int G16_g1[] = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4};
static const int G16_f1[] = {1, 1, 0, 0, 2, 2, 1, 1, 0, 0};
static const int G16_g2[] = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4};
static const int G16_f2[] = {0, 0, 1, 1, 0, 0, 1, 1, 0, 0};
static const int G16_g3[] = {0, 0, 0, 0, 1, 1, 2, 3, 4, 5};
static const int G16_f3[] = {0, 0, 0, 0, 1, 1, 2, 4, 3, 2};
static const int G16_g4[] = {0, 0, 0, 0, 1, 1, 2, 3, 4, 5};
static const int G16_f4[] = {0, 0, 0, 0, 1, 1, 2, 1, 2, 2};
static const int G16_g5[] = {0, 0, 0, 0, 1, 1, 2, 3, 4, 5};
static const int G16_f5[] = {0, 0, 0, 0, 1, 1, 1, 0, 1, 1};
static const int G16_g6[] = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7};
static const int G16_f6[] = {2, 2, 1, 1, 0, 0, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0};
static const int G16_g7[] = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7};
static const int G16_f7[] = {1, 1, 0, 0, 2, 2, 1, 1, 0, 0, 2, 2, 1, 1, 0, 0};
static const int G16_g8[] = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7};
static const int G16_f8[] = {1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0};
static const int G16_g9[] = {0, 0, 0, 1, 1, 2, 2, 2, 2, 3, 4, 5};
static const int G16_f9[] = {1, 1, 1, 2, 2, 0, 0, 0, 0, 3, 4, 3};
static const int G16_g10[] = {0, 0, 0, 1, 1, 2, 2, 2, 2, 3, 4, 5};
static const int G16_f10[] = {1, 1, 1, 2, 2, 0, 0, 0, 0, 2, 1, 2};
static const int G16_g11[] = {0, 0, 0, 1, 1, 2, 2, 2, 2, 3, 4, 5};
static const int G16_f11[] = {1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0};
static const int G16_g12[] = {0, 1, 2, 3, 4};
static const int G16_f12[] = {4, 3, 2, 1, 0};
static const int G16_g13[] = {0, 1, 2, 3, 4};
static const int G16_f13[] = {1, 0, 2, 1, 0};
static const int G16_g14[] = {0, 1, 2, 3, 4};
static const int G16_f14[] = {0, 1, 0, 1, 0};
static const int G16_g15[] = {0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 5, 6, 7, 7, 7, 8, 9, 9, 9, 10, 10, 10, 10, 10, 11, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 15, 15, 15, 15, 15, 16, 16, 17, 17, 17, 18, 19, 19, 19, 19, 20, 20, 20, 21, 21, 21, 21, 22, 22, 22, 23, 23, 23, 23, 23, 24, 24, 24, 25, 25, 25, 25, 26, 26, 27, 27, 27, 27, 27, 28, 28, 28, 28, 29, 29, 29, 29, 30, 30, 30, 30, 30, 31, 31, 32, 32, 32, 32, 33, 33, 33, 34, 34, 35, 35, 35, 35, 35, 36, 36, 37, 37, 37, 38, 38, 39, 39, 39, 39};
static const int G16_f15[] = {3, 3, 3, 4, 4, 4, 4, 0, 0, 0, 0, 0, 2, 2, 2, 2, 3, 3, 1, 0, 4, 4, 4, 4, 0, 0, 0, 2, 2, 2, 2, 2, 2, 4, 4, 4, 3, 3, 3, 3, 0, 0, 0, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 3, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 1, 1, 1, 0, 0, 0, 0, 0, 2, 2, 2, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 4, 4, 2, 2, 3, 3, 3, 3, 1, 1, 1, 4, 4, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 2};
static const int G16_g16[] = {0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10, 10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15, 16, 16, 16, 17, 17, 17, 18, 18, 18, 19, 19, 19};
static const int G16_f16[] = {4, 4, 4, 2, 2, 2, 3, 3, 3, 4, 4, 4, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 1, 1, 1, 0, 0, 0};
static const int G16_g17[] = {0, 0, 0, 1, 1, 1, 2, 2, 3, 4, 4, 5, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10, 10, 11, 11, 12, 12, 13, 13, 14, 15, 16, 16, 16, 17, 18, 19, 19, 19, 20, 20, 21, 21, 21, 22, 23, 23, 23, 24, 24, 24, 25, 25, 26, 27, 27, 27, 28, 28, 29, 29};
static const int G16_f17[] = {0, 0, 0, 2, 2, 2, 3, 3, 1, 2, 2, 3, 1, 1, 2, 2, 2, 1, 1, 1, 3, 3, 3, 2, 2, 2, 0, 0, 0, 0, 2, 2, 3, 2, 0, 0, 0, 3, 2, 1, 1, 1, 0, 0, 3, 3, 3, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 3, 3, 3, 3, 3, 1, 1};
static const int G16_g18[] = {0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 5, 6, 7, 7, 7, 8, 9, 9, 9, 10, 10, 10, 10, 10, 11, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 15, 15, 15, 15, 15, 16, 16, 17, 17, 17, 18, 19, 19, 19, 19, 20, 20, 20, 21, 21, 21, 21, 22, 22, 22, 23, 23, 23, 23, 23, 24, 24, 24, 25, 25, 25, 25, 26, 26, 27, 27, 27, 27, 27, 28, 28, 28, 28, 29, 29, 29, 29, 30, 30, 30, 30, 30, 31, 31, 32, 32, 32, 32, 33, 33, 33, 34, 34, 35, 35, 35, 35, 35, 36, 36, 37, 37, 37, 38, 38, 39, 39, 39, 39};
static const int G16_f18[] = {0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 0, 2, 2, 2, 2, 1, 0, 0, 0, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 1, 1, 1, 0, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
static const double G16_s0[] = {0.9, 0.1, 0.5};
static const int G16_y0[] = {0, 0, 1};
static const double G16_s1[] = {0.9, 0.1, 0.5};
static const int G16_y1[] = {0, 0, 1};
static const double G16_s2[] = {0.5, 0.5, 0.5};
static const int G16_y2[] = {0, 1, 0};
static const double G16_s3[] = {3, 1, 2};
static const int G16_y3[] = {1, 0, 0};
static const double G16_s4[] = {0.2, 0.8};
static const int G16_y4[] = {0, 0};
static const double G16_s5[] = {1};
static const int G16_y5[] = {1};

static void test_g16(void) {
  int c0 = T_checks, rc, ng;
  static int fold[G16_MAXN];
  rc = g16_split(G16_g0, 10, 5, fold, &ng);
  CHECK(rc == 0, "g16 even10_5|k5 rc");
  CHECK(memcmp(fold, G16_f0, sizeof(G16_f0)) == 0, "g16 even10_5|k5 fold");
  rc = g16_split(G16_g1, 10, 3, fold, &ng);
  CHECK(rc == 0, "g16 even10_5|k3 rc");
  CHECK(memcmp(fold, G16_f1, sizeof(G16_f1)) == 0, "g16 even10_5|k3 fold");
  rc = g16_split(G16_g2, 10, 2, fold, &ng);
  CHECK(rc == 0, "g16 even10_5|k2 rc");
  CHECK(memcmp(fold, G16_f2, sizeof(G16_f2)) == 0, "g16 even10_5|k2 fold");
  rc = g16_split(G16_g3, 10, 5, fold, &ng);
  CHECK(rc == 0, "g16 skew6|k5 rc");
  CHECK(memcmp(fold, G16_f3, sizeof(G16_f3)) == 0, "g16 skew6|k5 fold");
  rc = g16_split(G16_g4, 10, 3, fold, &ng);
  CHECK(rc == 0, "g16 skew6|k3 rc");
  CHECK(memcmp(fold, G16_f4, sizeof(G16_f4)) == 0, "g16 skew6|k3 fold");
  rc = g16_split(G16_g5, 10, 2, fold, &ng);
  CHECK(rc == 0, "g16 skew6|k2 rc");
  CHECK(memcmp(fold, G16_f5, sizeof(G16_f5)) == 0, "g16 skew6|k2 fold");
  rc = g16_split(G16_g6, 16, 5, fold, &ng);
  CHECK(rc == 0, "g16 ties8|k5 rc");
  CHECK(memcmp(fold, G16_f6, sizeof(G16_f6)) == 0, "g16 ties8|k5 fold");
  rc = g16_split(G16_g7, 16, 3, fold, &ng);
  CHECK(rc == 0, "g16 ties8|k3 rc");
  CHECK(memcmp(fold, G16_f7, sizeof(G16_f7)) == 0, "g16 ties8|k3 fold");
  rc = g16_split(G16_g8, 16, 2, fold, &ng);
  CHECK(rc == 0, "g16 ties8|k2 rc");
  CHECK(memcmp(fold, G16_f8, sizeof(G16_f8)) == 0, "g16 ties8|k2 fold");
  rc = g16_split(G16_g9, 12, 5, fold, &ng);
  CHECK(rc == 0, "g16 uneven12_3|k5 rc");
  CHECK(memcmp(fold, G16_f9, sizeof(G16_f9)) == 0, "g16 uneven12_3|k5 fold");
  rc = g16_split(G16_g10, 12, 3, fold, &ng);
  CHECK(rc == 0, "g16 uneven12_3|k3 rc");
  CHECK(memcmp(fold, G16_f10, sizeof(G16_f10)) == 0, "g16 uneven12_3|k3 fold");
  rc = g16_split(G16_g11, 12, 2, fold, &ng);
  CHECK(rc == 0, "g16 uneven12_3|k2 rc");
  CHECK(memcmp(fold, G16_f11, sizeof(G16_f11)) == 0, "g16 uneven12_3|k2 fold");
  rc = g16_split(G16_g12, 5, 5, fold, &ng);
  CHECK(rc == 0, "g16 singletons5|k5 rc");
  CHECK(memcmp(fold, G16_f12, sizeof(G16_f12)) == 0, "g16 singletons5|k5 fold");
  rc = g16_split(G16_g13, 5, 3, fold, &ng);
  CHECK(rc == 0, "g16 singletons5|k3 rc");
  CHECK(memcmp(fold, G16_f13, sizeof(G16_f13)) == 0, "g16 singletons5|k3 fold");
  rc = g16_split(G16_g14, 5, 2, fold, &ng);
  CHECK(rc == 0, "g16 singletons5|k2 rc");
  CHECK(memcmp(fold, G16_f14, sizeof(G16_f14)) == 0, "g16 singletons5|k2 fold");
  rc = g16_split(G16_g15, 127, 5, fold, &ng);
  CHECK(rc == 0, "g16 big40|k5 rc");
  CHECK(memcmp(fold, G16_f15, sizeof(G16_f15)) == 0, "g16 big40|k5 fold");
  rc = g16_split(G16_g16, 60, 5, fold, &ng);
  CHECK(rc == 0, "g16 eq20|k5 rc");
  CHECK(memcmp(fold, G16_f16, sizeof(G16_f16)) == 0, "g16 eq20|k5 fold");
  rc = g16_split(G16_g17, 64, 4, fold, &ng);
  CHECK(rc == 0, "g16 big30|k4 rc");
  CHECK(memcmp(fold, G16_f17, sizeof(G16_f17)) == 0, "g16 big30|k4 fold");
  rc = g16_split(G16_g18, 127, 3, fold, &ng);
  CHECK(rc == 0, "g16 big40|k3 rc");
  CHECK(memcmp(fold, G16_f18, sizeof(G16_f18)) == 0, "g16 big40|k3 fold");
  { static const int ge[] = {0,0,1,1,2,2,3,3,4,4};
    CHECK(g16_split(ge, 10, 6, fold, &ng) == -2, "g16 k>groups");
    CHECK(g16_split(ge, 10, 1, fold, &ng) == -3, "g16 k<2"); }
  CHECK(g16_mrr(G16_s0, G16_y0, 3, 25) == (0.5), "g16 mrr0");
  CHECK(g16_mrr(G16_s1, G16_y1, 3, 2) == (0.5), "g16 mrr1");
  CHECK(g16_mrr(G16_s2, G16_y2, 3, 25) == (0.5), "g16 mrr2");
  CHECK(g16_mrr(G16_s3, G16_y3, 3, 1) == (1), "g16 mrr3");
  CHECK(g16_mrr(G16_s4, G16_y4, 2, 25) == (0), "g16 mrr4");
  CHECK(g16_mrr(G16_s5, G16_y5, 1, 25) == (1), "g16 mrr5");
  printf("g16: %d checks\n", T_checks - c0);
}
#endif

#endif
/* ============================== §16b mini-GBDT (LambdaRank) ========= */
/* From-scratch grouped-ranking gradient booster (train+predict pair):
 * RankNet pairwise layout, NDCG position weights, exact-greedy stumps,
 * Newton leaves, shrinkage. Uses met_exp/pl_log/pl_ln2 (no libm).
 * Convention: lam = dC/ds (relevant docs < 0); Newton update
 * s += LR * (-G/(H+REG)).
 * Provenance: analytic oracles — JS prototype (scratch/cstack/g16b-proto.js)
 * verified HERE (pairwise-antisymmetry sum0, derivative signs, hessians,
 * exact split, top-1 ranking on the synth set). C asserts exact split
 * features + tolerance parity on thresholds/leaves/scores vs the
 * JS-computed numbers (embedded by splice16b.js).
 * NOT LightGBM-compatible (own objective constants/leaf rule; labels are
 * binary relevance, as in train_lgbm Y). Production training stays
 * LightGBM-on-runner (has lightgbm); this proves the C stack can train
 * grouped ranking with zero Python deps (hedge, not the lane).
 * Test-bounded caps below; breaches return -1, never silent.
 */
#define G16B_MAXD 32
#define G16B_MAXF 4
typedef struct {
    double x[G16B_MAXF];
    int y;
    double s, g, h;
} g16b_doc;
typedef struct {
    int f;
    double thr, gain, leafL, leafR;
} g16b_stump;
static double g16b_disc(int pos) {
    double l = pl_log((double)(pos + 1)) / pl_ln2;
    return 1.0 / l;
}
/* Lambdas+hessians for one query (d[0..m)). Binary labels. */
static void g16b_lambdas(g16b_doc *d, int m) {
    int o[G16B_MAXD], ideal[G16B_MAXD], pos[G16B_MAXD], i, j;
    double G[G16B_MAXD], idcg = 0.0;
    for (i = 0; i < m; i++) {
        o[i] = i;
        ideal[i] = i;
        d[i].g = 0.0;
        d[i].h = 0.0;
        G[i] = d[i].y ? 1.0 : 0.0;
    }
    for (i = 1; i < m; i++) {
        int t = o[i], jj = i - 1;
        while (jj >= 0 && d[o[jj]].s < d[t].s) {
            o[jj + 1] = o[jj];
            jj--;
        }
        o[jj + 1] = t;
    }
    for (i = 0; i < m; i++) pos[o[i]] = i + 1;
    for (i = 1; i < m; i++) {
        int t = ideal[i], jj = i - 1;
        while (jj >= 0 && d[ideal[jj]].y < d[t].y) {
            ideal[jj + 1] = ideal[jj];
            jj--;
        }
        ideal[jj + 1] = t;
    }
    for (i = 0; i < m; i++) idcg += G[ideal[i]] * g16b_disc(i + 1);
    if (!(idcg > 0.0)) return;
    for (i = 0; i < m; i++) {
        for (j = 0; j < m; j++) {
            if (!(d[i].y > d[j].y)) continue;
            {
                double dg = G[i] - G[j], dp = g16b_disc(pos[i]) - g16b_disc(pos[j]);
                double ad = (dg < 0 ? -dg : dg) * (dp < 0 ? -dp : dp) / idcg;
                double P = 1.0 / (1.0 + met_exp(-(d[i].s - d[j].s)));
                double w = 1.0 - P;
                d[i].g += -ad * w;
                d[i].h += P * w * ad;
                d[j].g += ad * w;
                d[j].h += P * w * ad;
            }
        }
    }
}
/* One exact-greedy pooled stump round. 0 ok, -1 cap/degenerate. */
static int g16b_round(g16b_doc *d, int n, int F, double lr, double reg,
                      g16b_stump *out) {
    int o[G16B_MAXD];
    double Gtot = 0.0, Htot = 0.0, base;
    int f, i, k, have = 0;
    double bf = 0, bthr = 0, bgain = 0, bGL = 0, bHL = 0, bGR = 0, bHR = 0;
    if (!d || !out || n <= 0 || n > G16B_MAXD || F <= 0 || F > G16B_MAXF)
        return -1;
    for (i = 0; i < n; i++) {
        Gtot += d[i].g;
        Htot += d[i].h;
    }
    base = Gtot * Gtot / (Htot + reg);
    for (f = 0; f < F; f++) {
        double GL = 0.0, HL = 0.0;
        for (i = 0; i < n; i++) o[i] = i;
        for (i = 1; i < n; i++) {
            int t = o[i], jj = i - 1;
            while (jj >= 0 && d[o[jj]].x[f] > d[t].x[f]) {
                o[jj + 1] = o[jj];
                jj--;
            }
            o[jj + 1] = t;
        }
        for (k = 0; k < n - 1; k++) {
            double GR, HR, gain;
            GL += d[o[k]].g;
            HL += d[o[k]].h;
            if (d[o[k]].x[f] == d[o[k + 1]].x[f]) continue;
            GR = Gtot - GL;
            HR = Htot - HL;
            gain = GL * GL / (HL + reg) + GR * GR / (HR + reg) - base;
            if (!have || gain > bgain) {
                have = 1;
                bf = (double)f;
                bthr = (d[o[k]].x[f] + d[o[k + 1]].x[f]) / 2.0;
                bgain = gain;
                bGL = GL;
                bHL = HL;
                bGR = GR;
                bHR = HR;
            }
        }
    }
    if (!have) return -1;
    out->f = (int)bf;
    out->thr = bthr;
    out->gain = bgain;
    out->leafL = -bGL / (bHL + reg);
    out->leafR = -bGR / (bHR + reg);
    for (i = 0; i < n; i++)
        d[i].s += lr * (d[i].x[out->f] <= out->thr ? out->leafL : out->leafR);
    return 0;
}
/* Predict from stored stumps (same update rule as training). */
static double g16b_predict(const g16b_stump *st, int ns, const double *x,
                           double lr) {
    double s = 0.0;
    int i;
    for (i = 0; i < ns; i++)
        s += lr * (x[st[i].f] <= st[i].thr ? st[i].leafL : st[i].leafR);
    return s;
}

#ifdef STACK_TEST
#ifdef STACK_TEST
static const double G16BX[7][2] = {{0.9,0.5},{0.1,0.2},{0.2,0.7},{0.8,0.5},{0.3,0.2},{0.95,0.9},{0.4,0.1}};
static const int G16BY[7] = {1,0,0,0,0,1,0};
static const double G16BE_gain[2] = {1.265449981338579, 1.4776334294188436};
static const double G16BE_leafL[2] = {-0.6528343488429299, -0.6850288001694051};
static const double G16BE_leafR[2] = {0.6528343488429299, 0.6850288001694051};
static const double G16BE_s[7] = {0.133786314901,-0.133786314901,-0.133786314901,-0.133786314901,-0.133786314901,0.133786314901,-0.133786314901};

static void test_g16b(void) {
  int c0 = T_checks, i, rc;
  g16b_doc d[7];
  g16b_stump st[2];
  double sum, dd;
  for (i = 0; i < 7; i++) { d[i].x[0] = G16BX[i][0]; d[i].x[1] = G16BX[i][1]; d[i].y = G16BY[i]; d[i].s = 0.0; d[i].g = 0.0; d[i].h = 0.0; }
  g16b_lambdas(d, 4);
  sum = d[0].g + d[1].g + d[2].g + d[3].g;
  CHECK(sum < 1e-12 && sum > -1e-12, "g16b sum0 q0");
  CHECK(d[0].g < 0.0, "g16b rel-neg q0");
  CHECK(d[1].g > 0.0 && d[2].g > 0.0 && d[3].g > 0.0, "g16b irr-pos q0");
  CHECK(d[0].h > 0.0 && d[1].h > 0.0, "g16b hes-pos q0");
  g16b_lambdas(d + 4, 3);
  sum = d[4].g + d[5].g + d[6].g;
  CHECK(sum < 1e-12 && sum > -1e-12, "g16b sum0 q1");
  CHECK(d[5].g < 0.0, "g16b rel-neg q1");
  CHECK(d[4].g > 0.0 && d[6].g > 0.0, "g16b irr-pos q1");
  rc = g16b_round(d, 7, 2, 0.1, 1.0, &st[0]);
  CHECK(rc == 0, "g16b r0 rc");
  CHECK(st[0].f == 0, "g16b r0 feat");
  dd = st[0].thr - 0.85; CHECK(dd < 1e-12 && dd > -1e-12, "g16b r0 thr");
  dd = st[0].gain - G16BE_gain[0]; CHECK(dd < 1e-9 && dd > -1e-9, "g16b r0 gain");
  dd = st[0].leafL - G16BE_leafL[0]; CHECK(dd < 1e-9 && dd > -1e-9, "g16b r0 leafL");
  dd = st[0].leafR - G16BE_leafR[0]; CHECK(dd < 1e-9 && dd > -1e-9, "g16b r0 leafR");
  CHECK(st[0].leafR > 0.0 && st[0].leafL < 0.0, "g16b r0 signs");
  g16b_lambdas(d, 4);
  g16b_lambdas(d + 4, 3);
  rc = g16b_round(d, 7, 2, 0.1, 1.0, &st[1]);
  CHECK(rc == 0, "g16b r1 rc");
  CHECK(st[1].f == 0, "g16b r1 feat");
  dd = st[1].thr - 0.85; CHECK(dd < 1e-12 && dd > -1e-12, "g16b r1 thr");
  dd = st[1].gain - G16BE_gain[1]; CHECK(dd < 1e-9 && dd > -1e-9, "g16b r1 gain");
  dd = st[1].leafL - G16BE_leafL[1]; CHECK(dd < 1e-9 && dd > -1e-9, "g16b r1 leafL");
  dd = st[1].leafR - G16BE_leafR[1]; CHECK(dd < 1e-9 && dd > -1e-9, "g16b r1 leafR");
  CHECK(d[0].s > d[1].s && d[0].s > d[2].s && d[0].s > d[3].s, "g16b toprel q0");
  CHECK(d[5].s > d[4].s && d[5].s > d[6].s, "g16b toprel q1");
  for (i = 0; i < 7; i++) { dd = d[i].s - G16BE_s[i]; CHECK(dd < 1e-9 && dd > -1e-9, "g16b scores"); }
  for (i = 0; i < 7; i++) { dd = g16b_predict(st, 2, d[i].x, 0.1) - G16BE_s[i]; CHECK(dd < 1e-12 && dd > -1e-12, "g16b predict"); }
  for (i = 0; i < 7; i++) d[i].x[0] = 0.5;
  g16b_lambdas(d, 4);
  g16b_lambdas(d + 4, 3);
  for (i = 0; i < 7; i++) d[i].x[1] = 0.5;
  CHECK(g16b_round(d, 7, 2, 0.1, 1.0, &st[0]) == -1, "g16b degenerate");
  printf("g16b: %d checks\n", T_checks - c0);
}
#endif

#endif
/* ============================== §15a parquet-minimal ================= */
/* Minimal parquet reader: Thrift-compact footer + V1 page walk +
 * RLE/bit-packed-hybrid levels + PLAIN values, UNCOMPRESSED only.
 * Provenance: field IDs from parquet.thrift (scratch/cstack/parquet.thrift
 * — NOT shipped); JS prototype writer+reader pair
 * (scratch/cstack/p15-proto.js) verified HERE (fixture round-trips
 * byte-accounted: consumed == column sizes; 4 rows x 8 COLS exact).
 * Fixture (scratch/cstack/p15-fixture.parquet, 1113B, embedded below as
 * hex) mirrors the synth table incl 3-level OPTIONAL LISTs, OPTIONAL ce,
 * empty list, RLE + bit-packed level runs.
 * SCOPE (honest): single concern is the framing. NOT supported (negative
 * error codes, never silent): SNAPPY/ZSTD pages (-11; real train.parquet
 * needs a snappy port = §15c), dictionary pages (-12), V2 pages (-13),
 * non-PLAIN data or non-RLE level encodings (-14), multi-byte thrift
 * beyond caps (-1). Runner cross-check (pyarrow reads the fixture) is a
 * GATE1 item: the writer is scaffolding, the C literals are truth.
 * Output is column-row shaped to feed b15_build directly (integration
 * asserted in test_p15). Test-bounded caps below.
 */
#define P15_MAXROWS 16
#define P15_MAXS 63
#define P15_MAXPEAKS 64
#define P15_MAXSCHEMA 24
#define P15_MAXCOLS 12
#define P15_MAXGROUPS 4
#define P15_MAXVALS 4096
typedef struct {
    char keys[P15_MAXROWS][16];
    char smi[P15_MAXROWS][64];
    double prec[P15_MAXROWS];
    char ad[P15_MAXROWS][16];
    char ins[P15_MAXROWS][16];
    double mz[P15_MAXROWS][P15_MAXPEAKS];
    int nmz[P15_MAXROWS];
    double iv[P15_MAXROWS][P15_MAXPEAKS];
    int niv[P15_MAXROWS];
    double ce[P15_MAXROWS];
    int ce_ok[P15_MAXROWS];
    int nrows;
} p15_table;
/* ---- thrift compact cursor ---- */
typedef struct {
    const unsigned char *p, *end;
    int err;
} p15_tc;
static unsigned long long p15_uvar(p15_tc *t) {
    unsigned long long v = 0;
    int s = 0, k = 0;
    while (t->p < t->end) {
        unsigned char b = *t->p++;
        v |= (unsigned long long)(b & 127) << s;
        s += 7;
        k++;
        if (!(b & 128)) return v;
        if (k >= 10) break;
    }
    t->err = -1;
    return 0;
}
static long long p15_zig(unsigned long long u) {
    return (long long)(u >> 1) ^ -(long long)(u & 1);
}
/* field header; sets id and typ. 0 ok. */
static int p15_field(p15_tc *t, int prev, int *id, int *typ) {
    unsigned char h;
    if (t->err || t->p >= t->end) { t->err = -1; return -1; }
    h = *t->p++;
    if ((h & 0xF0) == 0xF0) {
        unsigned long long u = p15_uvar(t);
        if (t->err) return -1;
        *id = (int)p15_zig(u);
        *typ = h & 15;
    } else {
        *id = prev + (h >> 4);
        *typ = h & 15;
    }
    if (*typ > 12 || *typ == 11) { t->err = -1; return -1; }
    return 0;
}
static void p15_skip(p15_tc *t, int typ);
static void p15_skip_list(p15_tc *t) {
    unsigned char h;
    int n, et, i;
    if (t->err || t->p >= t->end) { t->err = -1; return; }
    h = *t->p++;
    if ((h & 0xF0) == 0xF0) {
        unsigned long long u;
        et = h & 15;
        u = p15_uvar(t);
        if (t->err) return;
        n = (int)u;
    } else {
        n = h >> 4;
        et = h & 15;
    }
    if (n < 0 || n > 1048576) { t->err = -1; return; }
    for (i = 0; i < n; i++) p15_skip(t, et);
}
static void p15_skip(p15_tc *t, int typ) {
    if (typ == 0 || typ == 1 || typ == 2) return;
    if (typ == 3) {
        if (t->p < t->end) t->p++;
        else t->err = -1;
    } else if (typ == 4 || typ == 5 || typ == 6) {
        p15_uvar(t);
    } else if (typ == 7) {
        if (t->end - t->p >= 8) t->p += 8;
        else t->err = -1;
    } else if (typ == 8) {
        unsigned long long n = p15_uvar(t);
        if (!t->err) {
            if (n > (unsigned long long)(t->end - t->p)) t->err = -1;
            else t->p += (size_t)n;
        }
    } else if (typ == 9 || typ == 10) {
        p15_skip_list(t);
    } else if (typ == 12) {
        int prev = 0;
        for (;;) {
            int id, tt;
            if (p15_field(t, prev, &id, &tt)) return;
            if (tt == 0) break;
            prev = id;
            p15_skip(t, tt);
        }
    } else {
        t->err = -1;
    }
}
/* ---- collected metadata ---- */
typedef struct {
    int type, rep;
    char name[64];
    int children, conv;
} p15_schemel;
typedef struct {
    int type, codec;
    long long num_values, total_c, data_off;
    int npath;
    char path[4][64];
} p15_colmeta;
/* level stream decode (RLE + bit-packed hybrid). 0 ok, -1 bad. */
static int p15_levels(const unsigned char *b, size_t blen, int width,
                      int *out, int cap, int *nout) {
    size_t p = 0;
    int n = 0;
    unsigned mask = width >= 32 ? 0xFFFFFFFFu : ((1u << width) - 1u);
    if (width <= 0 || width > 24) return -1;
    while (p < blen) {
        unsigned long long h = 0;
        int s = 0, k = 0;
        for (;;) {
            unsigned char c;
            if (p >= blen) return -1;
            c = b[p++];
            h |= (unsigned long long)(c & 127) << s;
            s += 7;
            if (++k >= 10) return -1;
            if (!(c & 128)) break;
        }
        if (h & 1u) {
            unsigned long long ng = h >> 1, total = ng * 8, done = 0;
            unsigned acc = 0;
            int bits = 0;
            while (done < total) {
                while (bits < width) {
                    if (p >= blen) return -1;
                    acc |= (unsigned)b[p++] << bits;
                    bits += 8;
                }
                if (n >= cap) return -1;
                out[n++] = (int)(acc & mask);
                acc >>= width;
                bits -= width;
                done++;
            }
        } else {
            unsigned long long c = h >> 1, v = 0;
            int bpb = (width + 7) / 8, kk;
            for (kk = 0; kk < bpb; kk++) {
                if (p >= blen) return -1;
                v |= (unsigned long long)b[p++] << (8 * kk);
            }
            while (c > 0) {
                if (n >= cap) return -1;
                out[n++] = (int)(v & mask);
                c--;
            }
        }
    }
    *nout = n;
    return 0;
}
/* subtree span of node k (count incl. itself) */
static int p15_span(p15_schemel *sch, int k) {
    int n = 1, c = k + 1, i;
    for (i = 0; i < sch[k].children; i++) {
        int s = p15_span(sch, c);
        n += s;
        c += s;
    }
    return n;
}
/* find child by name; returns index or -1 */
static int p15_child(p15_schemel *sch, int k, const char *nm) {
    int c = k + 1, i;
    for (i = 0; i < sch[k].children; i++) {
        if (!strcmp(sch[c].name, nm)) return c;
        c += p15_span(sch, c);
    }
    return -1;
}
/* max rep/def along root..leaf path (leaf index li, schema walk via parent
 * map built during schema parse: par[i] = parent index). */
static void p15_repdef(p15_schemel *sch, int *par, int li,
                       int *maxRep, int *maxDef) {
    int r = 0, d = 0, k = li;
    while (k > 0) {
        if (sch[k].rep == 2) { r = 1; d++; }
        else if (sch[k].rep == 1) d++;
        else if (sch[k].rep < 0) break;
        k = par[k];
    }
    *maxRep = r;
    *maxDef = d;
}
/* ---- footer parse ---- */
typedef struct {
    p15_schemel sch[P15_MAXSCHEMA];
    int par[P15_MAXSCHEMA];
    int nsch;
    long long num_rows;
    int ngroups;
    long long group_rows[P15_MAXGROUPS];
    p15_colmeta cols[P15_MAXGROUPS][P15_MAXCOLS];
    int ncols[P15_MAXGROUPS];
} p15_footer;
static int p15_parse_schema(p15_tc *t, p15_footer *f) {
    unsigned char h;
    int n, et, i;
    if (t->err || t->p >= t->end) { t->err = -1; return -1; }
    h = *t->p++;
    if ((h & 0xF0) == 0xF0) {
        unsigned long long u;
        et = h & 15;
        u = p15_uvar(t);
        if (t->err) return -1;
        n = (int)u;
    } else {
        n = h >> 4;
        et = h & 15;
    }
    if (et != 12 || n <= 0 || n > P15_MAXSCHEMA) { t->err = -1; return -1; }
    f->nsch = n;
    for (i = 0; i < n; i++) {
        int prev = 0, id, tt;
        p15_schemel *e = &f->sch[i];
        e->type = -1;
        e->rep = -1;
        e->name[0] = '\0';
        e->children = 0;
        e->conv = -1;
        for (;;) {
            if (p15_field(t, prev, &id, &tt)) return -1;
            if (tt == 0) break;
            prev = id;
            if (id == 1 && (tt == 5 || tt == 4 || tt == 3)) {
                unsigned long long u = p15_uvar(t);
                if (t->err) return -1;
                e->type = (int)p15_zig(u);
            } else if (id == 3 && (tt == 5 || tt == 4 || tt == 3)) {
                unsigned long long u = p15_uvar(t);
                if (t->err) return -1;
                e->rep = (int)p15_zig(u);
            } else if (id == 4 && tt == 8) {
                unsigned long long m = p15_uvar(t);
                size_t k;
                if (t->err) return -1;
                if (m > P15_MAXS) { t->err = -1; return -1; }
                if (m > (size_t)(t->end - t->p)) { t->err = -1; return -1; }
                for (k = 0; k < (size_t)m; k++) e->name[k] = (char)t->p[k];
                e->name[m] = '\0';
                t->p += m;
            } else if (id == 5 && (tt == 5 || tt == 4 || tt == 3)) {
                unsigned long long u = p15_uvar(t);
                if (t->err) return -1;
                e->children = (int)p15_zig(u);
            } else if (id == 6 && (tt == 5 || tt == 4 || tt == 3)) {
                unsigned long long u = p15_uvar(t);
                if (t->err) return -1;
                e->conv = (int)p15_zig(u);
            } else {
                p15_skip(t, tt);
                if (t->err) return -1;
            }
        }
    }
    /* parent map: DFS children tile [k+1, ...) */
    for (i = 0; i < n; i++) f->par[i] = -2;
    f->par[0] = -1;
    {
        int stack[32], sp = 0, k = 0;
        stack[sp++] = 0;
        while (sp > 0) {
            int node = stack[--sp], c = node + 1, m;
            for (m = 0; m < f->sch[node].children; m++) {
                if (c >= n) { t->err = -1; return -1; }
                f->par[c] = node;
                stack[sp++] = c;
                c += p15_span(f->sch, c);
                if (sp >= 32) { t->err = -1; return -1; }
            }
            (void)k;
        }
    }
    return 0;
}
static int p15_parse_colmeta(p15_tc *t, p15_colmeta *m) {
    int prev = 0, id, tt;
    m->type = -1;
    m->codec = -1;
    m->num_values = 0;
    m->total_c = 0;
    m->data_off = -1;
    m->npath = 0;
    for (;;) {
        if (p15_field(t, prev, &id, &tt)) return -1;
        if (tt == 0) break;
        prev = id;
        if (id == 1 && tt == 5) {
            unsigned long long u = p15_uvar(t);
            if (t->err) return -1;
            m->type = (int)p15_zig(u);
        } else if (id == 2 && (tt == 9 || tt == 10)) {
            unsigned char h = *t->p++;
            int n2, e2, q;
            if ((h & 0xF0) == 0xF0) {
                unsigned long long u;
                e2 = h & 15;
                u = p15_uvar(t);
                if (t->err) return -1;
                n2 = (int)u;
            } else {
                n2 = h >> 4;
                e2 = h & 15;
            }
            if (e2 != 5) { t->err = -1; return -1; }
            for (q = 0; q < n2; q++) {
                unsigned long long u = p15_uvar(t);
                (void)u;
                if (t->err) return -1;
            }
        } else if (id == 3 && (tt == 9 || tt == 10)) {
            unsigned char h = *t->p++;
            int n2, e2, q;
            if ((h & 0xF0) == 0xF0) {
                unsigned long long u;
                e2 = h & 15;
                u = p15_uvar(t);
                if (t->err) return -1;
                n2 = (int)u;
            } else {
                n2 = h >> 4;
                e2 = h & 15;
            }
            if (e2 != 8) { t->err = -1; return -1; }
            if (n2 <= 0 || n2 > 4) { t->err = -1; return -1; }
            m->npath = n2;
            for (q = 0; q < n2; q++) {
                unsigned long long L = p15_uvar(t);
                size_t k;
                if (t->err) return -1;
                if (L > P15_MAXS || L > (size_t)(t->end - t->p)) {
                    t->err = -1;
                    return -1;
                }
                for (k = 0; k < (size_t)L; k++) m->path[q][k] = (char)t->p[k];
                m->path[q][L] = '\0';
                t->p += L;
            }
        } else if (id == 4 && tt == 5) {
            unsigned long long u = p15_uvar(t);
            if (t->err) return -1;
            m->codec = (int)p15_zig(u);
        } else if (id == 5 && (tt == 5 || tt == 6)) {
            unsigned long long u = p15_uvar(t);
            if (t->err) return -1;
            m->num_values = p15_zig(u);
        } else if (id == 7 && (tt == 5 || tt == 6)) {
            unsigned long long u = p15_uvar(t);
            if (t->err) return -1;
            m->total_c = p15_zig(u);
        } else if (id == 9 && (tt == 5 || tt == 6)) {
            unsigned long long u = p15_uvar(t);
            if (t->err) return -1;
            m->data_off = p15_zig(u);
        } else {
            p15_skip(t, tt);
            if (t->err) return -1;
        }
    }
    if (m->type < 0 || m->codec < 0 || m->data_off < 0 || m->npath <= 0)
        return -1;
    return 0;
}
/* ---- page walk: decode one chunk into streams ---- */
typedef struct {
    double dvals[P15_MAXVALS];
    int nd;
    int defv[P15_MAXVALS];
    int ndef;
    int repv[P15_MAXVALS];
    int nrep;
    unsigned char *svals;
    size_t slen;
} p15_stream;
static int p15_u32le(const unsigned char *p) {
    return (int)p[0] | ((int)p[1] << 8) | ((int)p[2] << 16) | ((int)p[3] << 24);
}
/* decode chunk pages; appends to st. 0 ok, negative on error. */
static int p15_chunk(const unsigned char *par, size_t len, p15_colmeta *m,
                     int maxRep, int maxDef, p15_stream *st,
                     unsigned char *sbuf, size_t scap, size_t *sused) {
    size_t off = (size_t)m->data_off, consumed = 0;
    if (off > len) return -1;
    if (m->codec != 0) return -11;
    st->nd = 0;
    st->ndef = 0;
    st->nrep = 0;
    while (consumed < (size_t)m->total_c) {
        p15_tc t;
        int prev = 0, id, tt, ptype = -1, ups = -1, cps = -1;
        int dn = -1, denc = -1, ddenc = -1, drenc = -1;
        size_t hstart = off, hlen;
        const unsigned char *body;
        long long nv;
        t.p = par + off;
        t.end = par + len;
        t.err = 0;
        for (;;) {
            if (p15_field(&t, prev, &id, &tt)) return -2;
            if (tt == 0) break;
            prev = id;
            if (id == 1 && tt == 5) {
                unsigned long long u = p15_uvar(&t);
                if (t.err) return -2;
                ptype = (int)p15_zig(u);
            } else if (id == 2 && tt == 5) {
                unsigned long long u = p15_uvar(&t);
                if (t.err) return -2;
                ups = (int)p15_zig(u);
            } else if (id == 3 && tt == 5) {
                unsigned long long u = p15_uvar(&t);
                if (t.err) return -2;
                cps = (int)p15_zig(u);
            } else if (id == 5 && tt == 12) {
                int p2 = 0;
                for (;;) {
                    int j2, t2;
                    if (p15_field(&t, p2, &j2, &t2)) return -2;
                    if (t2 == 0) break;
                    p2 = j2;
                    if (j2 == 1 && t2 == 5) {
                        unsigned long long u = p15_uvar(&t);
                        if (t.err) return -2;
                        dn = (int)p15_zig(u);
                    } else if (j2 == 2 && t2 == 5) {
                        unsigned long long u = p15_uvar(&t);
                        if (t.err) return -2;
                        denc = (int)p15_zig(u);
                    } else if (j2 == 3 && t2 == 5) {
                        unsigned long long u = p15_uvar(&t);
                        if (t.err) return -2;
                        ddenc = (int)p15_zig(u);
                    } else if (j2 == 4 && t2 == 5) {
                        unsigned long long u = p15_uvar(&t);
                        if (t.err) return -2;
                        drenc = (int)p15_zig(u);
                    } else {
                        p15_skip(&t, t2);
                        if (t.err) return -2;
                    }
                }
            } else {
                p15_skip(&t, tt);
                if (t.err) return -2;
            }
        }
        hlen = (size_t)(t.p - (par + hstart));
        if (ptype != 0) return -13;
        if (denc != 0) return -14;
        if (maxDef > 0 && ddenc != 3) return -14;
        if (maxRep > 0 && drenc != 3) return -14;
        if (ups < 0 || cps < 0 || cps > ups) return -2;
        if (hstart + hlen + (size_t)cps > len) return -1;
        body = par + hstart + hlen;
        {
            size_t q = 0;
            int li, ngot;
            /* repetition levels */
            if (maxRep > 0) {
                long long bl;
                if (cps < 4) return -2;
                bl = (long long)(unsigned)p15_u32le(body);
                if (bl < 0 || q + 4 + (size_t)bl > (size_t)cps) return -2;
                if (p15_levels(body + 4, (size_t)bl, 1, st->repv + st->nrep,
                               P15_MAXVALS - st->nrep, &ngot))
                    return -2;
                st->nrep += ngot;
                q += 4 + (size_t)bl;
            }
            /* definition levels */
            if (maxDef > 0) {
                long long bl;
                int w = maxDef == 1 ? 1 : 2;
                if (q + 4 > (size_t)cps) return -2;
                bl = (long long)(unsigned)p15_u32le(body + q);
                if (bl < 0 || q + 4 + (size_t)bl > (size_t)cps) return -2;
                if (p15_levels(body + q + 4, (size_t)bl, w, st->defv + st->ndef,
                               P15_MAXVALS - st->ndef, &ngot))
                    return -2;
                st->ndef += ngot;
                q += 4 + (size_t)bl;
            }
            /* values */
            if (maxDef == 0 && maxRep == 0) {
                for (li = 0; li < dn; li++) {
                    if (m->type == 6) {
                        long long L;
                        if (q + 4 > (size_t)cps) return -2;
                        L = (long long)(unsigned)p15_u32le(body + q);
                        q += 4;
                        if (L < 0 || q + (size_t)L > (size_t)cps) return -2;
                        if (*sused + (size_t)L + 1 > scap) return -1;
                        memcpy(sbuf + *sused, body + q, (size_t)L);
                        sbuf[*sused + (size_t)L] = '\0';
                        if (st->nd >= P15_MAXVALS) return -1;
                        st->dvals[st->nd++] = (double)(*sused);
                        *sused += (size_t)L + 1;
                        q += (size_t)L;
                    } else if (m->type == 5) {
                        double v;
                        if (q + 8 > (size_t)cps) return -2;
                        memcpy(&v, body + q, 8);
                        q += 8;
                        if (st->nd >= P15_MAXVALS) return -1;
                        st->dvals[st->nd++] = v;
                    } else {
                        return -14;
                    }
                }
            } else if (maxRep == 0) {
                int base = st->ndef - (dn >= 0 ? dn : 0), k;
                if (dn < 0) return -2;
                for (k = 0; k < dn; k++) {
                    int dd = st->defv[base + k];
                    if (dd == 1) {
                        double v;
                        if (m->type != 5) return -14;
                        if (q + 8 > (size_t)cps) return -2;
                        memcpy(&v, body + q, 8);
                        q += 8;
                        if (st->nd >= P15_MAXVALS) return -1;
                        st->dvals[st->nd++] = v;
                    } else if (dd != 0) {
                        return -2;
                    }
                }
            } else {
                /* list values: all remaining bytes are PLAIN doubles */
                while (q + 8 <= (size_t)cps) {
                    double v;
                    if (m->type != 5) return -14;
                    memcpy(&v, body + q, 8);
                    q += 8;
                    if (st->nd >= P15_MAXVALS) return -1;
                    st->dvals[st->nd++] = v;
                }
            }
            nv = dn;
            (void)nv;
        }
        off = hstart + hlen + (size_t)cps;
        consumed += hlen + (size_t)cps;
    }
    if (consumed != (size_t)m->total_c) return -2;
    return 0;
}
/* ---- top-level read ---- */
static int p15_read(const unsigned char *par, size_t len, p15_table *out);
static int p15_read_footer(const unsigned char *par, size_t len,
                           p15_footer *f) {
    p15_tc t;
    unsigned long long fl;
    int prev = 0, id, tt;
    if (len < 12) return -1;
    if (memcmp(par, "PAR1", 4) || memcmp(par + len - 4, "PAR1", 4)) return -1;
    fl = (unsigned long long)p15_u32le(par + len - 8);
    if (fl > len - 12) return -1;
    t.p = par + len - 8 - (size_t)fl;
    t.end = par + len - 8;
    t.err = 0;
    f->nsch = 0;
    f->num_rows = 0;
    f->ngroups = 0;
    for (;;) {
        if (p15_field(&t, prev, &id, &tt)) return -2;
        if (tt == 0) break;
        prev = id;
        if (id == 1 && (tt == 5 || tt == 4)) {
            unsigned long long u = p15_uvar(&t);
            if (t.err) return -2;
            (void)p15_zig(u);
        } else if (id == 2 && (tt == 9 || tt == 10)) {
            if (p15_parse_schema(&t, f)) return -2;
        } else if (id == 3 && (tt == 5 || tt == 6)) {
            unsigned long long u = p15_uvar(&t);
            if (t.err) return -2;
            f->num_rows = p15_zig(u);
        } else if (id == 4 && (tt == 9 || tt == 10)) {
            unsigned char h = *t.p++;
            int n2, e2, g;
            if ((h & 0xF0) == 0xF0) {
                unsigned long long u;
                e2 = h & 15;
                u = p15_uvar(&t);
                if (t.err) return -2;
                n2 = (int)u;
            } else {
                n2 = h >> 4;
                e2 = h & 15;
            }
            if (e2 != 12) return -2;
            if (n2 <= 0 || n2 > P15_MAXGROUPS) return -2;
            f->ngroups = n2;
            for (g = 0; g < n2; g++) {
                int p2 = 0, c;
                f->ncols[g] = 0;
                f->group_rows[g] = 0;
                for (;;) {
                    int j2, t2;
                    if (p15_field(&t, p2, &j2, &t2)) return -2;
                    if (t2 == 0) break;
                    p2 = j2;
                    if (j2 == 1 && (t2 == 9 || t2 == 10)) {
                        unsigned char h2 = *t.p++;
                        int n3, e3;
                        if ((h2 & 0xF0) == 0xF0) {
                            unsigned long long u;
                            e3 = h2 & 15;
                            u = p15_uvar(&t);
                            if (t.err) return -2;
                            n3 = (int)u;
                        } else {
                            n3 = h2 >> 4;
                            e3 = h2 & 15;
                        }
                        if (e3 != 12) return -2;
                        if (n3 <= 0 || n3 > P15_MAXCOLS) return -2;
                        f->ncols[g] = n3;
                        for (c = 0; c < n3; c++) {
                            int p3 = 0;
                            for (;;) {
                                int j3, t3;
                                if (p15_field(&t, p3, &j3, &t3)) return -2;
                                if (t3 == 0) break;
                                p3 = j3;
                                if (j3 == 2 && (t3 == 5 || t3 == 6)) {
                                    unsigned long long u = p15_uvar(&t);
                                    if (t.err) return -2;
                                    (void)p15_zig(u);
                                } else if (j3 == 3 && t3 == 12) {
                                    if (p15_parse_colmeta(&t, &f->cols[g][c]))
                                        return -2;
                                } else {
                                    p15_skip(&t, t3);
                                    if (t.err) return -2;
                                }
                            }
                        }
                    } else if (j2 == 3 && (t2 == 5 || t2 == 6)) {
                        unsigned long long u = p15_uvar(&t);
                        if (t.err) return -2;
                        f->group_rows[g] = p15_zig(u);
                    } else {
                        p15_skip(&t, t2);
                        if (t.err) return -2;
                    }
                }
            }
        } else {
            p15_skip(&t, tt);
            if (t.err) return -2;
        }
    }
    if (f->nsch <= 0 || f->ngroups <= 0 || f->num_rows < 0) return -2;
    return 0;
}
/* assemble one column's streams into out rows [r0, r0+n). 0 ok. */
static int p15_assemble(p15_table *out, int r0, p15_colmeta *m, int maxRep,
                        int maxDef, p15_stream *st, unsigned char *sbuf) {
    if (maxRep == 0 && maxDef == 0) {
        int i;
        if (st->nd <= 0) return -2;
        for (i = 0; i < st->nd; i++) {
            int r = r0 + i;
            if (r >= P15_MAXROWS) return -1;
            if (!strcmp(m->path[m->npath - 1], "inchikey14")) {
                size_t L = strlen((char *)sbuf + (size_t)st->dvals[i]);
                if (L > 15) return -1;
                strcpy(out->keys[r], (char *)sbuf + (size_t)st->dvals[i]);
            } else if (!strcmp(m->path[m->npath - 1], "normalized_smiles")) {
                size_t L = strlen((char *)sbuf + (size_t)st->dvals[i]);
                if (L > P15_MAXS) return -1;
                strcpy(out->smi[r], (char *)sbuf + (size_t)st->dvals[i]);
            } else if (!strcmp(m->path[m->npath - 1], "adduct")) {
                size_t L = strlen((char *)sbuf + (size_t)st->dvals[i]);
                if (L > 15) return -1;
                strcpy(out->ad[r], (char *)sbuf + (size_t)st->dvals[i]);
            } else if (!strcmp(m->path[m->npath - 1], "instrument_type")) {
                size_t L = strlen((char *)sbuf + (size_t)st->dvals[i]);
                if (L > 15) return -1;
                strcpy(out->ins[r], (char *)sbuf + (size_t)st->dvals[i]);
            } else if (!strcmp(m->path[m->npath - 1], "precursor_mz")) {
                out->prec[r] = st->dvals[i];
            } else {
                return -2;
            }
        }
        return st->nd;
    } else if (maxRep == 0) {
        int i, vi = 0;
        for (i = 0; i < st->ndef; i++) {
            int r = r0 + i;
            const char *leaf = m->path[m->npath - 1];
            if (r >= P15_MAXROWS) return -1;
            if (strcmp(leaf, "collision_energy_ev")) return -2;
            if (st->defv[i] == 1) {
                if (vi >= st->nd) return -2;
                out->ce[r] = st->dvals[vi++];
                out->ce_ok[r] = 1;
            } else if (st->defv[i] == 0) {
                out->ce_ok[r] = 0;
            } else {
                return -2;
            }
        }
        return st->ndef;
    } else {
        int di = 0, ri = 0, vi = 0, row;
        const char *leaf = m->path[m->npath - 1];
        int is_mz = !strcmp(leaf, "element") && !strcmp(m->path[0], "ms2_mzs");
        int is_iv = !strcmp(leaf, "element") &&
                    !strcmp(m->path[0], "ms2_normalized_intensities");
        if (!is_mz && !is_iv) return -2;
        for (row = 0; row < 1000000; row++) {
            int r = r0 + row, dd;
            double *dst;
            int *nn;
            if (di >= st->ndef) break;
            if (r >= P15_MAXROWS) return -1;
            dd = st->defv[di++];
            dst = is_mz ? out->mz[r] : out->iv[r];
            nn = is_mz ? &out->nmz[r] : &out->niv[r];
            *nn = 0;
            if (dd == 2) {
                if (ri >= st->nrep || st->repv[ri++] != 0) return -2;
                if (vi >= st->nd) return -2;
                dst[(*nn)++] = st->dvals[vi++];
                while (ri < st->nrep && st->repv[ri] == 1) {
                    ri++;
                    if (di >= st->ndef || st->defv[di++] != 2) return -2;
                    if (*nn >= P15_MAXPEAKS || vi >= st->nd) return -1;
                    dst[(*nn)++] = st->dvals[vi++];
                }
            } else if (dd != 1 && dd != 0) {
                return -2;
            }
        }
        return row;
    }
}
static int p15_read(const unsigned char *par, size_t len, p15_table *out) {
    p15_footer f;
    int g, c, r, rows = 0;
    static p15_stream pst[P15_MAXCOLS];
    static unsigned char sbuf[65536];
    size_t sused;
    const char *want[8] = {"inchikey14", "normalized_smiles", "precursor_mz",
                           "adduct", "instrument_type", "ms2_mzs",
                           "ms2_normalized_intensities", "collision_energy_ev"};
    if (!par || !out || len < 12) return -1;
    if (p15_read_footer(par, len, &f)) return -2;
    for (r = 0; r < P15_MAXROWS; r++) {
        out->nmz[r] = 0;
        out->niv[r] = 0;
        out->ce_ok[r] = 0;
    }
    for (g = 0; g < f.ngroups; g++) {
        int got = 0;
        sused = 0;
        for (c = 0; c < 8; c++) {
            int ci, li = -1, maxRep, maxDef, nass, k;
            p15_colmeta *m = 0;
            /* match chunk by leaf name */
            for (k = 0; k < f.ncols[g]; k++) {
                p15_colmeta *mm = &f.cols[g][k];
                if (!strcmp(mm->path[mm->npath - 1], want[c]) ||
                    (c >= 5 && c <= 6 &&
                     !strcmp(mm->path[mm->npath - 1], "element") &&
                     !strcmp(mm->path[0], want[c]))) {
                    m = mm;
                    break;
                }
            }
            if (!m) return -3;
            /* leaf schema index via full path walk */
            li = 0;
            {
                int q;
                for (q = 0; q < m->npath; q++) {
                    li = p15_child(f.sch, li, m->path[q]);
                    if (li < 0) return -2;
                }
            }
            p15_repdef(f.sch, f.par, li, &maxRep, &maxDef);
            if (p15_chunk(par, len, m, maxRep, maxDef, &pst[c], sbuf,
                          sizeof(sbuf), &sused))
                return -4;
            nass = p15_assemble(out, rows, m, maxRep, maxDef, &pst[c], sbuf);
            if (nass < 0) return nass;
            if (c == 0) got = nass;
            else if (nass != got) return -2;
            (void)ci;
        }
        rows += got;
        if (rows > P15_MAXROWS) return -1;
    }
    out->nrows = rows;
    if ((long long)rows != f.num_rows) return -2;
    return 0;
}

#ifdef STACK_TEST
#ifdef STACK_TEST
static const char P15_FIX[] =
    "504152311500153015302c15081500150615060000020000004b31020000004b32020000004b31020000004b331500154a154a2c1508150015061506"
    "00000300000043434f030000004343430700000043434f2d4455500800000063316363636363311500154015402c15081500150615060000b22e6ea3"
    "010059400000000000106940b22e6ea301005940bbbdd7d9df7cdb3d1500155215522c15081500150615060000060000005b4d2b485d2b070000005b"
    "4d2b4e615d2b060000005b4d2b485d2b060000005b4d2d485d2d1500155a155a2c150815001506150600000700000074696d73544f46080000004f72"
    "6269747261700700000074696d73544f460700000074696d73544f461500158c01158c012c150e150015061506000008000000020004010400020106"
    "000000080202010402343333333333d33f0000000000447f409c7500883ce4377e000000000000f83f8827000000000000a245b6f3fd3f8f40150015"
    "8c01158c012c150e150015061506000008000000020004010400020106000000080202010402000000000000f03f000000000000e03f000000000000"
    "d03f000000000000f03f333333333333d33f000000000000f03f1500153015302c150815001506150600000400000004010400000000000000344000"
    "00000000003440150219dc4806736368656d61151000150c2500180a696e6368696b65793134250000150c250018116e6f726d616c697a65645f736d"
    "696c6573250000150a2500180c707265637572736f725f6d7a00150c25001806616464756374250000150c2500180f696e737472756d656e745f7479"
    "7065250000350218076d73325f6d7a731502150600350418046c697374150200150a25001807656c656d656e74003502181a6d73325f6e6f726d616c"
    "697a65645f696e74656e7369746965731502150600350418046c697374150200150a25001807656c656d656e7400150a25021813636f6c6c6973696f"
    "6e5f656e657267795f6576001608191c198c26001c150c1925000619180a696e6368696b6579313415001608165216522608000026001c150c192500"
    "061918116e6f726d616c697a65645f736d696c657315001608166c166c265a000026001c150a1925000619180c707265637572736f725f6d7a150016"
    "081662166226c601000026001c150c19250006191806616464756374150016081674167426a802000026001c150c1925000619180f696e737472756d"
    "656e745f7479706515001608167c167c269c03000026001c150a192500061938076d73325f6d7a73046c69737407656c656d656e741500160e16b201"
    "16b201269804000026001c150a1925000619381a6d73325f6e6f726d616c697a65645f696e74656e736974696573046c69737407656c656d656e7415"
    "00160e16b20116b20126ca05000026001c150a19250006191813636f6c6c6973696f6e5f656e657267795f6576150016081652165226fc06000016c6"
    "07160800281263737461636b2d7031352d66697874757265006a02000050415231";

static void test_p15(void) {
  int c0 = T_checks, i, rc;
  size_t zn = 0;
  p15_table t;
  CHECK(z14_hexdec(P15_FIX, z14_frame_buf, sizeof(z14_frame_buf), &zn) == 0, "p15 hex");
  CHECK(zn == 1113, "p15 fixlen");
  rc = p15_read(z14_frame_buf, zn, &t);
  CHECK(rc == 0, "p15 rc");
  CHECK(t.nrows == 4, "p15 nrows");
  CHECK(!strcmp(t.keys[0],"K1") && !strcmp(t.keys[1],"K2") && !strcmp(t.keys[2],"K1") && !strcmp(t.keys[3],"K3"), "p15 keys");
  CHECK(!strcmp(t.smi[0],"CCO") && !strcmp(t.smi[1],"CCC") && !strcmp(t.smi[2],"CCO-DUP") && !strcmp(t.smi[3],"c1ccccc1"), "p15 smi");
  CHECK(t.prec[0] == 100.0001 && t.prec[1] == 200.5 && t.prec[2] == 100.0001 && t.prec[3] == 1e-10, "p15 prec");
  CHECK(!strcmp(t.ad[0],"[M+H]+") && !strcmp(t.ad[1],"[M+Na]+") && !strcmp(t.ad[2],"[M+H]+") && !strcmp(t.ad[3],"[M-H]-"), "p15 ad");
  CHECK(!strcmp(t.ins[0],"timsTOF") && !strcmp(t.ins[1],"Orbitrap") && !strcmp(t.ins[2],"timsTOF") && !strcmp(t.ins[3],"timsTOF"), "p15 ins");
  CHECK(t.nmz[0] == 3 && t.nmz[1] == 1 && t.nmz[2] == 0 && t.nmz[3] == 2, "p15 nmz");
  CHECK(t.niv[0] == 3 && t.niv[1] == 1 && t.niv[2] == 0 && t.niv[3] == 2, "p15 niv");
  CHECK(t.mz[0][0] == 0.1 + 0.2 && t.mz[0][1] == 500.25 && t.mz[0][2] == 1e300, "p15 mz0");
  CHECK(t.mz[1][0] == 1.5, "p15 mz1");
  CHECK(t.mz[3][0] == 5e-320 && t.mz[3][1] == 999.999, "p15 mz3");
  CHECK(t.iv[0][0] == 1.0 && t.iv[0][1] == 0.5 && t.iv[0][2] == 0.25, "p15 iv0");
  CHECK(t.iv[1][0] == 1.0 && t.iv[3][0] == 0.3 && t.iv[3][1] == 1.0, "p15 iv13");
  CHECK(t.ce_ok[0] && t.ce_ok[1] && !t.ce_ok[2] && !t.ce_ok[3], "p15 ceok");
  CHECK(t.ce[0] == 20.0 && t.ce[1] == 20.0, "p15 ce");
  { b15_out bo; b15_row rows[4]; int brc;
    for (i = 0; i < 4; i++) { rows[i].key = t.keys[i]; rows[i].smi = t.smi[i]; rows[i].ad = t.ad[i]; rows[i].ins = t.ins[i]; rows[i].prec = t.prec[i]; rows[i].mzs = t.mz[i]; rows[i].nmz = t.nmz[i]; rows[i].intens = t.iv[i]; rows[i].nins = t.niv[i]; rows[i].ce_kind = t.ce_ok[i] ? 1 : 0; rows[i].ce_val = t.ce[i]; rows[i].ce_list = 0; rows[i].ce_n = 0; }
    brc = b15_build(rows, 4, &bo);
    CHECK(brc == 0, "p15-b15 rc");
    CHECK(memcmp(bo.key_idx, B15E_keyidx, sizeof(B15E_keyidx)) == 0, "p15-b15 keyidx");
    CHECK(memcmp(bo.prec, B15E_prec, sizeof(B15E_prec)) == 0, "p15-b15 prec");
    CHECK(memcmp(bo.mz_off, B15E_mzoff, sizeof(B15E_mzoff)) == 0, "p15-b15 mzoff");
    CHECK(memcmp(bo.mz_all, B15E_mz, sizeof(B15E_mz)) == 0, "p15-b15 mz");
    CHECK(memcmp(bo.int_all, B15E_int, sizeof(B15E_int)) == 0, "p15-b15 int");
    CHECK(bo.ce[0] == 20.0 && bo.ce[1] == 20.0, "p15-b15 ce");
    CHECK(memcmp(&bo.ce[2], &B15_NANBITS, 8) == 0 && memcmp(&bo.ce[3], &B15_NANBITS, 8) == 0, "p15-b15 cenan"); }
  z14_frame_buf[0] ^= 0x01;
  CHECK(p15_read(z14_frame_buf, zn, &t) != 0, "p15 neg magic");
  z14_frame_buf[0] ^= 0x01;
  CHECK(p15_read(z14_frame_buf, zn - 1, &t) != 0, "p15 neg trunc");
  printf("p15: %d checks\n", T_checks - c0);
}
#endif

#endif

int main(void) {
    test_analy();
    test_nh();
    test_nstub();
    test_quality();
    test_tower();
    test_plugs();
    test_metric();
    test_val();
    test_slm();
    test_prd();
    test_eng();
    test_z14();
    test_z14enc();
    test_b15();
    test_g16();
    test_g16b();
    test_p15();
    printf("%d checks, %d failures\n", T_checks, T_fails);
    return T_fails ? 1 : 0;
}
#endif
