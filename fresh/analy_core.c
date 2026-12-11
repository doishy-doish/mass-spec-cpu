/* analy_core — fresh in-house analytical core, C port (FRESH-1C).
 * Dependency-free C11 (no libc math needed, no heap): formula parse,
 * monoisotopic exact mass, DBE (halogen/alkali-as-H, N/P half credit),
 * valence budget check, adduct m/z, ppm error.
 * Bit-parity target with scratch/fresh/analy_core.py and analy_core.rs:
 * same constants, same left-to-right summation order (identical IEEE-754
 * doubles), same test vectors as test_analy_core.py.
 * Python is the checked spec; Rust is the ship target (ALL-RUST LAW);
 * this C port is the universal-FFI floor (compiles anywhere, incl. targets
 * with no Rust toolchain). Lossless: no precision change anywhere.
 * Compile library only:  gcc -std=c11 -Wall -Wextra -c analy_core.c
 * Compile + run self-tests: gcc -std=c11 -Wall -Wextra -DANALY_CORE_TEST analy_core.c -o analy_test && ./analy_test
 */
#include <stdio.h>
#include <string.h>
#include <ctype.h>

#define ANALY_MAXCOMP 16

typedef struct {
    const char *sym;
    double mass;
    int val;  /* valence (bond stubs) */
    int term; /* 1 = terminal/H-like for DBE + valence budget */
} analy_el;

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

typedef struct {
    char el[ANALY_MAXCOMP][3];
    int n[ANALY_MAXCOMP];
    int len;
} analy_comp;

static const analy_el *analy_lookup(const char *sym) {
    size_t i;
    for (i = 0; i < ANALY_NEL; i++)
        if (strcmp(ANALY_EL[i].sym, sym) == 0) return &ANALY_EL[i];
    return 0;
}

static double analy_dabs(double x) { return x < 0.0 ? -x : x; }

/* 0 = ok, -1 = error (bad char, unknown element, non-positive count). */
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
        if (i < L && islower((unsigned char)f[i])) {
            sym[1] = f[i++];
            sym[2] = '\0';
        }
        if (!analy_lookup(sym)) return -1;
        while (i < L && isdigit((unsigned char)f[i])) {
            count = count * 10 + (f[i++] - '0');
            if (count > 1000000) return -1;
        }
        if (count == 0) {
            if (i > 0 && isdigit((unsigned char)f[i - 1])) return -1; /* explicit 0 */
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

/* DBE = C - H'/2 + N'/2 + 1, H' incl. halogens + Na/K, N' = N + P. */
double analy_dbe(const analy_comp *c) {
    double h = (double)(analy_count(c, "H") + analy_count(c, "F") +
                        analy_count(c, "Cl") + analy_count(c, "Br") +
                        analy_count(c, "I") + analy_count(c, "Na") +
                        analy_count(c, "K"));
    double n = (double)(analy_count(c, "N") + analy_count(c, "P"));
    return (double)analy_count(c, "C") - h / 2.0 + n / 2.0 + 1.0;
}

/* 1 = plausible neutral closed molecule, 0 = impossible. */
int analy_valence_ok(const analy_comp *c) {
    long h_like = 0, max_h = 2, stubs = 0;
    int heavy = 0, k;
    for (k = 0; k < c->len; k++) {
        const analy_el *e = analy_lookup(c->el[k]);
        stubs += (long)e->val * c->n[k];
        if (e->term) {
            h_like += c->n[k];
        } else {
            heavy = 1;
            max_h += (long)(e->val - 2) * c->n[k];
        }
    }
    if (!heavy || (stubs % 2) != 0) return 0;
    return h_like <= max_h;
}

/* ok=1 on success; ok=0 + 0.0 on unknown adduct. */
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

#ifdef ANALY_CORE_TEST
static int analy_fails = 0;
static int analy_checks = 0;
#define CHECK(cond, label) do { \
    analy_checks++; \
    if (!(cond)) { analy_fails++; printf("FAIL %s (line %d)\n", label, __LINE__); } \
} while (0)

static int parse_ok(const char *f, analy_comp *c) { return analy_parse(f, c) == 0; }

int main(void) {
    analy_comp c, d;
    int ok;
    const char *bad[] = {"c8h10", "C8H-10", "", "C8X2", "8C", "C0"};
    size_t i;

    /* 1. parse caffeine */
    CHECK(parse_ok("C8H10N4O2", &c), "parse caffeine ok");
    CHECK(c.len == 4, "caffeine 4 elements");
    CHECK(strcmp(c.el[0], "C") == 0 && c.n[0] == 8, "caffeine C8");
    CHECK(strcmp(c.el[1], "H") == 0 && c.n[1] == 10, "caffeine H10");
    CHECK(strcmp(c.el[2], "N") == 0 && c.n[2] == 4, "caffeine N4");
    CHECK(strcmp(c.el[3], "O") == 0 && c.n[3] == 2, "caffeine O2");

    /* 2. parse two-letter symbols */
    CHECK(parse_ok("C6H4Cl2", &d), "parse C6H4Cl2 ok");
    CHECK(d.len == 3 && strcmp(d.el[2], "Cl") == 0 && d.n[2] == 2, "two-letter Cl2");

    /* 3. parse rejects */
    for (i = 0; i < sizeof(bad) / sizeof(bad[0]); i++)
        CHECK(analy_parse(bad[i], &d) != 0, "reject bad formula");

    /* 4. exact mass caffeine */
    CHECK(analy_dabs(analy_exact_mass(&c) - 194.080376) < 1e-3, "caffeine mass");

    /* 5. DBE values */
    CHECK(analy_dbe(&c) == 6.0, "dbe caffeine");
    CHECK(parse_ok("C6H6", &d) && analy_dbe(&d) == 4.0, "dbe benzene");
    CHECK(parse_ok("CH4", &d) && analy_dbe(&d) == 0.0, "dbe methane");
    CHECK(parse_ok("C6H4Cl2", &d) && analy_dbe(&d) == 4.0, "dbe Cl counts as H");

    /* 6. valence budget */
    CHECK(analy_valence_ok(&c) == 1, "valence caffeine");
    CHECK(parse_ok("CH4", &d) && analy_valence_ok(&d) == 1, "valence methane");
    CHECK(parse_ok("CH5", &d) && analy_valence_ok(&d) == 0, "reject CH5");
    CHECK(parse_ok("C2H8", &d) && analy_valence_ok(&d) == 0, "reject C2H8");

    /* 7. adducts */
    CHECK(analy_dabs(analy_adduct_mz(194.080376, "[M+H]+", &ok) -
                     (194.080376 + 1.007276)) < 1e-6 && ok, "adduct M+H");
    analy_adduct_mz(194.080376, "[M+XYZ]+", &ok);
    CHECK(!ok, "reject unknown adduct");

    /* 8. ppm math */
    CHECK(analy_dabs(analy_ppm(100.001, 100.0) - 10.0) < 1e-9, "ppm math");

    printf("%d checks, %d failures\n", analy_checks, analy_fails);
    return analy_fails ? 1 : 0;
}
#endif
