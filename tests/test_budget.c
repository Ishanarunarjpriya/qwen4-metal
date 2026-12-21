// spec_budget on made-up checks: a known cost line and kept-chance; does it learn them, and does it pick rows that
// beat checking a fixed number?
#include "../src/spec_budget.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static double urand(void) { return (rand() + 0.5) / ((double) RAND_MAX + 1); }

// the made-up world: a check costs A + Bc * rows ms (+-10%); a draft of confidence q at depth d is kept with
// probability q^1.5 * 0.92^d; confidences are spread over (0.05, 1)
#define A 30.0
#define BC 16.0
static float true_p(float q, int d) { return powf(q, 1.5f) * powf(0.92f, (float) d); }

// tokens per ms over n rounds of up to nmax drafts; rows chosen by the budget (fixed < 0) or fixed
static double run(spec_budget * sb, int fixed, int nmax, int n, double * avg_rows) {
    double toks = 0, ms = 0, rows = 0;
    for (int it = 0; it < n; ++it) {
        float q[16];
        for (int i = 0; i < nmax; ++i) q[i] = (float) (0.05 + 0.95 * pow(urand(), 0.4));
        const int r = fixed >= 0 ? fixed : spb_rows(sb, q, nmax);
        int kept = 0;
        while (kept < r && urand() < true_p(q[kept], kept)) kept++;
        const double c = (A + BC * (r + 1)) * (0.9 + 0.2 * urand());
        if (fixed < 0) spb_check(sb, r + 1, c, q, r, kept, kept + 1, c);
        toks += kept + 1;
        ms += c;
        rows += r + 1;
    }
    *avg_rows = rows / n;
    return toks / ms;
}

int main(void) {
    srand(1);
    spec_budget sb;
    spb_init(&sb);
    double rows;
    run(&sb, -1, 7, 2000, &rows);   // learning
    int fails = 0;
    printf("learned: check %.1f ms + %.1f ms a row (true %.0f + %.0f)\n", sb.a, sb.b, A, BC);
    if (fabs(sb.b - BC) > 3 || fabs(sb.a - A) > 8) { printf("  cost line is off\n"); fails++; }
    const float qs[3] = { 0.3f, 0.6f, 0.9f };
    for (int i = 0; i < 3; ++i) {
        // depths 0 and 1 have most of the rows; deep rows are rare (checks seldom get there), so depth 5 is only shown
        for (int d = 0; d < 6; d += d < 1 ? 1 : 4) {
            const float p = spb_prob(&sb, qs[i], d), t = true_p(qs[i], d);
            printf("  kept-chance q=%.1f depth %d: %.2f (true %.2f)\n", qs[i], d, p, t);
            if (d <= 1 && fabs(p - t) > 0.12) fails++;
        }
    }
    double best_fixed = 0;
    for (int f = 0; f <= 7; ++f) {
        spec_budget dummy;
        spb_init(&dummy);
        srand(7);
        const double r = run(&dummy, f, 7, 4000, &rows);
        printf("fixed %d drafts: %.1f tok/s\n", f, 1e3 * r);
        if (r > best_fixed) best_fixed = r;
    }
    srand(7);
    const double rb = run(&sb, -1, 7, 4000, &rows);
    printf("budget: %.1f tok/s, %.2f rows a check (best fixed %.1f)\n", 1e3 * rb, rows, 1e3 * best_fixed);
    if (rb < 0.97 * best_fixed) { printf("  the budget does worse than the best fixed count\n"); fails++; }
    printf(fails ? "%d budget check(s) failed\n" : "budget checks pass\n", fails);
    return fails ? 1 : 0;
}
