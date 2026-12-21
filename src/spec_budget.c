// Draft rows priced by a learned cost line (see spec_budget.h).
#include "spec_budget.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#define SB_TIE 24

void spb_init(spec_budget * sb) {
    memset(sb, 0, sizeof(*sb));
    // until checks are seen: about what an M3 Pro with a full expert cache measured (1 row ~40 ms, +~12 ms a row)
    sb->a = 28;
    sb->b = 12;
    sb->rate = 1.0 / 40;
    sb->draft_ms = 0;
    sb->slope = 1;
}

static float clampf(float x, float lo, float hi) { return x < lo ? lo : x > hi ? hi : x; }
static float logit(float q) { q = clampf(q, 1e-4f, 1 - 1e-4f); return logf(q / (1 - q)); }

float spb_prob(const spec_budget * sb, float q, int d) {
    if (d >= SB_DEPTH) d = SB_DEPTH - 1;
    return 1.0f / (1.0f + expf(-(sb->slope * logit(q) + sb->off[d])));
}

bool spb_exploring(const spec_budget * sb) { return sb->checks % 32 == 31; }

bool spb_take(const spec_budget * sb, double p_cum) { return p_cum >= (sb->b + sb->draft_ms) * sb->rate; }

int spb_rows(spec_budget * sb, const float * q, int n) {
    // exploring: alternately every row and just one, so the cost line sees both ends (when the budget settles on
    // one length, the slope could not be told from noise otherwise)
    if (spb_exploring(sb)) return (sb->checks / 32) % 2 ? 1 : n;
    double p = 1;
    for (int i = 0; i < n; ++i) {
        p *= spb_prob(sb, q[i], i);
        if (!spb_take(sb, p)) return i;
    }
    return n;
}

// least squares over the recent checks; the slope stays positive (a row never makes a check cheaper)
static void fit_cost(spec_budget * sb) {
    const int n = sb->cn;
    if (n < 8) return;
    double mr = 0, mm = 0;
    for (int i = 0; i < n; ++i) { mr += sb->cr[i]; mm += sb->cm[i]; }
    mr /= n; mm /= n;
    double sxy = 0, sxx = 0;
    for (int i = 0; i < n; ++i) { sxy += (sb->cr[i] - mr) * (sb->cm[i] - mm); sxx += (sb->cr[i] - mr) * (sb->cr[i] - mr); }
    if (sxx < 0.5 * n * 0.25) {   // nearly all checks the same length: only the level moves
        sb->a = mm - sb->b * mr;
        return;
    }
    double b = sxy / sxx;
    if (b < 0.5) b = 0.5;
    double a = mm - b * mr;
    // a pass costs something however short: a fit below that (few checks, noisy times) puts the line through
    // the mean with that floor instead, or no row would ever look worth it
    if (a < 10) { a = 10; b = mr > 0 ? (mm - a) / mr : b; if (b < 0.5) b = 0.5; }
    sb->b = b;
    sb->a = a;
}

// logistic fit of kept? on [logit(q), depth] by gradient steps from the current values
static void fit_accept(spec_budget * sb) {
    const int n = sb->ln;
    if (n < 64) return;
    for (int it = 0; it < 60; ++it) {
        double gs = 0, go[SB_DEPTH] = { 0 };
        int cnt[SB_DEPTH] = { 0 };
        for (int i = 0; i < n; ++i) {
            const int d = sb->ld[i];
            const float x = logit(sb->lq[i]);
            const float p = 1.0f / (1.0f + expf(-(sb->slope * x + sb->off[d])));
            const float e = p - (float) sb->ly[i];
            gs += e * x;
            go[d] += e;
            cnt[d]++;
        }
        sb->slope = clampf(sb->slope - (float) (0.5 * gs / n), 0.05f, 5.0f);
        // each depth's offset is pulled toward the one before it (as if it had SB_TIE more rows agreeing with it):
        // deep rows are rare, since checks seldom get that far, and a few of them must not swing it
        for (int d = 0; d < SB_DEPTH; ++d) {
            const float prior = d ? sb->off[d - 1] : 0.0f;
            const double gd = go[d] + SB_TIE * 0.25 * (sb->off[d] - prior);
            sb->off[d] = clampf(sb->off[d] - (float) (gd / (0.25 * (cnt[d] + SB_TIE))), -6.0f, 6.0f);
        }
    }
}

void spb_check(spec_budget * sb, int rows, double check_ms, const float * q, int n_drafts, int kept, int tokens, double round_ms) {
    sb->cr[sb->ci] = (float) rows;
    sb->cm[sb->ci] = (float) check_ms;
    sb->ci = (sb->ci + 1) % SB_COST_N;
    if (sb->cn < SB_COST_N) sb->cn++;
    fit_cost(sb);
    // rows a check reached: kept ones, and the first miss; past it nothing is known
    for (int i = 0; q && i < n_drafts && i <= kept; ++i) {
        sb->lq[sb->li] = q[i];
        sb->ld[sb->li] = (uint8_t) (i < SB_DEPTH ? i : SB_DEPTH - 1);
        sb->ly[sb->li] = i < kept;
        sb->li = (sb->li + 1) % SB_LABEL_N;
        if (sb->ln < SB_LABEL_N) sb->ln++;
    }
    if (round_ms > 0) {
        const double r = tokens / round_ms;
        sb->rate = sb->checks < 8 ? (sb->rate * sb->checks + r) / (sb->checks + 1) : 0.95 * sb->rate + 0.05 * r;
    }
    sb->checks++;
    if (sb->checks % 64 == 0) fit_accept(sb);
}

void spb_draft_time(spec_budget * sb, double ms) {
    sb->draft_ms = sb->draft_ms == 0 ? ms : 0.9 * sb->draft_ms + 0.1 * ms;
}

void spb_print(const spec_budget * sb, const char * who) {
    fprintf(stderr, "q4m: %s budget after %d checks: check %.1f ms + %.1f ms a row, drafting %.1f ms a draft, %.1f tok/s; "
                    "kept-chance slope %.2f, first draft at q=0.8: %.2f; a row pays from %.2f\n",
            who, sb->checks, sb->a, sb->b, sb->draft_ms, 1e3 * sb->rate, sb->slope, spb_prob(sb, 0.8f, 0),
            (sb->b + sb->draft_ms) * sb->rate);
}
