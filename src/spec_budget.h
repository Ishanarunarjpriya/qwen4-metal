// How many draft rows a check should cover, from what a row costs and how likely it is to be kept (the idea is
// incoai/splash's "verify rows priced by a cost line"; no code is copied).
//
// With experts streamed from the SSD a check's cost is not fixed: it depends on how many experts its rows route to
// and how many of those are cached. So it is learned as it runs: a line ms = a + b * rows fitted to recent checks.
// A draft's chance of being kept is learned too: logit(p) = slope * logit(q) + offset[depth], q being the drafter's
// own confidence, refitted every 64 checks on the last 4096 rows. A row is worth checking when the tokens it is
// expected to add pay for its time at the current rate:  P(it and every row before it kept) >= (b + draft ms) * tokens
// per ms. Every 32nd check takes every row it can, so the line keeps seeing long checks.
#pragma once

#include <stdbool.h>
#include <stdint.h>

#define SB_COST_N   128
#define SB_LABEL_N  4096
#define SB_DEPTH    24

typedef struct {
    float  cr[SB_COST_N], cm[SB_COST_N];   // recent checks: rows, ms
    int    cn, ci;
    double a, b;                           // ms = a + b * rows
    float  lq[SB_LABEL_N];                 // recent rows: the drafter's confidence, depth, kept?
    uint8_t ld[SB_LABEL_N], ly[SB_LABEL_N];
    int    ln, li;
    float  slope, off[SB_DEPTH];
    double rate;                           // tokens per ms over recent checks (drafting included)
    double draft_ms;                       // drafting time per draft
    int    checks;
} spec_budget;

void   spb_init(spec_budget * sb);
// the chance a draft of confidence q at depth d (0 = the first draft) is kept, given that those before it were
float  spb_prob(const spec_budget * sb, float q, int d);
// this check explores: every row it can, whatever the line says
bool   spb_exploring(const spec_budget * sb);
// whether a draft whose cumulative chance (with every draft before it) is p_cum is worth one more row
bool   spb_take(const spec_budget * sb, double p_cum);
// how many of n drafts (confidences q) to check: the longest prefix whose every row is worth it, or all n on an
// exploring check
int    spb_rows(spec_budget * sb, const float * q, int n);
// after a check: rows checked (the anchor included) and its time; drafts checked (confidences q, NULL when they had
// none: copy drafts) and how many were kept; tokens gained and the whole round's time (drafting included)
void   spb_check(spec_budget * sb, int rows, double check_ms, const float * q, int n_drafts, int kept,
                int tokens, double round_ms);
// the time one more draft takes to make (an MTP step); kept as a running mean
void   spb_draft_time(spec_budget * sb, double ms);
// one line on what it has learned
void   spb_print(const spec_budget * sb, const char * who);
