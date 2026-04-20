# Product Changes & Deployment History

## Q1 2024

### 2024-01-15 — Email nurture redesign (v2)
- New 5-step onboarding email sequence for trial users
- Early results: +8% trial-to-standard conversion after 30 days
- No performance impact

### 2024-02-20 — Payment provider migration
- Migrated from Stripe v2 to Stripe v3 API
- Zero downtime, no conversion impact observed
- Mobile payment flow slightly improved

## Q2 2024

### 2024-03-05 — Product recommendation engine (v1)
- Added ML-based product recommendations on product pages
- Loaded via async JS — no blocking impact
- +12% AOV for standard segment within 2 weeks

### 2024-04-18 — Checkout page redesign (v1) — MAJOR
- Full redesign of checkout flow: 5 steps → 3 steps
- New payment UI with saved card support
- **Known issue**: JavaScript bundle size increased from 180kb to 340kb
- Required rollout: staged (10% → 50% → 100% over 2 weeks)
- Conversion rate improved by +9% in A/B test (desktop)
- Mobile: inconclusive in A/B test — continued monitoring required

### 2024-05-10 — CDN configuration update
- Pushed new CDN caching rules for static assets
- Incorrectly excluded checkout page assets from caching
- **Root cause of subsequent performance issues** — discovered post-incident
- Fix: 2024-05-15 hotfix restored caching rules

## Q3 2024

### 2024-07-01 — Checkout redesign (v2) — incremental
- Added express checkout button (Apple Pay / Google Pay)
- JS bundle increased slightly: 340kb → 365kb
- Mobile conversion improved by +5%

### 2024-08-01 — Performance regression incident (ONGOING AS OF ANALYSIS DATE)
- **Reported**: Multiple users reporting slow checkout pages
- **Symptoms**: P95 page load time spiked from ~1,200ms to ~4,500ms
- **Suspected cause**: New third-party analytics script injected via tag manager
  without performance review
- **Impact**: Estimated 65% conversion rate drop for affected sessions
- **Status**: Engineering investigating — tag manager change being rolled back
- **Timeline**: Regression started approximately 2024-08-01, still active

### 2024-08-10 — A/B test: new product images (high-res)
- Test paused pending performance issue resolution
- High-res images may compound performance regression

## Lessons Learned
1. All third-party script additions must go through performance review gate
2. CDN cache exclusions must be explicitly tested in staging
3. Mobile performance monitoring needs dedicated alerting (different from desktop)
4. JavaScript bundle size growth needs automated regression testing in CI/CD
