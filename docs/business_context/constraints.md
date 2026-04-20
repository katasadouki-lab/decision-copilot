# Business Constraints & Operating Rules

## Financial Constraints
- **CAC ceiling**: €50 per new customer — hard limit enforced by Finance
- **Marketing budget**: Max €2,500/day across all paid channels combined
- **Google Ads cap**: €1,200/day (pre-approved)
- **Meta Ads cap**: €800/day (pre-approved)
- **Influencer budget**: Monthly allocation of €6,000 — cannot be front-loaded

## Technical Constraints
- **Page load SLA**: P95 page load time must stay below 3,000ms
  - Below 1,500ms: optimal conversion
  - 1,500–3,000ms: mild conversion impact (~10–15% drop)
  - Above 3,000ms: significant conversion impact (40–65% drop)
  - Above 5,000ms: critical — triggers incident response protocol
- **Checkout availability SLA**: 99.5% uptime required
- **Mobile performance**: Mobile accounts for 55% of sessions — mobile load time is critical

## Regulatory Constraints
- GDPR compliance: no behavioral tracking without explicit consent
- French consumer protection law: no dark patterns in checkout
- Data retention: user behavioral data max 13 months

## Operational Constraints
- Deployments: only Tuesdays and Thursdays (except P1 incidents)
- A/B test minimum duration: 14 days to reach statistical significance
- Rollback SLA: any regression must be reverted within 4 hours if P95 load > 4,000ms

## Decision Authority Matrix
| Decision Type | Can Act Unilaterally | Requires Approval |
|---|---|---|
| Pause underperforming ad campaign | Marketing Manager | — |
| Increase ad spend > 20% | — | VP Marketing |
| Feature rollback | Engineering Lead | — |
| Price change | — | CEO |
| New channel test | Marketing Manager | Finance (budget) |

## Known Technical Debt
- Checkout page: old JavaScript bundle, not yet code-split — high sensitivity to JS bloat
- Image CDN: configured but not enforced on all product pages
- Mobile: not yet on separate optimized stack — desktop changes affect mobile directly
