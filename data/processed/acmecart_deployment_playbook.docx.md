# 🧭 AcmeCart Deployment Playbook

Sample test document · Fictional company · Owner: Release Engineering

## 🛠️ Prerequisites

- Access to the acme CLI version 3.2 or newer.

- A valid deployment token (run acme login once per day).

- Green CI on the main branch — all unit and integration tests passing.

## 🚦 Release process

1. Create a release tag in the form vMAJOR.MINOR.PATCH, for example v2.4.1.

1. Deploy the tag to staging and run the smoke-test suite (about 8 minutes).

1. Start a canary in production with 10% of traffic.

1. Watch the canary for 30 minutes (see the decision chart below).

1. Roll out to 100% and announce the release in #releases.

> **Text in image (OCR):** Canary decision (after 30 minutes) Canary error rate above 2% ? YES NO automatic rollback + page on-call continue to 100% rollout

Figure: canary decision.

## 🌍 Environments

| Environment | URL | Approvals needed |
|---|---|---|
| dev | https://dev.acmecart.example | 0 |
| staging | https://staging.acmecart.example | 1 (any engineer) |
| prod | https://acmecart.example | 2 (including one team lead) |

## 🚨 Status legend

🟢 Healthy · 🟡 Degraded · 🔴 Down. Page the on-call engineer if a service stays 🔴 for more than 5 minutes.

⚠️ Freeze rule: never deploy to production on Fridays after 3 PM or during the last week of December.

## 🧯 Rollback

Roll back with acme rollback --env prod --to <previous-tag>. A rollback takes about 4 minutes and needs no approval.

## 📟 Common errors

The screenshot below shows the most common deployment failure and its fix.

> **Text in image (OCR):** $ acme deploy --env prod --tag v2.4.1 Uploading build artifact... done (42 MB) ERROR ACME-4011: deployment token expired Hint: run “acme login --refresh’ and retry the deploy. $