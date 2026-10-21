<!-- page 1 -->
## 🛒 **AcmeCart API Handbook** 

Version 2.4 · Owner: Platform Team 

### 🚀 **Getting started** 

All requests go to the base URL `https://api.acmecart.example/v2` . Authenticate every request with a bearer token in the `Authorization` header. Tokens are issued by the Auth Service; see the architecture diagram for how long they stay valid. 

Every `POST` request must send an `Idempotency-Key` header (a UUID) so retries never create duplicate orders. Keys are remembered for 24 hours. 

### 🏗 **Architecture** 



> **Text in image (OCR):** AcmeCart platform architecture Auth Service Web / Mobile API Gateway JWT, expires in 15 min clients rate limit: 100 req/min Orders Service Python/ FastAPI PostgreSQL 16 Redis cache primary database TTL: 5 minutes

Figure 1: High-level architecture.

<!-- page 2 -->
### 📊 **Performance** 



> **Text in image (OCR):** P95 latency by endpoint (ms), last 30 days 610 340 120 95 GET /products GET /orders/{id} POST /orders POST /payments

Figure 2: P95 latency per endpoint. 

### 🔢 **Status codes** 

|**Code**|**Meaning**|**What the client should do**|
|---|---|---|
|200|OK|Use the response body.|
|201|Created|Read the new resource ID from the`Location`header.|
|400|Bad Request|Fix the payload; the`errors`array lists invalid fields.|
|401|Unauthorized|Refresh the bearer token and retry once.|
|409|Conflict|The Idempotency-Key was reused with a different payload; do not retry.|
|429|Too Many Requests|Wait for the number of seconds in the`Retry-After`header.|
|503|Service Unavailable|Retry with exponential backoff, at most 5 attempts.|



### ✅ **Do /** ❌ **Don't** 

- ✅ Do paginate list endpoints with `?cursor=` ; the maximum page size is 200 items. 

- ✅ Do send prices in the smallest currency unit (paise / cents) as integers. 

- ❌ Don't poll order status more than once every 10 seconds — subscribe to the `order.updated` webhook instead. 

- ⚠ Webhooks are signed with HMAC-SHA256; reject any request whose signature does not match.

<!-- page 3 -->
### 📰 **Release notes** 

#### **v2.4 (June)** 

#### **v2.3 (March)** 

Added cursor-based pagination to all list endpoints and deprecated offset pagination. Offset pagination will be removed in v3.0. 

Introduced the `order.updated` webhook so clients no longer need to poll. 

Payments moved to a dedicated service, which explains the higher latency of `POST /payments` . Added partial refunds through `POST /refunds` with an `amount` field. 

🎉 The sandbox environment now resets every Sunday at 00:00 UTC.

<!-- page 4 -->
# Appendix C - Incident Response Policy 

Severity 1 (Sev-1) incidents are full outages of checkout or payments. 

A Sev-1 incident must be acknowledged within 15 minutes of the first alert. If it is not resolved within 30 minutes, the on-call lead escalates to the Head of Engineering. 

Severity 2 incidents (degraded performance) must be acknowledged within one hour. 

Every Sev-1 incident needs a written postmortem within 5 business days. Postmortems are blameless and are stored in the shared #postmortems channel.