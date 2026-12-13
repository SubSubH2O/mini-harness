# Java + Spring Boot Project Ideas (For Later)

Decision: Use **Python** for the AI Engineering / Agent Harness project, and save **Java + Spring Boot** for a dedicated backend project.

## Candidate Projects

1. **Ledger / Payment / Booking System** *(Core backend rigor)*
   - Focus: ACID transactions, optimistic/pessimistic locking, idempotency keys, state machines, audit logs.
   - Stack: Spring Boot, Spring Data JPA, PostgreSQL, Flyway, Testcontainers.

2. **Background Job Queue / Task Runner** *(Systems engineering)*
   - Focus: Thread pools, `SELECT FOR UPDATE SKIP LOCKED` (or Redis/RabbitMQ), exponential backoff retries, dead-letter queues, observability.

3. **Multi-Tenant SaaS Auth & API Backend** *(Security & architecture)*
   - Focus: Spring Security, JWT/OAuth2, RBAC, Redis rate limiting, clean REST APIs.

4. **Mobile App Sync Backend** *(Pairs with Android)*
   - Focus: Auth, incremental sync/pagination, S3/MinIO presigned URLs, push notifications.
