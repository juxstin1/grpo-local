# Shell jail for data/real-pool-v1 database/docs/research tasks: Ubuntu 24.04 + PostgreSQL 16 + sqlite3 +
# python3. Runs networkless (the gym Runner passes --network none). Postgres is NOT a long-running server:
# ops/real_pool.py wraps every shell command in pg-up / pg-down, so `psql` works inside each call while the
# data directory lives in a per-episode named volume at /var/lib/postgresql/data.
FROM ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        postgresql-16 postgresql-client-16 sqlite3 python3 ca-certificates less \
    && rm -rf /var/lib/apt/lists/*

ENV PATH=/usr/lib/postgresql/16/bin:$PATH \
    PGDATA=/var/lib/postgresql/data \
    PGHOST=/var/run/postgresql \
    PGUSER=postgres

RUN mkdir -p /var/run/postgresql /var/lib/postgresql/data \
    && chown -R postgres:postgres /var/run/postgresql /var/lib/postgresql \
    && printf '#!/bin/sh\n[ -s "$PGDATA/PG_VERSION" ] || exit 0\nrm -f "$PGDATA/postmaster.pid"\nexec runuser -u postgres -- pg_ctl -D "$PGDATA" -w -t 20 -l /tmp/pg.log -o "-c listen_addresses= -c fsync=off" start\n' > /usr/local/bin/pg-up \
    && printf '#!/bin/sh\n[ -s "$PGDATA/postmaster.pid" ] || exit 0\nexec runuser -u postgres -- pg_ctl -D "$PGDATA" -w -m fast stop\n' > /usr/local/bin/pg-down \
    && chmod 755 /usr/local/bin/pg-up /usr/local/bin/pg-down

WORKDIR /work
