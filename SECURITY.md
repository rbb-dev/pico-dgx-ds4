# Security policy

## Reporting a vulnerability

Please report security problems privately through GitHub:
[Report a vulnerability](https://github.com/rbb-dev/pico-dgx-ds4/security/advisories/new). Do not open a public issue.

Include what is affected (engine, front-end, media worker, dashboard or the deploy scripts), the commit, how to reproduce it,
and what an attacker could do with it.

## Scope

Everything in this repository: the engine, the front-end (`dsfront`: its API keys, request handling and dashboard), the media
worker and the deploy scripts. The engine's socket and the RDMA ring between the systems are meant for a trusted network;
a way to reach or misuse them from outside one is in scope.

## Supported versions

Fixes go to `main`. There are no maintained release branches.
