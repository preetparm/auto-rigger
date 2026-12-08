# Auto-Rigger deployment (Hetzner + Cloudflare)

## 1. Server
- Ubuntu 24.04 VPS. Suggested start: 4 vCPU / 8 GB RAM (Blender + MediaPipe need memory). Add 4 GB swap.
- Firewall: allow 22, 80, 443 only.
- Install Docker: https://docs.docker.com/engine/install/ubuntu/

## 2. DNS (Cloudflare)
- Add an A record: `rig` -> your Hetzner IPv4. Set it to "DNS only" (grey cloud) for the first start.

## 3. Start
```
scp -r rigger/ user@SERVER:~/
ssh user@SERVER
cd rigger
nano Caddyfile            # put your real sub-domain
docker compose up -d --build
docker compose logs -f
```
Open https://your-subdomain. Caddy gets the HTTPS certificate by itself.

## 4. Turn Cloudflare proxy on (optional, recommended)
- Cloudflare > SSL/TLS: set mode to **Full (strict)**.
- Switch the record to "Proxied" (orange cloud).
- Cloudflare cuts requests that last more than about 100 seconds. This app avoids that: every slow step runs as a background job and the page polls for the result.
- Cloudflare limits upload size per plan (about 100 MB on Free). The app allows 80 MB.

## 5. Tuning
- `MAX_PARALLEL`: Blender runs at the same time. Others wait in a queue.
- `JOB_TTL_MIN`: uploaded files are deleted after this many minutes.
- `PER_IP_PER_HOUR`: upload limit per visitor.
- Update after code changes: `docker compose up -d --build`