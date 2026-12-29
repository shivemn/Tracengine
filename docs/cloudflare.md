# Run Tracengine behind Cloudflare

Use one always-on Docker host with persistent disk, a domain managed by Cloudflare and a remotely managed Cloudflare Tunnel. An existing PC with Docker Desktop works for testing while it stays awake. For uptime, use a small Linux VM and monitor it. Start with two CPU cores and 4 GB RAM as a trial size, then measure memory and CPU under load. Domain, compute, storage, backups and payment processing can cost money.

The tunnel carries public requests to the gateway. FastAPI serves the static Next.js export and the same-origin API. CPU inference, Tesseract and PDF parsing run in a second container on a private network. Only the gateway has account storage and Razorpay credentials. Uploading the static export alone to Pages leaves the API and detectors offline.

## 1. Prepare the host

Install Git, Docker Engine with Compose v2 or Docker Desktop in Linux container mode. Use a trusted host. Check out main and copy the settings template once.

```sh
git clone https://github.com/shivemn/Tracengine.git
cd Tracengine
cp .env.example .env
```

In an existing checkout, use `git pull --ff-only`. On Windows, `Copy-Item .env.example .env` creates the settings file. Keep existing settings on upgrades. Restrict file permissions to the operator, for example with `chmod 600 .env` on Linux. Never commit .env, paste secrets into issues or publish expanded Compose output.

## 2. Configure the tunnel

In [Cloudflare](https://dash.cloudflare.com/) go to **Networking → Tunnels** and create a cloudflared tunnel. Choose Docker and copy only the token from the install command. The supplied Compose profile runs the connector. Do not run a second installer.

Choose one hostname and edit the following entries in .env. Replace both example domains. Omit the trailing slash in SITE_URL.

```dotenv
SITE_URL=https://app.example.com
PUBLIC_HOST=app.example.com
PUBLIC_MODE=1
TUNNEL_TOKEN=replace_with_your_tunnel_token
```

SITE_URL supplies the canonical, sitemap and structured data origin at build time. PUBLIC_HOST is the allowed request host. PUBLIC_MODE enables secure cookies, HTTPS origin checks and scan throttling using the edge IP. Trust that header only when public traffic must pass through the tunnel. Keep port 8000 bound to loopback. Do not forward it on the router or expose the scanner.

```sh
docker compose config --quiet
docker compose build tracengine
docker compose --profile tunnel up -d --wait
docker compose --profile tunnel ps
```

The gateway and scanner share the same local image. The scanner starts first. After the connector is healthy, open the tunnel and add a **Published application** route. Set the public hostname to `app.example.com`, leave the path empty, choose HTTP and enter `tracengine:8000` as the service. Keep the incoming public Host header. Inside the connector, localhost means the connector itself. The origin service runs at `http://tracengine:8000` on the Compose network.

Follow [Cloudflare's tunnel instructions](https://developers.cloudflare.com/tunnel/get-started/) if the dashboard labels change. Enable HTTPS redirects at the edge. Bypass caching for `/api/*` and avoid any rule that caches account responses or cookies. Keep request bodies, cookies and tokens out of diagnostics. Apply rate controls to expensive endpoints. If using Access or browser challenges during testing, ensure valid payment notifications can reach the signed webhook endpoint.

## 3. Verify before inviting users

- Check `https://app.example.com/api/health`, `/robots.txt`, `/sitemap.xml` and `/ai-image-detector/`. Confirm the public domain appears on all ten sitemap entries. Submit the sitemap to the search consoles you use.
- Run **Try an example**, then test a real upload, a comparison and an OCR document over HTTPS. Check the edge preserves Content-Length and the original Host. A 413 can indicate a missing length, chunked request or oversize file.
- Create a test account, save its recovery key, opt into saving a scan, restart the stack, then sign in and export the summary. Confirm a different account cannot see it. Test recovery and deletion. Users who lose both password and recovery key cannot reset their password.
- Check [release gates](engineering.md#release-checks), backup recovery and peak load. Keep research previews disabled for a paid launch. V6.1 uses noncommercial research data. Review model, dataset and dependency rights for all enabled features before monetizing. Do not promise an AI percentage or guaranteed search inclusion.

## 4. Optional subscriptions

Leave Razorpay settings empty for a free launch. A free account stores 10 summaries and Pro stores 500. These are storage limits. Scanning remains available when the limit is reached. On downgrade, existing summaries can be read, exported or removed. New saves resume below the current limit.

1. Start with an isolated test database and Razorpay **Test Mode**. Create a recurring monthly INR plan with interval 1. The suggested default is ₹199 per month for up to 12 payments. Set TRACENGINE_PRO_PAISE to match the amount in paise. The gateway checks the plan before checkout.
2. Set RAZORPAY_KEY_ID, RAZORPAY_KEY_SECRET and RAZORPAY_PLAN_ID for the same mode. Create a webhook at `https://app.example.com/api/billing/webhook`. Generate a separate secret and enter the same value in RAZORPAY_WEBHOOK_SECRET. Subscribe to all relevant subscription events, including authenticated, activated, charged, pending, halted, paused, resumed, cancelled and completed.
3. Run `docker compose --profile tunnel up -d --wait` to apply runtime changes. Test hosted checkout, payment failure, repeat events, status refresh and cancellation. The gateway verifies the [raw-body signature](https://razorpay.com/docs/webhooks/validate-test/) and retrieves current subscription state from Razorpay. Returning to the site alone grants no entitlement. Monitor failed deliveries and reconcile them in the provider dashboard.
4. After merchant activation and approval of pricing, support, privacy, cancellation and refund terms, use separate live credentials, plan, webhook and production volume. Keep test records separate. Changing the plan ID for existing subscribers requires a migration. Use the same Compose project name across production updates to retain the volume.

## 5. Operate and recover

Use a single gateway process. Throttling and checkout locks are process-local. The account database lives under /app/data in the account-data volume. Treat backups as private user data. Schedule encrypted off-host backups with limited retention. A simple consistent offline backup on a Linux host is shown below. Choose a fresh private backup directory each time.

```sh
umask 077
backup_dir="$HOME/tracengine-backup-$(date +%Y%m%d-%H%M%S)"
mkdir "$backup_dir"
docker compose stop tracengine
docker compose cp tracengine:/app/data/. "$backup_dir/"
docker compose start tracengine
```

Copy the entire directory including any SQLite WAL files. Verify the backup by restoring to a separate, offline Compose project with tunnel and billing disabled. Restore into an empty account-data volume with ownership 10001:10001, run SQLite integrity checks and invalidate old sessions before reopening. Reconcile deletions and payment state since backup time. Keep .env in a separate secure store. Avoid `docker compose down -v`, which removes persistent data.

For upgrades, record the current commit and back up first. Pull main, repeat the build and start commands and rerun the health and scan checks. To roll back, build the previous commit and use a compatible database snapshot. Rebuild after any SITE_URL change. Monitor the connector, disk space, scan latency, 429/5xx rates and subscription delivery failures.
