# Deploy to AWS (Step 13): EC2 + IAM + S3, region ap-south-1 (Mumbai)

```
Browser ──http──> S3 static website (React app)
   │
   └──https──> EC2 (Elastic IP, <ip-dashes>.sslip.io)
                 └─ docker compose (private network)
                      caddy :80/:443  ──>  api :8000  ──>  mcp :8765
                                              │              │
                                              ├── redis      └── postgres
                                              └── postgres ──pg_dump──> S3 backups bucket (IAM role)
```

Only Caddy is reachable from the internet. Postgres, Redis, the MCP server and the API listen
only on the private Docker network. No AWS access keys exist anywhere: you use the console, and
the EC2 machine uses its IAM role.

Console labels change sometimes; if a button has a slightly different name, look for the closest one.

## Costs (checked 2026-12-19, Mumbai, Linux on-demand)

| What | Price | When you pay |
|---|---|---|
| AWS Budget | free | |
| EC2 t3.small (2 GiB) | $0.0224/hour (~$16.35/month 24/7) | only while **running** |
| EBS gp3 disk, 20 GB | $0.0912/GB-month = ~$1.82/month | running **and stopped** |
| Public IPv4 / Elastic IP | $0.005/hour (~$3.65/month) | running **and stopped** (until released) |
| S3 (a few MB) + requests | < $0.01/month | |
| Data out to the internet | first 100 GB/month free | |
| t3 "Unlimited" CPU credits | $0.05/vCPU-hour of extra burst | **avoided**: we pick "Standard" |

Example: 2 weeks of demos, running 8 h/day ≈ 112 h x $0.0224 + 2 weeks of disk + IP ≈ $2.5 + $0.85 + $1.7 ≈ **$5**.
New accounts on the AWS **Free plan** pay this from their credits, but the budget alert still warns you.
(For comparison, t3.micro is $0.0112/hour. Measured RAM use of all 5 containers was only ~305 MB, so it
would run, but building the image on 1 GiB needs swap and is slow. We chose t3.small.)

### Why an Elastic IP
Every public IPv4 costs $0.005/hour. Without an Elastic IP the instance gets a NEW IP on every start,
so the sslip.io name, the HTTPS certificate and the frontend's API URL all change. With one, they
never change; the extra cost is only the hours the instance is stopped (~$0.12/day). Without it, see
"If you don't use an Elastic IP" at the end.

---

## Part A: AWS account (console, as root, once)

### A1. Protect the root user (free)
Top-right account menu -> **Security credentials** -> **Assign MFA device** -> Authenticator app.
You should see: the MFA device listed. Root is now only for billing/account things.

### A2. Budget alert BEFORE anything else (free)
Search bar -> **Budgets** -> **Create budget** -> "Customize (advanced)" -> **Cost budget**.
- Name `monthly-5-usd`, period Monthly, recurring, fixed amount **$5**.
- The alert should count your usage even while credits pay for it. So if advanced options show a
  "Credits" checkbox under "Charge types", **untick** it (credits are then NOT subtracted).
- Alerts: Actual 50%, Actual 80%, Actual 100%, Forecasted 100%, each to your email.
You should see: the budget in the list with status OK, and a confirmation email from AWS.

### A3. Let IAM users see billing (free)
Account menu -> **Account** -> "IAM user and role access to Billing information" -> Edit -> Activate.

### A4. Your own IAM user (free)
**IAM** -> Users -> Create user -> name e.g. `admin-you` -> "Provide user access to the AWS Management Console"
-> I want to create an IAM user -> custom password. Permissions: attach `AdministratorAccess`.
Then open the user -> Security credentials -> assign MFA. **Do not create access keys.**
Sign out of root, sign in with the IAM sign-in URL (IAM dashboard shows it). Use this user from now on.
Set the region (top right) to **Asia Pacific (Mumbai) ap-south-1**.

## Part B: S3 buckets (≈ $0)

Bucket names are global: use your own prefix, lowercase, e.g. `yourname-support-agent-frontend`.

### B1. Frontend bucket (public static website)
S3 -> Create bucket -> name `<prefix>-support-agent-frontend`, region ap-south-1.
- **Untick** "Block all public access" and tick the warning acknowledgement (this bucket is a public website).
- Create. Open it -> **Properties** -> Static website hosting -> Edit -> Enable, index document `index.html` -> Save.
- **Permissions** -> Bucket policy -> paste `deploy/s3-frontend-public-read-policy.json` with YOUR bucket name.
You should see: under Properties, a "Bucket website endpoint" like
`http://<bucket>.s3-website.ap-south-1.amazonaws.com` (403 for now: the bucket is empty).

### B2. Backups bucket (private)
Create bucket `<prefix>-support-agent-backups`, ap-south-1, **keep "Block all public access" ON**, default
encryption SSE-S3 (default). Versioning off.
Then **Management** -> Create lifecycle rule -> name `expire-old-backups`, prefix `pg/`,
"Expire current versions of objects" after **30** days.

## Part C: IAM role for the EC2 machine (free)

IAM -> Roles -> Create role -> Trusted entity **AWS service**, use case **EC2** -> Next -> (attach nothing)
-> name `support-agent-ec2` -> Create. Open the role -> Add permissions -> **Create inline policy** -> JSON ->
paste `deploy/ec2-s3-backup-policy.json` with YOUR backups bucket name -> name `s3-backups-pg-only`.
This role can only read/write `pg/*` in the backups bucket. Nothing else in your account.

## Part D: Launch the server (COSTS START HERE)

### D1. Launch the instance ($0.0224/hour while running + $1.82/month disk)
EC2 -> Launch instance:
- Name `support-agent`. AMI **Amazon Linux 2023** (64-bit x86). Type **t3.small**.
- Key pair -> Create new -> name `support-agent-key`, type **ED25519**, format **.pem**. The file downloads:
  move it to `C:\Users\<you>\.ssh\support-agent-key.pem` (OUTSIDE the project folder). In PowerShell:
  ```powershell
  $key = "$HOME\.ssh\support-agent-key.pem"
  icacls $key /inheritance:r /grant:r "$($env:USERNAME):(R)"   # only you may read it, or ssh refuses it
  ```
- Network settings -> Create security group `support-agent-sg`:
  SSH (22) from **My IP**; tick "Allow HTTPS traffic from the internet"; tick "Allow HTTP traffic from the internet".
  Nothing else. (No 5432, 6379, 8000, 8765. Ever.)
- Storage: **20 GiB gp3**.
- Advanced details: IAM instance profile **support-agent-ec2**; Metadata version **V2 only (token required)**;
  Credit specification **Standard** (no surprise "unlimited" CPU charges).
You should see: the instance "Running" with status checks "2/2 passed" after ~2 minutes.

### D2. Elastic IP ($0.005/hour, also while stopped)
EC2 -> Elastic IPs -> Allocate -> Allocate. Select it -> Actions -> Associate -> instance `support-agent`.
Your API name is that IP with dashes: `13.233.45.67` -> **`13-233-45-67.sslip.io`**.

## Part E: Set up the server (SSH from PowerShell)

```powershell
ssh -i "$HOME\.ssh\support-agent-key.pem" ec2-user@<ELASTIC-IP>
```
(Type `yes` the first time.) The rest of Part E runs ON the server.
If SSH later just hangs ("timed out"), your home IP probably changed: security group -> edit the SSH rule -> source "My IP".

### E1. Swap + Docker
```bash
# 1 GB swap: emergency RAM, so a memory spike (e.g. while building) slows down instead of crashing.
sudo dd if=/dev/zero of=/swapfile bs=1M count=1024 && sudo chmod 600 /swapfile
sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile swap swap defaults 0 0' | sudo tee -a /etc/fstab

sudo dnf install -y docker git
sudo systemctl enable --now docker        # also starts Docker after every reboot/start
sudo usermod -aG docker ec2-user          # use docker without sudo (after re-login)

# Amazon Linux's docker package has no compose/buildx plugins: install pinned versions.
sudo mkdir -p /usr/local/lib/docker/cli-plugins
sudo curl -fL https://github.com/docker/compose/releases/download/v5.8.1/docker-compose-linux-x86_64 \
  -o /usr/local/lib/docker/cli-plugins/docker-compose
sudo curl -fL https://github.com/docker/buildx/releases/download/v0.39.1/buildx-v0.39.1.linux-amd64 \
  -o /usr/local/lib/docker/cli-plugins/docker-buildx
sudo chmod +x /usr/local/lib/docker/cli-plugins/*
exit
```
SSH in again, then: `docker compose version` and `free -m` (you should see ~1.9 GB Mem + 1 GB Swap).

### E2. Code + secrets
```bash
git clone https://github.com/Uzmasaiyed/support-agent.git && cd support-agent
cp deploy/env.prod.example .env
python3 -c "import secrets; print(secrets.token_urlsafe(24))"   # run twice: Postgres password + admin key
nano .env      # fill in values (Ctrl+O Enter = save, Ctrl+X = exit)
chmod 600 .env # only ec2-user can read it
```
In `.env`: POSTGRES_PASSWORD, GOOGLE_API_KEY (ideally from a Google project WITHOUT billing), ADMIN_API_KEY,
API_DOMAIN (`<ip-dashes>.sslip.io`), BACKUP_BUCKET, CORS_ORIGINS (your bucket website endpoint, no `/` at the end).

### E3. Start
```bash
docker compose -f docker-compose.prod.yml up -d --build      # first build ~3-5 min
docker compose -f docker-compose.prod.yml ps                 # all "healthy"/"Up"
docker compose -f docker-compose.prod.yml run --rm api python -m scripts.seed_db   # once: tables + demo data
curl https://<ip-dashes>.sslip.io/health                     # {"ok":true}  (real certificate, no -k)
free -m && docker stats --no-stream
```
If `/health` fails: `docker compose -f docker-compose.prod.yml logs caddy` (certificate) or `logs api`.

## Part F: Frontend (on your laptop, PowerShell)

```powershell
cd frontend
$env:VITE_API_URL = "https://<ip-dashes>.sslip.io"; npm run build; Remove-Item Env:VITE_API_URL
Select-String -Path dist\assets\*.js -Pattern "sslip.io" -List          # URL is baked in
Select-String -Path dist\assets\*.js -Pattern "AIza","sk-lf-","AKIA"     # must print NOTHING
```
S3 -> frontend bucket -> Upload -> **Add files** `dist\index.html`, `dist\favicon.svg`, **Add folder** `dist\assets` -> Upload.
Open the bucket website endpoint: the chat works. Staff inbox: `<website endpoint>/#/admin` + the server's ADMIN_API_KEY.
(On re-deploys, old `assets/index-*.js` files can be deleted; they're no longer used.)

## Part G: Checks ("Done when")

From your laptop (PowerShell):
```powershell
$ip = "<ELASTIC-IP>"
foreach ($p in 5432, 6379, 8765, 8000) { "{0}: {1}" -f $p, (Test-NetConnection $ip -Port $p -WarningAction SilentlyContinue).TcpTestSucceeded }
# all must be False
(Test-NetConnection $ip -Port 443).TcpTestSucceeded   # True
```
On the server:
```bash
aws sts get-caller-identity      # "Arn": "...assumed-role/support-agent-ec2/i-..."  (the ROLE, no keys)
ls ~/.aws 2>/dev/null || echo "no stored AWS credentials"
docker run --rm --entrypoint ls support-agent-backend:latest -la /app   # no .env in the image
bash deploy/backup_db.sh         # Backup uploaded: s3://.../pg/shopdb-<time>.sql.gz
bash deploy/restore_check.sh     # RESTORE CHECK PASSED: all counts match.
```
Locally: `pytest -q` (includes `tests/test_deploy_config.py`: only Caddy has ports, no secrets in git).

## Updating the app later
```bash
cd ~/support-agent && git pull && docker compose -f docker-compose.prod.yml up -d --build
```
Changed `.env`? `docker compose -f docker-compose.prod.yml up -d --force-recreate api mcp` (Caddy too if API_DOMAIN changed).

## Pause after a demo (stops the hourly instance cost)
EC2 -> Instances -> select -> Instance state -> **Stop**. Still billed: disk (~$1.82/month) + Elastic IP
(~$3.65/month). **Start** again later: Docker and all containers come back by themselves
(`systemctl enable docker` + `restart: unless-stopped`); wait ~1 minute, then open the website.

## Teardown: stop ALL costs (in this order)
1. (Optional) last backup: `bash deploy/backup_db.sh`, then download it from the backups bucket.
2. EC2 -> Instances -> **Terminate** `support-agent` (its 20 GB disk is deleted with it).
3. EC2 -> Elastic IPs -> select -> Actions -> **Release** (a kept IP is billed even with no instance).
4. EC2 -> Volumes and Snapshots: delete anything left (should be empty).
5. S3 -> each bucket -> **Empty** -> then **Delete** (both buckets).
6. EC2 -> Security groups: delete `support-agent-sg`. Key pairs: delete `support-agent-key`, and delete the
   local `.pem` file.
7. IAM -> Roles: delete `support-agent-ec2`.
8. Keep the budget (free) and your IAM user (free). Optional: delete the server's Gemini key in Google AI Studio.
9. Next day: Billing -> Bills / Cost Explorer: no EC2 or IPv4 charges growing. EC2 -> "EC2 Global View" shows
   no instances in any region.

## If you don't use an Elastic IP
After every **Start** the IP changes:
1. SSH in with the NEW public IP (EC2 console). Run `cd support-agent && bash deploy/update_domain.sh`.
   It writes the new `API_DOMAIN` into `.env`, recreates Caddy (new certificate) and prints the new URL.
2. On your laptop rebuild the frontend with that URL (Part F) and upload `dist/` again.
3. `CORS_ORIGINS` doesn't change (the S3 website URL never changes).
