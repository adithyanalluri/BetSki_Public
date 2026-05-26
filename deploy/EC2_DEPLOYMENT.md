# EC2 Deployment Notes

This document tracks deployment preparation for the BetSki FastAPI backend. Do not store AWS access keys in this repository or in committed `.env` files.

## Connecting EC2 to S3

The EC2-hosted FastAPI backend should access S3 through an IAM role attached to the instance, not through hardcoded AWS keys.

Follow [S3_IAM_SETUP.md](S3_IAM_SETUP.md) to:

- create a least-privilege S3 policy for one BetSki bucket
- create an EC2 IAM role
- attach the role to the EC2 instance
- verify role-based S3 access without AWS keys

Local development still works with:

```bash
USE_S3_STORAGE=false
```

Cloud mode uses S3-backed storage with:

```bash
USE_S3_STORAGE=true
AWS_REGION=us-east-1
S3_BUCKET_NAME=your-betski-s3-bucket
FRONTEND_ALLOWED_ORIGINS=https://app.example.com,https://www.example.com
ADMIN_API_KEY=...
DISABLE_ADMIN_REFRESH=true
```

The EC2 `.env` file must set `S3_BUCKET_NAME`, but it must not contain `AWS_ACCESS_KEY_ID` or `AWS_SECRET_ACCESS_KEY`.

## Production Role

EC2 is the serving tier only:

- serve FastAPI behind Nginx, HTTPS, and systemd
- read latest, past, and status prediction artifacts from S3
- read processed datasets and model artifacts from S3 for prediction endpoints
- keep `/admin/refresh-predictions` protected, and set `DISABLE_ADMIN_REFRESH=true` in production to prevent EC2 from starting `nba_api` refresh work

EC2 should not be responsible for daily NBA data refreshes. Calls to stats.nba.com through `nba_api` have failed from EC2 even for small date windows, so the refresh worker runs from a local machine now and can later run from GitHub Actions.

Daily refresh details live in [DAILY_REFRESH.md](DAILY_REFRESH.md).

## Verification Commands

Run these on the EC2 instance after attaching the IAM role and configuring `.env`:

```bash
aws sts get-caller-identity
curl https://api.example.com/health
curl https://api.example.com/predictions/status
curl https://api.example.com/predictions/latest
```

The prediction status response should show recent `last_updated` / `generated_at` values after the update worker publishes new S3 artifacts.
