# Daily Refresh Worker

BetSki production uses a split refresh architecture:

- EC2 backend at `https://api.example.com` serves FastAPI endpoints and reads artifacts from S3.
- Local/CI update worker fetches NBA data, rebuilds raw and processed datasets, generates prediction JSON, and uploads all refreshed artifacts to S3.

EC2 should not run daily `nba_api` refreshes. Calls to stats.nba.com through `nba_api` have failed from EC2 even for small date windows, so production freshness comes from publishing S3 artifacts outside EC2.

## Production Data Flow

```text
Local machine or GitHub Actions
  -> nba_api / stats.nba.com fetch
  -> raw CSV updates
  -> processed clean/features/future-features updates
  -> latest/past/status prediction JSON
  -> S3 bucket your-betski-s3-bucket
  -> EC2 FastAPI reads S3 artifacts
  -> https://app.example.com displays API results
```

## Required Worker Environment

Set these on your local machine or CI runner:

```bash
USE_S3_STORAGE=true
AWS_REGION=us-east-1
S3_BUCKET_NAME=your-betski-s3-bucket
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
NBA_API_TIMEOUT_SECONDS=30
NBA_API_MAX_ATTEMPTS=3
```

`USE_S3_STORAGE=true` is important. In that mode, refresh writes must upload to S3 successfully; upload failures raise an error instead of silently leaving production artifacts stale.

## Run the Refresh

From the repo root:

```bash
USE_S3_STORAGE=true ./scripts/run_daily_update.sh --lookahead-days 2
```

If your shell does not already export the rest of the required environment, run:

```bash
USE_S3_STORAGE=true \
AWS_REGION=us-east-1 \
S3_BUCKET_NAME=your-betski-s3-bucket \
AWS_ACCESS_KEY_ID=... \
AWS_SECRET_ACCESS_KEY=... \
NBA_API_TIMEOUT_SECONDS=30 \
NBA_API_MAX_ATTEMPTS=3 \
./scripts/run_daily_update.sh --lookahead-days 2
```

The command performs these steps:

- fetch incremental completed NBA games
- fetch upcoming games for the lookahead window
- rebuild clean season data, `all_games.csv`, historical features, and future features
- generate `latest_predictions.json`, `past_predictions.json`, and `last_updated.json`
- upload refreshed raw, processed, and prediction artifacts to S3

## Verify S3 Artifacts

Check object timestamps:

```bash
aws s3 ls s3://your-betski-s3-bucket/data/raw/
aws s3 ls s3://your-betski-s3-bucket/data/processed/
aws s3 ls s3://your-betski-s3-bucket/data/predictions/
```

Check prediction status directly:

```bash
aws s3 cp s3://your-betski-s3-bucket/data/predictions/last_updated.json -
```

The `generated_at` and `last_updated` fields should match the refresh run.

## Verify Production API

After S3 updates, ask the production API for the same artifacts:

```bash
curl https://api.example.com/health
curl https://api.example.com/predictions/status
curl https://api.example.com/predictions/latest
curl https://api.example.com/predictions/past
```

`/predictions/status` should show `source: "S3"` and current `generated_at` / `last_updated` values. The frontend at `https://app.example.com` should then reflect the newly served API data.

## EC2 Settings

Recommended EC2 environment:

```bash
USE_S3_STORAGE=true
AWS_REGION=us-east-1
S3_BUCKET_NAME=your-betski-s3-bucket
FRONTEND_ALLOWED_ORIGINS=https://app.example.com,https://www.example.com
ADMIN_API_KEY=...
DISABLE_ADMIN_REFRESH=true
```

With `DISABLE_ADMIN_REFRESH=true`, `/admin/refresh-predictions` remains present but returns a service-unavailable response instead of starting a heavy `nba_api` refresh on EC2. If you temporarily leave it enabled, treat it as manual-only and keep it protected by `ADMIN_API_KEY`.

## Future GitHub Actions Plan

The future CI job should run the same command:

```bash
USE_S3_STORAGE=true ./scripts/run_daily_update.sh --lookahead-days 2
```

GitHub Actions should provide the required environment through repository secrets. No EC2 code change is needed when moving the worker from local execution to CI.
