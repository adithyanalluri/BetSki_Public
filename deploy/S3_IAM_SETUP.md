# S3 IAM Setup for BetSki

This guide prepares AWS IAM access for two BetSki roles:

- EC2 backend: read S3 artifacts through an attached IAM role, without hardcoded AWS keys.
- Local/CI update worker: write refreshed raw, processed, prediction, and artifact files to S3.

Use placeholders in this document until you create your real AWS resources:

- `YOUR_BUCKET_NAME`
- `AWS_REGION`
- `AWS_ACCOUNT_ID`

Do not place AWS access keys in source code, GitHub, or deployment scripts. On EC2, use an IAM role attached to the instance. For local/CI refreshes, provide credentials through your shell environment or a GitHub Actions secret store.

## S3 Bucket Scope

BetSki uses one S3 bucket for cloud storage:

- raw datasets
- processed datasets
- prediction outputs
- model artifacts

The app still works locally with `USE_S3_STORAGE=false`. Cloud mode requires:

```bash
USE_S3_STORAGE=true
AWS_REGION=us-east-1
S3_BUCKET_NAME=your-betski-s3-bucket
```

Set these in the EC2 `.env` file, but do not add AWS credentials.

## Least-Privilege IAM Policy

Create an IAM policy that grants access only to the BetSki bucket.

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "ListBetSkiBucket",
      "Effect": "Allow",
      "Action": "s3:ListBucket",
      "Resource": "arn:aws:s3:::YOUR_BUCKET_NAME"
    },
    {
      "Sid": "ReadWriteBetSkiObjects",
      "Effect": "Allow",
      "Action": [
        "s3:GetObject",
        "s3:PutObject"
      ],
      "Resource": "arn:aws:s3:::YOUR_BUCKET_NAME/*"
    },
    {
      "Sid": "DeleteBetSkiObjectsForCleanupOnly",
      "Effect": "Allow",
      "Action": "s3:DeleteObject",
      "Resource": "arn:aws:s3:::YOUR_BUCKET_NAME/*"
    }
  ]
}
```

`s3:DeleteObject` is only needed if you run cleanup scripts that remove generated files from S3. Omit that statement if the normal workflow only reads artifacts and writes refreshed files.

## Create the IAM Policy

1. Open AWS IAM.
2. Go to **Policies**.
3. Choose **Create policy**.
4. Select **JSON**.
5. Paste the policy above.
6. Replace `YOUR_BUCKET_NAME` with the actual bucket name.
7. Name the policy, for example `BetSkiS3AccessPolicy`.
8. Create the policy.

## Create an IAM Role for EC2

1. Open AWS IAM.
2. Go to **Roles**.
3. Choose **Create role**.
4. Select **AWS service**.
5. Choose **EC2** as the use case.
6. Attach `BetSkiS3AccessPolicy`.
7. Name the role, for example `BetSkiEC2S3Role`.
8. Create the role.

## Attach the Role to EC2

1. Open the EC2 console.
2. Select the BetSki backend instance.
3. Choose **Actions** > **Security** > **Modify IAM role**.
4. Select `BetSkiEC2S3Role`.
5. Save the change.

The instance can now use temporary IAM role credentials from the EC2 metadata service. The EC2 app and AWS CLI should not need `AWS_ACCESS_KEY_ID` or `AWS_SECRET_ACCESS_KEY`.

## Local or CI Update Worker Credentials

The update worker publishes refreshed artifacts to S3. Locally, export credentials before running the refresh command. In GitHub Actions, store them as repository secrets.

Required worker environment:

```bash
USE_S3_STORAGE=true
AWS_REGION=us-east-1
S3_BUCKET_NAME=your-betski-s3-bucket
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
NBA_API_TIMEOUT_SECONDS=30
NBA_API_MAX_ATTEMPTS=3
```

The least-privilege policy above is enough for the worker because it needs `s3:GetObject` for existing baselines and artifacts, plus `s3:PutObject` to publish updated files.

## Configure the EC2 App Environment

On EC2, set the storage environment variables:

```bash
USE_S3_STORAGE=true
AWS_REGION=us-east-1
S3_BUCKET_NAME=your-betski-s3-bucket
S3_RAW_PREFIX=data/raw
S3_PROCESSED_PREFIX=data/processed
S3_PREDICTIONS_PREFIX=data/predictions
S3_ARTIFACTS_PREFIX=artifacts
FRONTEND_ALLOWED_ORIGINS=https://app.example.com,https://www.example.com
ADMIN_API_KEY=...
DISABLE_ADMIN_REFRESH=true
```

Local development can keep:

```bash
USE_S3_STORAGE=false
```

## Verify Role-Based Access

SSH into the EC2 instance and run:

```bash
aws sts get-caller-identity
python tests/test_storage_service.py
python tests/benchmark_storage.py
```

`aws sts get-caller-identity` should return the assumed EC2 role identity, not a long-lived IAM user access key. If `USE_S3_STORAGE=true`, the storage service test and benchmark will attempt S3-backed retrieval using the instance role.

If the AWS CLI cannot find credentials, confirm that the IAM role is attached to the instance and that the instance metadata service is enabled.
