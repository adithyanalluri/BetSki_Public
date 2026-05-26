# Recruiter Proof Checklist

Use this checklist before sharing BetSki as AWS EC2 + S3 project experience.

- [ ] EC2 screenshot showing the backend instance running.
- [ ] API curl proof from EC2, such as a successful health or prediction response.
- [ ] S3 bucket screenshot showing BetSki prefixes for datasets, predictions, and artifacts.
- [ ] `data/predictions/benchmark_results.json` generated from a real benchmark run.
- [ ] README architecture section clearly explains EC2, S3, IAM role access, and `StorageService`.
- [ ] systemd service file or screenshot proving the FastAPI backend can run as a managed EC2 service.
- [ ] No committed secrets, AWS keys, `.env` credentials, or private bucket values.
- [ ] GitHub repo is clean, organized, and includes deployment docs.

Resume bullet template, dependent on benchmark results:

```text
Deployed FastAPI backend services on AWS EC2 and integrated Amazon S3 for centralized dataset, prediction, and model artifact storage, improving data retrieval workflow efficiency by X% based on benchmarked retrieval tests.
```

Replace `X%` only with a measured positive value from `data/predictions/benchmark_results.json`.
