# AWS ECS (Fargate) Deployment Checklist

## Headway MT5 Hosting Note (Important)
The official `MetaTrader5` Python package communicates via Windows IPC with a running MetaTrader 5 desktop terminal, so it cannot run directly inside a headless Linux ECS Fargate container on its own. For hosted Headway MT5 execution, choose one of:
1. **Windows EC2 + MT5 Terminal**: Run the Headway MT5 terminal and this Python agent on a Windows Server EC2 instance.
2. **Linux ECS Fargate + Cloud MT5 Bridge (e.g. MetaApi)**: Host this container on AWS ECS Fargate and connect it to your Headway MT5 account over HTTPS/REST via a cloud MT5 bridge.

1. **Provision State Database (Amazon RDS PostgreSQL)**
   - Create a PostgreSQL 16 RDS instance in a private subnet.
   - Store the connection string (`postgresql+psycopg2://user:pass@rds-endpoint:5432/trading_system`) in **AWS Secrets Manager** as `DATABASE_URL`.

2. **Store Sensitive Credentials in AWS Secrets Manager**
   - `EXCHANGE_API_KEY`, `EXCHANGE_API_SECRET`, `EXCHANGE_PASSPHRASE` (required only when `MODE=LIVE`).
   - `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `GEMINI_API_KEY`.
   - `DATABASE_URL`.

3. **Build & Push Container Image to Amazon ECR**
   ```bash
   aws ecr create-repository --repository-name autonomous-trading-agent --region us-east-1
   aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com
   docker build -t autonomous-trading-agent:latest .
   docker tag autonomous-trading-agent:latest <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/autonomous-trading-agent:latest
   docker push <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/autonomous-trading-agent:latest
   ```

4. **Create IAM Roles**
   - **Task Execution Role**: `AmazonECSTaskExecutionRolePolicy` + `secretsmanager:GetSecretValue` for pulling secrets.
   - **Task Role**: Least-privilege permissions (e.g., CloudWatch Logs, optional SNS/SES alert on `DONE`/`NOT DONE` report).

5. **Register ECS Fargate Task Definition**
   - Launch type: `FARGATE`, `0.5 vCPU`, `1 GB` RAM (increase if `MAX_CONCURRENT_WORKERS > 4`).
   - Non-secret guardrails in `environment`: `MODE=PAPER` (promote to `LIVE` only after paper soak), `INITIAL_CAPITAL_USD`, `TARGET_CAPITAL_USD`, `DEADLINE_TIMESTAMP`, `MAX_CONCURRENT_WORKERS`, `MAX_API_BUDGET_USD`.
   - Log driver: `awslogs` streaming to `/ecs/autonomous-trading-agent`.

6. **Run ECS Service (`desiredCount = 1`)**
   - Deploy with `desiredCount = 1` in private subnets with NAT Gateway egress for exchange/LLM APIs.
   - Because `StateStore` persists `MasterState`, orders, trades, equity curve, and promoted strategies to RDS PostgreSQL, any Fargate task replacement resumes cleanly without losing state.
