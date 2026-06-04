#!/bin/bash
# Tears down everything launch.sh created. Idempotent.
set -uo pipefail

REGION="us-east-1"
KEY_NAME="rag-demo-key"
SG_NAME="rag-demo-sg"
ROLE_NAME="rag-demo-s3-read-role"
PROFILE_NAME="rag-demo-instance-profile"
INSTANCE_TAG="rag-demo"

cd "$(dirname "$0")"

# 1. Terminate any running demo instances
IDS=$(aws ec2 describe-instances --region "$REGION" \
  --filters "Name=tag:Name,Values=$INSTANCE_TAG" \
            "Name=instance-state-name,Values=pending,running,stopping,stopped" \
  --query 'Reservations[].Instances[].InstanceId' --output text)
if [[ -n "$IDS" && "$IDS" != "None" ]]; then
  echo "==> Terminating: $IDS"
  aws ec2 terminate-instances --instance-ids $IDS --region "$REGION" >/dev/null
  aws ec2 wait instance-terminated --instance-ids $IDS --region "$REGION"
fi

# 2. Delete security group
SG_ID=$(aws ec2 describe-security-groups --group-names "$SG_NAME" --region "$REGION" \
  --query 'SecurityGroups[0].GroupId' --output text 2>/dev/null || echo "")
if [[ -n "$SG_ID" && "$SG_ID" != "None" ]]; then
  aws ec2 delete-security-group --group-id "$SG_ID" --region "$REGION" || true
  echo "Deleted SG $SG_ID"
fi

# 3. Delete IAM profile + role
if aws iam get-instance-profile --instance-profile-name "$PROFILE_NAME" >/dev/null 2>&1; then
  aws iam remove-role-from-instance-profile --instance-profile-name "$PROFILE_NAME" \
    --role-name "$ROLE_NAME" 2>/dev/null || true
  aws iam delete-instance-profile --instance-profile-name "$PROFILE_NAME" || true
fi
if aws iam get-role --role-name "$ROLE_NAME" >/dev/null 2>&1; then
  aws iam detach-role-policy --role-name "$ROLE_NAME" \
    --policy-arn arn:aws:iam::aws:policy/AmazonS3ReadOnlyAccess 2>/dev/null || true
  aws iam delete-role --role-name "$ROLE_NAME" || true
fi

# 4. Delete key pair (local .pem stays — useful to keep)
aws ec2 delete-key-pair --key-name "$KEY_NAME" --region "$REGION" 2>/dev/null || true

rm -f .last-instance

echo ""
echo "Teardown complete. S3 bucket (and its contents) is preserved."
echo "To delete the bucket too, run:  aws s3 rb s3://\$BUCKET --force"
