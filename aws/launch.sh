#!/bin/bash
# Launches the dumb AWS demo: c5.2xlarge spot in us-east-1.
# Idempotent enough for repeated runs — uses fixed resource names.
set -euo pipefail

REGION="us-east-1"
BUCKET="${BUCKET:-kutay-rag-demo-$(aws sts get-caller-identity --query Account --output text)}"
KEY_NAME="rag-demo-key"
SG_NAME="rag-demo-sg"
ROLE_NAME="rag-demo-s3-read-role"
PROFILE_NAME="rag-demo-instance-profile"
INSTANCE_TAG="rag-demo"
INSTANCE_TYPE="c5.2xlarge"

cd "$(dirname "$0")"

echo "==> Region: $REGION  Bucket: $BUCKET"

# 1. Ensure S3 bucket exists
if ! aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null; then
  aws s3 mb "s3://$BUCKET" --region "$REGION"
  echo "Created bucket $BUCKET"
fi

# 2. Upload Milvus snapshot (if not already uploaded with same size)
SNAP_LOCAL="snapshot/milvus-snapshot.tar.gz"
SNAP_LOCAL_SIZE=$(stat -c%s "$SNAP_LOCAL")
SNAP_REMOTE_SIZE=$(aws s3api head-object --bucket "$BUCKET" --key milvus-snapshot.tar.gz \
  --query ContentLength --output text 2>/dev/null || echo "0")
if [[ "$SNAP_LOCAL_SIZE" != "$SNAP_REMOTE_SIZE" ]]; then
  echo "==> Uploading Milvus snapshot ($(du -h "$SNAP_LOCAL" | cut -f1))…"
  aws s3 cp "$SNAP_LOCAL" "s3://$BUCKET/milvus-snapshot.tar.gz"
else
  echo "Snapshot already in S3 (size match). Skipping upload."
fi

# 3. Build + upload source tarball (excludes data/, output/, logs/, etc.)
echo "==> Packaging project source…"
cd ..
tar czf aws/snapshot/rag-source.tar.gz \
  --exclude='./data' \
  --exclude='./output' \
  --exclude='./logs' \
  --exclude='./aws/snapshot' \
  --exclude='./.git' \
  --exclude='./.claude' \
  --exclude='./.pytest_cache' \
  --exclude='*/__pycache__' \
  --exclude='*.pyc' \
  ./dockerfiles ./src ./static ./config ./pyproject.toml ./aws/docker-compose.demo.yml
cd aws
aws s3 cp snapshot/rag-source.tar.gz "s3://$BUCKET/rag-source.tar.gz"

# 4. Ensure SSH key pair imported
if ! aws ec2 describe-key-pairs --key-names "$KEY_NAME" --region "$REGION" >/dev/null 2>&1; then
  aws ec2 import-key-pair --key-name "$KEY_NAME" \
    --public-key-material "fileb://rag-demo-key.pub" --region "$REGION"
  echo "Imported key pair $KEY_NAME"
fi

# 5. Ensure security group
SG_ID=$(aws ec2 describe-security-groups --group-names "$SG_NAME" --region "$REGION" \
  --query 'SecurityGroups[0].GroupId' --output text 2>/dev/null || echo "")
if [[ -z "$SG_ID" || "$SG_ID" == "None" ]]; then
  SG_ID=$(aws ec2 create-security-group --group-name "$SG_NAME" \
    --description "RAG demo SG" --region "$REGION" \
    --query 'GroupId' --output text)
  MY_IP=$(curl -s https://checkip.amazonaws.com)
  aws ec2 authorize-security-group-ingress --group-id "$SG_ID" \
    --protocol tcp --port 22 --cidr "${MY_IP}/32" --region "$REGION"
  aws ec2 authorize-security-group-ingress --group-id "$SG_ID" \
    --protocol tcp --port 8000 --cidr 0.0.0.0/0 --region "$REGION"
  echo "Created SG $SG_ID (ssh from ${MY_IP}/32, port 8000 public)"
fi

# 6. Ensure IAM role + instance profile
if ! aws iam get-role --role-name "$ROLE_NAME" >/dev/null 2>&1; then
  aws iam create-role --role-name "$ROLE_NAME" \
    --assume-role-policy-document '{
      "Version":"2012-10-17",
      "Statement":[{"Effect":"Allow",
                    "Principal":{"Service":"ec2.amazonaws.com"},
                    "Action":"sts:AssumeRole"}]}'
  aws iam attach-role-policy --role-name "$ROLE_NAME" \
    --policy-arn arn:aws:iam::aws:policy/AmazonS3ReadOnlyAccess
fi
if ! aws iam get-instance-profile --instance-profile-name "$PROFILE_NAME" >/dev/null 2>&1; then
  aws iam create-instance-profile --instance-profile-name "$PROFILE_NAME"
  aws iam add-role-to-instance-profile --instance-profile-name "$PROFILE_NAME" \
    --role-name "$ROLE_NAME"
  sleep 8  # IAM eventual consistency
fi

# 7. Build user-data with bucket/region substituted
sed -e "s|__BUCKET__|$BUCKET|g" -e "s|__REGION__|$REGION|g" user-data.sh > /tmp/user-data-rendered.sh

# 8. Find latest Amazon Linux 2023 x86_64 AMI
AMI=$(aws ec2 describe-images --owners amazon --region "$REGION" \
  --filters 'Name=name,Values=al2023-ami-2023.*-x86_64' \
            'Name=state,Values=available' \
  --query 'sort_by(Images, &CreationDate)[-1].ImageId' --output text)
echo "==> AMI: $AMI"

# 9. Launch instance (on-demand by default, spot opt-in via SPOT=1)
MARKET_OPTS=""
if [[ "${SPOT:-0}" == "1" ]]; then
  MARKET_OPTS="--instance-market-options MarketType=spot"
  echo "==> Launching $INSTANCE_TYPE SPOT instance (eviction risk)…"
else
  echo "==> Launching $INSTANCE_TYPE on-demand instance…"
fi
INSTANCE_ID=$(aws ec2 run-instances \
  --image-id "$AMI" --instance-type "$INSTANCE_TYPE" \
  --key-name "$KEY_NAME" --security-group-ids "$SG_ID" \
  --iam-instance-profile "Name=$PROFILE_NAME" \
  $MARKET_OPTS \
  --user-data "file:///tmp/user-data-rendered.sh" \
  --block-device-mappings 'DeviceName=/dev/xvda,Ebs={VolumeSize=40,VolumeType=gp3}' \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$INSTANCE_TAG}]" \
  --region "$REGION" \
  --query 'Instances[0].InstanceId' --output text)
echo "Instance ID: $INSTANCE_ID"

# 10. Wait for running + public IP
aws ec2 wait instance-running --instance-ids "$INSTANCE_ID" --region "$REGION"
PUBLIC_IP=$(aws ec2 describe-instances --instance-ids "$INSTANCE_ID" --region "$REGION" \
  --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
echo "Public IP: $PUBLIC_IP"

cat > .last-instance <<EOF
INSTANCE_ID=$INSTANCE_ID
PUBLIC_IP=$PUBLIC_IP
BUCKET=$BUCKET
REGION=$REGION
EOF

echo ""
echo "================================================"
echo " Instance launched. Bootstrap in progress."
echo "  SSH:  ssh -i aws/rag-demo-key ec2-user@$PUBLIC_IP"
echo "  Logs: ssh ... 'sudo tail -f /var/log/rag-bootstrap.log'"
echo "  URL:  http://$PUBLIC_IP:8000   (ready in ~5-10 min)"
echo ""
echo " When done:  ./aws/teardown.sh"
echo "================================================"
