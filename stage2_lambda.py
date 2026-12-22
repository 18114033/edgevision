"""Stage 2: Lambda handler plus SQS, DLQ, IAM, and trigger deployment."""

from __future__ import annotations

import argparse
import json
import os
import time

import boto3
from botocore.exceptions import ClientError

from face_recognition import recognize


def _write_result_once(s3, result: dict) -> None:
    try:
        s3.put_object(
            Bucket=os.environ["OUTPUT_BUCKET"],
            Key=f"results/{result['event_id']}.json",
            Body=json.dumps(result),
            ContentType="application/json",
            IfNoneMatch="*",
        )
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") not in {"PreconditionFailed", "412"}:
            raise


def lambda_handler(event, _context):
    s3 = boto3.client("s3")
    failures = []
    for record in event.get("Records", []):
        try:
            request = json.loads(record["body"])
            image = s3.get_object(Bucket=request["bucket"], Key=request["key"])["Body"].read()
            result = {
                "event_id": request["event_id"],
                "device_id": request.get("device_id", "unknown"),
                "compute": "lambda",
                "attempt": int(record.get("attributes", {}).get("ApproximateReceiveCount", "1")),
                **recognize(image),
            }
            _write_result_once(s3, result)
        except Exception:
            failures.append({"itemIdentifier": record["messageId"]})
    return {"batchItemFailures": failures}


def _queue(sqs, name: str, attributes: dict | None = None) -> tuple[str, str]:
    url = sqs.create_queue(QueueName=name, Attributes=attributes or {})["QueueUrl"]
    arn = sqs.get_queue_attributes(QueueUrl=url, AttributeNames=["QueueArn"])["Attributes"]["QueueArn"]
    return url, arn


def deploy(image_uri: str) -> dict:
    region = boto3.session.Session().region_name or os.getenv("AWS_REGION", "us-east-1")
    account = boto3.client("sts").get_caller_identity()["Account"]
    sqs = boto3.client("sqs", region_name=region)
    iam = boto3.client("iam", region_name=region)
    lambdas = boto3.client("lambda", region_name=region)
    name = os.getenv("PROJECT_NAME", "edgevision")
    dlq_url, dlq_arn = _queue(sqs, f"{name}-dlq", {"MessageRetentionPeriod": "1209600", "SqsManagedSseEnabled": "true"})
    request_url, request_arn = _queue(
        sqs,
        f"{name}-requests",
        {
            "VisibilityTimeout": "360",
            "ReceiveMessageWaitTimeSeconds": "20",
            "SqsManagedSseEnabled": "true",
            "RedrivePolicy": json.dumps({"deadLetterTargetArn": dlq_arn, "maxReceiveCount": 3}),
        },
    )
    role_name = f"{name}-lambda-role"
    trust = {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Principal": {"Service": "lambda.amazonaws.com"}, "Action": "sts:AssumeRole"}]}
    try:
        role_arn = iam.create_role(RoleName=role_name, AssumeRolePolicyDocument=json.dumps(trust))["Role"]["Arn"]
    except iam.exceptions.EntityAlreadyExistsException:
        role_arn = iam.get_role(RoleName=role_name)["Role"]["Arn"]
    policy = {
        "Version": "2012-10-17",
        "Statement": [
            {"Effect": "Allow", "Action": ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"], "Resource": "*"},
            {"Effect": "Allow", "Action": ["sqs:ReceiveMessage", "sqs:DeleteMessage", "sqs:GetQueueAttributes", "sqs:ChangeMessageVisibility"], "Resource": request_arn},
            {"Effect": "Allow", "Action": "s3:GetObject", "Resource": f"arn:aws:s3:::{os.environ['INPUT_BUCKET']}/*"},
            {"Effect": "Allow", "Action": "s3:PutObject", "Resource": f"arn:aws:s3:::{os.environ['OUTPUT_BUCKET']}/*"},
        ],
    }
    iam.put_role_policy(RoleName=role_name, PolicyName=f"{name}-runtime", PolicyDocument=json.dumps(policy))
    time.sleep(10)
    function_name = f"{name}-inference"
    environment = {
        "Variables": {
            "OUTPUT_BUCKET": os.environ["OUTPUT_BUCKET"],
            "GALLERY_PATH": os.getenv("GALLERY_PATH", "/opt/model/data.pt"),
            "MATCH_THRESHOLD": os.getenv("MATCH_THRESHOLD", "0.9"),
        }
    }
    try:
        lambdas.create_function(
            FunctionName=function_name,
            Role=role_arn,
            PackageType="Image",
            Code={"ImageUri": image_uri},
            Timeout=300,
            MemorySize=4096,
            Architectures=["x86_64"],
            Environment=environment,
        )
    except lambdas.exceptions.ResourceConflictException:
        lambdas.update_function_code(FunctionName=function_name, ImageUri=image_uri, Publish=True)
        lambdas.get_waiter("function_updated").wait(FunctionName=function_name)
        lambdas.update_function_configuration(FunctionName=function_name, Timeout=300, MemorySize=4096, Environment=environment)
    lambdas.get_waiter("function_active_v2").wait(FunctionName=function_name)
    lambdas.put_function_concurrency(FunctionName=function_name, ReservedConcurrentExecutions=int(os.getenv("LAMBDA_CONCURRENCY", "10")))
    mappings = lambdas.list_event_source_mappings(FunctionName=function_name, EventSourceArn=request_arn)["EventSourceMappings"]
    if not mappings:
        lambdas.create_event_source_mapping(
            EventSourceArn=request_arn,
            FunctionName=function_name,
            BatchSize=1,
            Enabled=True,
            FunctionResponseTypes=["ReportBatchItemFailures"],
            ScalingConfig={"MaximumConcurrency": int(os.getenv("LAMBDA_CONCURRENCY", "10"))},
        )
    return {"account": account, "region": region, "function": function_name, "request_queue": request_url, "dead_letter_queue": dlq_url}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("deploy",))
    parser.add_argument("--image-uri", required=True)
    args = parser.parse_args()
    print(json.dumps(deploy(args.image_uri), indent=2))
