"""Stage 1: reliable SQS EC2 worker and cooldown-aware backlog autoscaler."""

from __future__ import annotations

import argparse
import json
import math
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


def process_one() -> bool:
    sqs = boto3.client("sqs")
    s3 = boto3.client("s3")
    queue_url = os.environ["REQUEST_QUEUE_URL"]
    response = sqs.receive_message(
        QueueUrl=queue_url,
        MaxNumberOfMessages=1,
        WaitTimeSeconds=20,
        VisibilityTimeout=int(os.getenv("VISIBILITY_TIMEOUT", "180")),
        AttributeNames=["ApproximateReceiveCount"],
    )
    messages = response.get("Messages", [])
    if not messages:
        return False

    message = messages[0]
    event = json.loads(message["Body"])
    image = s3.get_object(Bucket=event["bucket"], Key=event["key"])["Body"].read()
    result = {
        "event_id": event["event_id"],
        "device_id": event.get("device_id", "unknown"),
        "compute": "ec2",
        "attempt": int(message.get("Attributes", {}).get("ApproximateReceiveCount", "1")),
        **recognize(image),
    }
    _write_result_once(s3, result)
    sqs.delete_message(QueueUrl=queue_url, ReceiptHandle=message["ReceiptHandle"])
    print(json.dumps(result), flush=True)
    return True


def _last_scale_time(ssm, parameter_name: str) -> float:
    try:
        return float(ssm.get_parameter(Name=parameter_name)["Parameter"]["Value"])
    except ssm.exceptions.ParameterNotFound:
        return 0.0


def scale_once() -> dict:
    sqs = boto3.client("sqs")
    autoscaling = boto3.client("autoscaling")
    ssm = boto3.client("ssm")
    queue_url = os.environ["REQUEST_QUEUE_URL"]
    group_name = os.environ["AUTO_SCALING_GROUP"]
    attributes = sqs.get_queue_attributes(
        QueueUrl=queue_url,
        AttributeNames=["ApproximateNumberOfMessages", "ApproximateNumberOfMessagesNotVisible"],
    )["Attributes"]
    visible = int(attributes.get("ApproximateNumberOfMessages", 0))
    in_flight = int(attributes.get("ApproximateNumberOfMessagesNotVisible", 0))
    group = autoscaling.describe_auto_scaling_groups(AutoScalingGroupNames=[group_name])["AutoScalingGroups"][0]
    current = int(group["DesiredCapacity"])
    minimum = int(os.getenv("MIN_INSTANCES", str(group["MinSize"])))
    maximum = int(os.getenv("MAX_INSTANCES", str(group["MaxSize"])))
    target = max(1, int(os.getenv("MESSAGES_PER_INSTANCE", "5")))
    calculated = min(maximum, max(minimum, math.ceil((visible + in_flight) / target)))
    desired = calculated if calculated >= current else max(calculated, current - 1)
    cooldown = int(os.getenv("SCALING_COOLDOWN_SECONDS", "60"))
    parameter_name = os.getenv("SCALING_STATE_PARAMETER", f"/edgevision/{group_name}/last-scale")
    now = time.time()
    cooldown_remaining = max(0, cooldown - int(now - _last_scale_time(ssm, parameter_name)))
    action = "hold"
    if desired != current and cooldown_remaining == 0:
        autoscaling.set_desired_capacity(
            AutoScalingGroupName=group_name,
            DesiredCapacity=desired,
            HonorCooldown=True,
        )
        ssm.put_parameter(Name=parameter_name, Value=str(now), Type="String", Overwrite=True)
        action = "scale_out" if desired > current else "scale_in"
    else:
        desired = current
    return {
        "visible": visible,
        "in_flight": in_flight,
        "current": current,
        "desired": desired,
        "action": action,
        "cooldown_remaining": cooldown_remaining,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("worker", "scale"))
    args = parser.parse_args()
    if args.mode == "worker":
        while True:
            process_one()
    else:
        print(json.dumps(scale_once(), indent=2))
