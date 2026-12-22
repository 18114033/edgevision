"""Stage 3: real edge detection, persistent outbox, and Greengrass deployment."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
import uuid
import zipfile
from pathlib import Path

import boto3

from face_recognition import detect_faces


OUTBOX = Path(os.getenv("OUTBOX_DIRECTORY", "/tmp/edgevision-outbox"))


def _send(image_path: Path, event: dict) -> None:
    boto3.client("s3").upload_file(str(image_path), event["bucket"], event["key"])
    boto3.client("sqs").send_message(QueueUrl=os.environ["REQUEST_QUEUE_URL"], MessageBody=json.dumps(event))


def _save_for_retry(image_path: Path, event: dict) -> None:
    OUTBOX.mkdir(parents=True, exist_ok=True)
    pending_image = OUTBOX / f"{event['event_id']}{image_path.suffix}"
    shutil.copy2(image_path, pending_image)
    (OUTBOX / f"{event['event_id']}.json").write_text(
        json.dumps({"image_path": str(pending_image), "event": event}),
        encoding="utf-8",
    )


def flush_outbox() -> int:
    sent = 0
    if not OUTBOX.exists():
        return sent
    for pending in OUTBOX.glob("*.json"):
        item = json.loads(pending.read_text(encoding="utf-8"))
        try:
            _send(Path(item["image_path"]), item["event"])
        except Exception:
            continue
        Path(item["image_path"]).unlink(missing_ok=True)
        pending.unlink()
        sent += 1
    return sent


def process_frame(image_path: str) -> dict:
    path = Path(image_path)
    face_count, detection_probability = detect_faces(path.read_bytes())
    if face_count == 0 or detection_probability < float(os.getenv("MIN_FACE_PROBABILITY", "0.9")):
        return {"status": "filtered_at_edge", "faces": face_count, "probability": detection_probability}

    event_id = str(uuid.uuid4())
    device_id = os.getenv("DEVICE_ID", "greengrass-camera")
    event = {
        "event_id": event_id,
        "device_id": device_id,
        "bucket": os.environ["INPUT_BUCKET"],
        "key": f"captures/{device_id}/{event_id}{path.suffix}",
        "edge_faces": face_count,
        "edge_probability": detection_probability,
    }
    try:
        _send(path, event)
        status = "queued_for_cloud"
    except Exception:
        _save_for_retry(path, event)
        status = "buffered_offline"
    return {"status": status, "event": event}


def run_component() -> None:
    capture_directory = Path(os.getenv("CAPTURE_DIRECTORY", "/var/lib/edgevision/captures"))
    capture_directory.mkdir(parents=True, exist_ok=True)
    processed: set[Path] = set()
    while True:
        flush_outbox()
        for image_path in capture_directory.iterdir():
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"} or image_path in processed:
                continue
            print(json.dumps(process_frame(str(image_path))), flush=True)
            processed.add(image_path)
        time.sleep(5)


def publish_component(artifact_bucket: str, version: str, target_arn: str | None) -> dict:
    source_directory = Path(__file__).resolve().parent
    archive = Path("/tmp") / f"edgevision-greengrass-{version}.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.write(source_directory / "stage3_greengrass.py", "stage3_greengrass.py")
        bundle.write(source_directory / "face_recognition.py", "face_recognition.py")
    key = f"edgevision/components/{version}/component.zip"
    boto3.client("s3").upload_file(str(archive), artifact_bucket, key)
    recipe = {
        "RecipeFormatVersion": "2020-01-25",
        "ComponentName": "com.edgevision.Detector",
        "ComponentVersion": version,
        "ComponentDescription": "MTCNN edge face detection with offline buffering",
        "ComponentPublisher": "EdgeVision",
        "ComponentDependencies": {"aws.greengrass.TokenExchangeService": {"VersionRequirement": ">=2.0.0 <3.0.0", "DependencyType": "HARD"}},
        "ComponentConfiguration": {
            "DefaultConfiguration": {
                "CaptureDirectory": "/var/lib/edgevision/captures",
                "OutboxDirectory": "/var/lib/edgevision/outbox",
                "MinFaceProbability": "0.9",
                "InputBucket": os.environ["INPUT_BUCKET"],
                "RequestQueueUrl": os.environ["REQUEST_QUEUE_URL"],
                "DeviceId": os.getenv("DEVICE_ID", "greengrass-camera"),
            }
        },
        "Manifests": [{
            "Platform": {"os": "linux"},
            "Artifacts": [{"URI": f"s3://{artifact_bucket}/{key}", "Unarchive": "ZIP"}],
            "Lifecycle": {
                "Install": "python3 -m pip install --user boto3 pillow torch torchvision facenet-pytorch && python3 -c \"from facenet_pytorch import InceptionResnetV1; InceptionResnetV1(pretrained='vggface2')\"",
                "Run": "CAPTURE_DIRECTORY={configuration:/CaptureDirectory} OUTBOX_DIRECTORY={configuration:/OutboxDirectory} MIN_FACE_PROBABILITY={configuration:/MinFaceProbability} INPUT_BUCKET={configuration:/InputBucket} REQUEST_QUEUE_URL={configuration:/RequestQueueUrl} DEVICE_ID={configuration:/DeviceId} python3 {artifacts:decompressedPath}/component/stage3_greengrass.py run",
            },
        }],
    }
    greengrass = boto3.client("greengrassv2")
    created = greengrass.create_component_version(inlineRecipe=json.dumps(recipe).encode())
    result = {"component_arn": created["arn"], "artifact": f"s3://{artifact_bucket}/{key}"}
    if target_arn:
        deployment = greengrass.create_deployment(
            targetArn=target_arn,
            deploymentName=f"EdgeVision-{version}",
            components={"com.edgevision.Detector": {"componentVersion": version}},
        )
        result["deployment_id"] = deployment["deploymentId"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    process = subparsers.add_parser("process")
    process.add_argument("image")
    subparsers.add_parser("run")
    publish = subparsers.add_parser("publish")
    publish.add_argument("--artifact-bucket", required=True)
    publish.add_argument("--version", default="1.0.0")
    publish.add_argument("--target-arn")
    args = parser.parse_args()
    if args.command == "process":
        print(json.dumps(process_frame(args.image), indent=2))
    elif args.command == "run":
        run_component()
    else:
        print(json.dumps(publish_component(args.artifact_bucket, args.version, args.target_arn), indent=2))
