# EdgeVision

EdgeVision remains a five-file, three-stage cloud assignment. The workload now uses real MTCNN face detection and FaceNet embeddings; the main story is still the evolution from EC2 to Lambda to IoT Greengrass.

| File | Purpose |
|---|---|
| `face_recognition.py` | Shared MTCNN detector and FaceNet embedding matcher |
| `stage1_ec2.py` | EC2 worker and strengthened custom autoscaler |
| `stage2_lambda.py` | Lambda handler and AWS deployment command |
| `stage3_greengrass.py` | Edge detector, offline outbox, component publisher |
| `README.md` | Setup, testing, and interview preparation |

## 1. Real face recognition

Install the dependencies:

```bash
python3 -m pip install boto3 pillow torch torchvision facenet-pytorch
```

The supplied coursework archive contains `app-tier/data.pt`, which stores known FaceNet embeddings and names. Extract it outside this project and point `GALLERY_PATH` to it:

```bash
unzip -p /path/to/Project1-1233182901.zip app-tier/data.pt > /tmp/edgevision-data.pt
export GALLERY_PATH=/tmp/edgevision-data.pt
python3 face_recognition.py /path/to/test-face.jpg
```

`face_recognition.py` performs four real ML steps: MTCNN detects and crops faces, InceptionResnetV1 produces 512-dimensional embeddings, `torch.cdist` compares them with the gallery, and `MATCH_THRESHOLD` decides whether the nearest identity is accepted or returned as `unknown`.

## 2. Stage 1: EC2

```bash
export REQUEST_QUEUE_URL=https://sqs.REGION.amazonaws.com/ACCOUNT/edgevision-requests
export INPUT_BUCKET=edgevision-input
export OUTPUT_BUCKET=edgevision-output
export AUTO_SCALING_GROUP=edgevision-workers
export MIN_INSTANCES=0
export MAX_INSTANCES=10
export MESSAGES_PER_INSTANCE=5
export SCALING_COOLDOWN_SECONDS=60
export SCALING_STATE_PARAMETER=/edgevision/workers/last-scale
python3 stage1_ec2.py worker
python3 stage1_ec2.py scale
```

The worker long-polls SQS, runs FaceNet, writes `results/{event_id}.json`, and deletes the message only after success. Conditional S3 writes (`If-None-Match: *`) prevent duplicate deliveries from producing inconsistent results.

The scaler now:

- honors the Auto Scaling Group's minimum and maximum capacity;
- includes visible and in-flight messages;
- stores its last action in SSM Parameter Store for cooldown enforcement;
- scales out to the calculated workload and scales in one instance at a time;
- recalculates from every new queue snapshot as workload changes.

The EC2 role needs S3 read/write, SQS receive/delete/change-visibility, Auto Scaling describe/set-capacity, and SSM get/put-parameter permissions.

## 3. Stage 2: Lambda

The deployment command creates the request queue, encrypted DLQ, three-attempt redrive policy, Lambda IAM role, container-image Lambda function, bounded concurrency, and SQS event-source mapping with partial-batch retry reporting.

Because PyTorch and FaceNet are too large for a small source zip, package the function as a Lambda container image. Copy the gallery to the temporary build context as `data.pt`, then build without adding a Dockerfile to this repository:

```bash
cp /tmp/edgevision-data.pt data.pt
aws ecr create-repository --repository-name edgevision-inference
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
REGION=$(aws configure get region)
aws ecr get-login-password | docker login --username AWS --password-stdin "$ACCOUNT.dkr.ecr.$REGION.amazonaws.com"

docker build -t edgevision-inference -f - . <<'DOCKERFILE'
FROM public.ecr.aws/lambda/python:3.12
RUN pip install --no-cache-dir pillow torch torchvision facenet-pytorch
RUN python -c "from facenet_pytorch import InceptionResnetV1; InceptionResnetV1(pretrained='vggface2')"
COPY face_recognition.py stage2_lambda.py data.pt ${LAMBDA_TASK_ROOT}/
CMD ["stage2_lambda.lambda_handler"]
DOCKERFILE

docker tag edgevision-inference:latest "$ACCOUNT.dkr.ecr.$REGION.amazonaws.com/edgevision-inference:latest"
docker push "$ACCOUNT.dkr.ecr.$REGION.amazonaws.com/edgevision-inference:latest"

export INPUT_BUCKET=edgevision-input
export OUTPUT_BUCKET=edgevision-output
python3 stage2_lambda.py deploy --image-uri "$ACCOUNT.dkr.ecr.$REGION.amazonaws.com/edgevision-inference:latest"
```

The output shows the request queue URL and DLQ URL. The Lambda visibility timeout is 360 seconds while function timeout is 300 seconds. `ReportBatchItemFailures` retries only failed messages.

Remove the temporary `data.pt` after building if you want to keep the project at five tracked files.

## 4. Stage 3: Greengrass

Local processing now uses the same real MTCNN detector. Frames with no face or low detection probability stay on the device. Accepted frames are uploaded and queued for cloud recognition.

```bash
export INPUT_BUCKET=edgevision-input
export REQUEST_QUEUE_URL=https://sqs.REGION.amazonaws.com/ACCOUNT/edgevision-requests
export DEVICE_ID=camera-01
export MIN_FACE_PROBABILITY=0.9
python3 stage3_greengrass.py process /path/to/frame.jpg
```

If S3 or SQS is temporarily unavailable, the image and event are copied into a persistent outbox. `flush_outbox()` retries them on every component loop. On a Greengrass device, use a durable location:

```bash
export CAPTURE_DIRECTORY=/var/lib/edgevision/captures
export OUTBOX_DIRECTORY=/var/lib/edgevision/outbox
python3 stage3_greengrass.py run
```

Publish the two required Python files as a Greengrass v2 component and optionally deploy it to a thing or thing-group ARN:

```bash
python3 stage3_greengrass.py publish \
  --artifact-bucket edgevision-component-artifacts \
  --version 1.0.0 \
  --target-arn arn:aws:iot:REGION:ACCOUNT:thinggroup/edgevision-cameras
```

The Greengrass token-exchange role needs access to the component artifact, input bucket, and request queue. For a larger fleet, replace the simple outbox with Greengrass Stream Manager.

## 5. Fault-tolerance validation

Send a valid event:

```bash
aws sqs send-message --queue-url "$REQUEST_QUEUE_URL" --message-body '{
  "event_id":"test-001",
  "device_id":"camera-01",
  "bucket":"edgevision-input",
  "key":"captures/test.jpg"
}'
```

Then verify these cases:

1. **Success:** one result appears at `results/test-001.json`.
2. **Duplicate:** send the same event twice; conditional output creation keeps one stable result.
3. **Retry:** send a missing S3 key; `ApproximateReceiveCount` rises after each visibility timeout.
4. **DLQ:** after three failed receives, the message appears in `edgevision-dlq`.
5. **Lambda partial failure:** send one valid and one invalid message; only the invalid message is retried.
6. **Edge outage:** temporarily remove network access, process a face image, verify `buffered_offline`, restore access, and confirm the outbox drains.
7. **Autoscaling:** submit a burst, verify visible/in-flight counts affect desired capacity, and verify scale-in occurs gradually after cooldown.

## Interview answer

“EdgeVision used a real MTCNN and FaceNet workload to teach me cloud architecture. I first ran SQS-backed workers on EC2 and wrote a scaler that considered visible and in-flight messages, capacity bounds, cooldowns, and gradual scale-in. I then packaged PyTorch and the embedding gallery in a Lambda container, connected SQS through an event-source mapping, and configured IAM, bounded concurrency, retries, partial-batch failures, and a DLQ. Finally, I moved face detection to Greengrass so empty frames were filtered locally and buffered accepted events during connectivity loss. Conditional event-keyed outputs made at-least-once delivery safe.”

## Honest scope

The original archive proves the EC2/S3/SQS/FaceNet implementation. The updated code makes all three stages deployable, but only claim that Lambda and Greengrass were deployed after running the commands in your own AWS account and saving CloudWatch, SQS, and Greengrass evidence. Do not invent accuracy, latency, cost, or bandwidth numbers.
