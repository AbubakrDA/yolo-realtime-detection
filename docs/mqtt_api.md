# MQTT message API (schema version 1.0)

The edge agent uses JSON envelopes validated with Pydantic before publication.
Topic segments are UTF-8 strings without `/`, `+`, or `#`.

## Topic and QoS table

| Topic | Direction | QoS | Retained | Purpose |
|---|---|---:|:---:|---|
| `vision/{site}/{device_id}/{camera_id}/detections` | edge → ingest | 0 | no | High-rate compact frame detection metadata |
| `vision/{site}/{device_id}/{camera_id}/events` | edge → ingest | 1 | no | Rule-triggered event, optional bounded JPEG |
| `vision/{site}/{device_id}/status` | edge → ingest | 1 | yes | Heartbeat; will is an `offline` status |
| `vision/{site}/{device_id}/cmd` | API → edge | 1 | no | Allow-listed configuration/OTA command |
| `vision/{site}/{device_id}/cmd/ack` | edge → ingest | 1 | no | Success/error acknowledgement |

Use MQTT v3.1.1 with Paho MQTT v2 callback APIs. The `MQTTClient` supports
username/password and CA-verified TLS; never disable certificate validation in
production. The local Compose demo binds an anonymous broker to loopback only.

All messages use ISO-8601 UTC timestamps. `schema_version` is currently `"1.0"`.
`message_id` is unique per edge message. Detections carry no image bytes; an
event may include a JPEG only when a configured rule fires, capped by the
edge-agent snapshot-size limit.

## Detection payload

```json
{
  "schema_version": "1.0",
  "message_id": "c1ff8ef3-8ef1-41e6-b792-15193559f11c",
  "site": "warehouse-a",
  "device_id": "edge-03",
  "camera_id": "loading-dock",
  "timestamp": "2026-12-11T12:00:00.250Z",
  "frame_id": 152,
  "capture_timestamp": "2026-12-11T12:00:00.210Z",
  "inference_started_at": "2026-12-11T12:00:00.214Z",
  "inference_finished_at": "2026-12-11T12:00:00.239Z",
  "model_version": "yolo26n.pt",
  "frame_width": 1280,
  "frame_height": 720,
  "edge_energy_j": null,
  "detections": [
    {
      "class_id": 0,
      "class_name": "person",
      "confidence": 0.94,
      "bbox_xyxy": [450.0, 130.0, 620.0, 690.0],
      "track_id": 18
    }
  ]
}
```

Coordinates use pixels in the transmitted frame; `track_id` is null when tracking
is disabled or not yet assigned. Edge energy is null unless a supported power
measurement is available.

## Event payload

```json
{
  "schema_version": "1.0",
  "message_id": "b7d37dad-b7d7-4e16-a64c-c446b0861570",
  "site": "warehouse-a",
  "device_id": "edge-03",
  "camera_id": "loading-dock",
  "timestamp": "2026-12-11T12:00:01.100Z",
  "capture_timestamp": "2026-12-11T12:00:01.080Z",
  "event_type": "zone_intrusion",
  "rule_id": "loading-zone-intrusion",
  "severity": "warning",
  "track_id": 18,
  "class_name": "person",
  "details": {"x": 533.0, "y": 410.0},
  "snapshot_jpeg_base64": null
}
```

## Heartbeat and Last Will

An online retained status contains `uptime_seconds`, `cpu_percent`, nullable
`gpu_percent`, `ram_used_mb`, `ram_percent`, nullable `temperature_c`, `fps`,
`model_version`, and configured `cameras`. The MQTT Last Will uses the same
device-level status topic and a compact `{"schema_version":"1.0","status":"offline",...}`
payload. A graceful shutdown publishes a retained offline status too.

## Commands and acknowledgement

Commands are restricted to `set_inference`, `switch_model`, `download_weights`,
`restart_pipeline`, and `reload_rules`. Examples:

```json
{
  "command_id": "d60ecf10-c6e4-4d24-86d5-c5711e89b78d",
  "issued_at": "2026-12-11T12:10:00Z",
  "command": "set_inference",
  "parameters": {"confidence": 0.4, "iou": 0.5, "imgsz": 640}
}
```

```json
{
  "command_id": "d60ecf10-c6e4-4d24-86d5-c5711e89b78d",
  "device_id": "edge-03",
  "status": "success",
  "message": "Inference configuration updated",
  "completed_at": "2026-12-11T12:10:00.120Z"
}
```

`download_weights` requires `url`, `filename`, and expected SHA-256. It accepts
HTTPS only, requires the resolved public hostname in `OTA_ALLOWED_HOSTS`, rejects
private/local IP resolutions, caps file size, verifies digest before atomic
replacement, and loads the replacement before acknowledging success.
`reload_rules` may contain a validated `rules` list to push drawn zones; without
that parameter the edge reloads its configured YAML file.

## Validation and evolution

Unknown fields are rejected (`extra="forbid"`). Extend the schema in a new
versioned compatibility release and add payload examples/tests before changing
required fields or topic/QoS semantics.
