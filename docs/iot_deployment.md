# IoT deployment

## Local full-stack demo

Prerequisites: Docker Desktop with Docker Compose v2 and Python. From the
repository root:

```powershell
.\scripts\iot_up.ps1
```

The script creates high-entropy local API, InfluxDB, and Grafana credentials in
`.env` only when they are not already configured, then starts
`docker-compose.iot.yml` in the background. It does not overwrite supplied
credentials. The simulator publishes moving boxes, device heartbeats, and zone
events; it reads `data/samples/demo.mp4` when present and generates frames
otherwise.

Open:

- Streamlit fleet dashboard: <http://localhost:8501>
- FastAPI docs (send the generated `X-API-Key` header): <http://localhost:8000/docs>
- Grafana: <http://localhost:3000>
- InfluxDB: <http://localhost:8086>
- Mosquitto MQTT: `localhost:1883`

To keep services attached to the PowerShell terminal use
`.\scripts\iot_up.ps1 -Foreground`. To stop containers while preserving
database volumes use `.\scripts\iot_up.ps1 -Down` or
`docker compose -f docker-compose.iot.yml down`. Remove named volumes only when
you intend to delete local research data.

GNU Make users can run `make iot-up`; it invokes `scripts/iot_up.py` which
generates the same local-only credentials before Compose starts.

## Edge device installation

1. Install a supported Linux distribution and camera/OpenCV drivers. On Jetson,
   install the PyTorch build that matches JetPack before installing this project.
2. Clone/copy the repository and run `deploy/edge/install_rpi.sh` on Raspberry
   Pi 5 or `deploy/edge/install_jetson.sh` on Jetson Orin Nano.
3. Configure `/etc/yolo-edge/edge.yaml`: site/device IDs, MQTT host and TLS CA,
   camera sources, model, inference settings, and rules path.
4. Put approved model weights under `/opt/yolo-edge/weights`. Configure
   `OTA_ALLOWED_HOSTS` in `/etc/yolo-edge/edge.env` to only trusted model hosts.
5. Inspect service status/logs with `sudo systemctl status yolo-edge` and
   `sudo journalctl -u yolo-edge -f`.

`systemd` restarts a failed process. Camera workers reconnect with bounded
exponential backoff; the edge process publishes retained health and queues QoS 1
events to SQLite while the broker is disconnected.

## Broker and secrets

The Compose demo uses an anonymous Mosquitto listener restricted to host
loopback. This is intentionally a local development profile, not a production
configuration. Before deployment on a network:

- disable anonymous access and create a password file with `mosquitto_passwd`;
- configure ACLs so each edge identity can publish only its own telemetry and
  subscribe only to its command topic;
- enable the TLS listener in `deploy/mosquitto/mosquitto.conf`, mount trusted
  certificates, and use CA verification from devices/services;
- use unique, rotated API/MQTT/Influx/Grafana credentials from a secret manager;
- place API and broker behind a firewall/reverse proxy and terminate HTTPS;
- protect MQTT command publishing and restrict OTA download hosts.

`.env` is ignored by git. `.env.example` contains names and blank secret values;
never commit credential material, TLS private keys, private camera URLs, or
dataset secrets.

## Data retention and modes

Ingest always writes a shared SQLite query index used by the dashboard and API.
When `INFLUX_URL` and its token/org/bucket are configured, long-term telemetry is
also written to InfluxDB 2.x. When unset, SQLite remains the local fallback.
Docker Compose mounts one named volume for both backend services.

`configs/edge.yaml` selects `edge-only`, `cloud-offload`, or `hybrid`. Cloud
offload requires `cloud_api_url` and `cloud_api_key`. Hybrid runs local YOLO and
offloads when the maximum local detection confidence is below the configured
threshold. Protect cloud upload endpoints as sensitive video data.

## Troubleshooting

- **Dashboard empty:** check `simulated-edge`, `ingest`, and `api` container logs;
  verify broker health and `API_KEY` is available to the dashboard.
- **No camera:** confirm Linux video-group membership/device permissions and test
  the source with a local capture utility before starting systemd.
- **High end-to-end latency:** verify device and backend clocks are synchronized;
  review ingest queue depth, network conditions, frame rate, and device load.
- **Influx unavailable:** when `INFLUX_URL` is blank the documented fallback is
  SQLite; when set, verify token/org/bucket and the container health endpoint.
- **Compose credentials:** inspect `.env` locally, never paste it into an issue.
