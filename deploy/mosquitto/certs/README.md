# Broker TLS certificates

The demo Compose stack listens on loopback TCP port 1883 for local development.
The broker configuration includes a disabled TLS listener on port 8883. Before
enabling it, mount a trusted CA certificate, server certificate, and private key
here (or use your platform's managed secret/certificate volume). Do not commit
private keys. Set `mqtt_tls: true` and `mqtt_ca_certs` in the edge configuration,
and set `MQTT_TLS=true`/`MQTT_CA_CERTS` for backend services.

For production, also disable anonymous connections and configure a protected
Mosquitto password file or client certificates. `passwd.example` is documentation
only; generate the actual file locally with `mosquitto_passwd`.
