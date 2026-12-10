"""Run a Flux query against the hub's InfluxDB and return the annotated CSV.

InfluxDB is not exposed to the LAN (only Mosquitto, Grafana and SSH are), so the default transport
is SSH: `ssh opz3 influx query --raw --file /dev/stdin`, which uses the admin CLI config of the
hub user and needs no token on the workstation. The HTTP transport is for a tunnel
(`ssh -N -L 8086:127.0.0.1:8086 opz3`) or for running on the hub; it reads the read-only token from
INFLUX_TOKEN (or C:\\cooling\\telemetry\\.env).
"""
from __future__ import annotations

import json
import os
import subprocess
import urllib.request
from pathlib import Path

import pandas as pd

from .proc_core import ProcConfig, parse_annotated_csv

ENV_FILE = Path(r"C:\cooling\telemetry\.env")


class Influx:
    def __init__(self, cfg: ProcConfig, http: bool = False, timeout_s: float = 300):
        self.cfg, self.http, self.timeout_s = cfg, http, timeout_s

    def query_csv(self, flux: str) -> str:
        if self.http:
            return self._http(flux)
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", self.cfg.ssh_host,
                            "influx query --raw --file /dev/stdin"],
                           input=flux, capture_output=True, text=True, encoding="utf-8",
                           timeout=self.timeout_s)
        if r.returncode != 0:
            raise RuntimeError(f"influx query over ssh {self.cfg.ssh_host} failed (rc {r.returncode}): "
                               f"{r.stderr.strip()[-400:]}")
        return r.stdout

    def query(self, flux: str) -> pd.DataFrame:
        return parse_annotated_csv(self.query_csv(flux))

    def _http(self, flux: str) -> str:
        token = os.environ.get("INFLUX_TOKEN") or _env_value(ENV_FILE, "INFLUX_TOKEN")
        if not token:
            raise RuntimeError(f"INFLUX_TOKEN is not set (environment or {ENV_FILE})")
        body = json.dumps({"query": flux, "type": "flux",
                           "dialect": {"annotations": ["datatype", "group", "default"], "header": True}})
        req = urllib.request.Request(f"{self.cfg.url}/api/v2/query?org={self.cfg.org}", data=body.encode(),
                                     headers={"Authorization": f"Token {token}",
                                              "Content-Type": "application/json",
                                              "Accept": "application/csv"})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return resp.read().decode("utf-8")


def _env_value(path: Path, key: str) -> str | None:
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith(key + "="):
            return line.split("=", 1)[1].strip()
    return None
