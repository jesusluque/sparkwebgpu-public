// Local live server for the Mac -> iPhone test of athenea's .athv records: a
// stream of u32-LE length-prefixed records, read from a producer's stdout
// (--source, athenea's srt_athv.py, which loops at the video's rate) or from
// an SRT listener (--srt, srt-live-transmit in live mode, for the internet
// test later), is forwarded record by record and as is to every browser on a
// WebSocket (/ws); and the probe, the player (examples/, dist/) and the data go
// over HTTPS on the LAN (WebCodecs and WebGPU need a secure context).
//
//   node tools/srt-live/server.mjs [--port 8443]
//        [--source "python3 .../srt_athv.py ..." | --srt 9000 [--latency 120]]
//        [--cert cert.pem --key key.pem]
//
// Each record goes out with the server's receive time first (f64 LE,
// CLOCK_REALTIME ms), so the player can split the producer and socket delays.
// Without --cert it serves plain HTTP (only localhost is a secure context).
// A slow client loses whole frames (the oldest) rather than single records,
// so every frame it gets is complete.
// The socket also answers clock pings ({"t":"ping","c":<client ms>} ->
// {"t":"pong","c":..,"s":<server CLOCK_REALTIME ms>}) for the player's
// NTP-style offset, so it can compare a record's ptp_ns with its own clock.
import { spawn } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import https from "node:https";
import os from "node:os";
import path from "node:path";

const HERE = path.dirname(new URL(import.meta.url).pathname);
const ROOT = path.resolve(HERE, "../..");
const arg = (name, fallback) => {
  const k = process.argv.indexOf(`--${name}`);
  return k >= 0 ? process.argv[k + 1] : fallback;
};
const PORT = Number(arg("port", 8443));
const SRT_PORT = arg("srt") ? Number(arg("srt")) : null;
const SOURCE = arg("source");
const LATENCY = Number(arg("latency", 120));
const CERT = arg("cert");
const KEY = arg("key");
const MAX_RECORD = 64 << 20;

const MOUNTS = [
  ["/live/", `${HERE}/www/`],
  ["/r2/", arg("r2", `${ROOT}/../publish-r2/sparkwebgpu/`)],
  [
    "/samples/",
    arg("samples", `${os.homedir()}/luc/athenea-renders/web-sparrow/`),
  ],
  // Environments the stream's ANC records name (env/<file>), local only.
  ["/env/", arg("env", `${os.homedir()}/tools/usd-26.08-mx/resources/Lights/`)],
  ["/examples/js/vendor/", `${ROOT}/node_modules/`],
  // Only the player's folders: never the repo root (certs/ holds the CA key).
  ["/examples/", `${ROOT}/examples/`],
  ["/dist/", `${ROOT}/dist/`],
];
const TYPES = {
  ".js": "application/javascript",
  ".mjs": "application/javascript",
  ".html": "text/html",
  ".json": "application/json",
  ".css": "text/css",
  ".wasm": "application/wasm",
  ".png": "image/png",
  ".hdr": "image/vnd.radiance",
  ".jpg": "image/jpeg",
};

const REPORTS = arg("reports", `${HERE}/reports/`);
const ALIASES = Object.fromEntries(
  process.argv
    .flatMap((v, k) => (process.argv[k - 1] === "--alias" ? [v] : []))
    .map((v) => [v.slice(0, v.indexOf("=")), v.slice(v.indexOf("=") + 1)]),
);

function serveFile(req, res) {
  const url = decodeURIComponent(req.url.split("?")[0]);
  console.log(`http: ${req.socket.remoteAddress} ${req.method} ${req.url}`);
  if (url.startsWith("/upload/") && req.method === "POST") {
    // Raw bytes from a test page (decoded planes), saved under reports/.
    const parts = [];
    req.on("data", (c) => parts.push(c));
    req.on("end", () => {
      fs.mkdirSync(REPORTS, { recursive: true });
      const name = path.basename(url.slice("/upload/".length));
      fs.writeFileSync(path.join(REPORTS, name), Buffer.concat(parts));
      console.log(`report: upload ${name}`);
      res.writeHead(204);
      res.end();
    });
    return;
  }
  if (url === "/report" && req.method === "POST") {
    const parts = [];
    req.on("data", (c) => parts.push(c));
    req.on("end", () => {
      fs.mkdirSync(REPORTS, { recursive: true });
      const name = `${new Date().toISOString().replace(/[:.]/g, "-")}-${req.socket.remoteAddress.replace(/[:.]/g, "_")}.json`;
      fs.writeFileSync(path.join(REPORTS, name), Buffer.concat(parts));
      console.log(`report: ${name}`);
      res.writeHead(204);
      res.end();
    });
    return;
  }
  // Short addresses for a phone (typed by hand): --alias 1=/path?query ...
  if (ALIASES[url.slice(1)]) {
    res.writeHead(302, { Location: ALIASES[url.slice(1)] });
    res.end();
    return;
  }
  if (url === "/") {
    res.writeHead(302, { Location: "/examples/webgpu/athv-live.html" });
    res.end();
    return;
  }
  const mount = MOUNTS.find(([p]) => url.startsWith(p));
  if (!mount) {
    res.writeHead(404);
    res.end();
    return;
  }
  const [prefix, dir] = mount;
  const file = path.join(dir, url.slice(prefix.length));
  if (!file.startsWith(path.resolve(dir))) {
    res.writeHead(403);
    res.end();
    return;
  }
  let st;
  try {
    st = fs.statSync(file);
  } catch {
    st = null;
  }
  if (!st?.isFile()) {
    res.writeHead(404);
    res.end();
    return;
  }
  const headers = {
    "Content-Type": TYPES[path.extname(file)] ?? "application/octet-stream",
    "Accept-Ranges": "bytes",
    "Cache-Control": "no-store",
  };
  const range = req.headers.range?.match(/bytes=(\d+)-(\d*)/);
  if (range) {
    const start = Number(range[1]);
    const end = range[2]
      ? Math.min(Number(range[2]), st.size - 1)
      : st.size - 1;
    res.writeHead(206, {
      ...headers,
      "Content-Range": `bytes ${start}-${end}/${st.size}`,
      "Content-Length": end - start + 1,
    });
    fs.createReadStream(file, { start, end }).pipe(res);
  } else {
    res.writeHead(200, { ...headers, "Content-Length": st.size });
    fs.createReadStream(file).pipe(res);
  }
}

// --- WebSocket (RFC 6455, just what this needs: binary out, text in) ---

const clients = new Set();
const latest = { manifest: null, anc: null };

function wsFrame(opcode, payload) {
  const n = payload.length;
  const head =
    n < 126 ? Buffer.alloc(2) : n < 65536 ? Buffer.alloc(4) : Buffer.alloc(10);
  head[0] = 0x80 | opcode;
  if (n < 126) head[1] = n;
  else if (n < 65536) {
    head[1] = 126;
    head.writeUInt16BE(n, 2);
  } else {
    head[1] = 127;
    head.writeBigUInt64BE(BigInt(n), 2);
  }
  return [head, payload];
}

function wsSend(client, opcode, payload) {
  const [head, body] = wsFrame(opcode, payload);
  client.socket.cork();
  client.socket.write(head);
  const ok = client.socket.write(body);
  client.socket.uncork();
  return ok;
}

/**
 * Records to a client in order. A frame is only useful whole (all its
 * pictures), so a slow client loses whole frames, oldest first, once more
 * than MAX_QUEUED bytes wait; manifests are never dropped.
 */
const MAX_QUEUED = 8 << 20;
// Streams whose geometry comes as deltas from the previous frame mark their
// geometry key frames (flags bit 1, FORMAT.md). Once one is seen, a client
// can only start, switch rendition, or carry on after a lost frame at a
// key frame's first picture.
let deltaGeometry = false;
const isPicture = (r) => r.readUInt16LE(8 + 4) === 0;
const isKeyStart = (r) =>
  isPicture(r) &&
  r.readUInt32LE(8 + 36) === 0 &&
  (!deltaGeometry || (r.readUInt16LE(8 + 26) & 2) !== 0);
function offer(client, record) {
  // Pictures (type 0) of the client's rendition only (it picks one with
  // {"t":"rendition","id":N}; none until then). A switch takes effect at
  // the first picture of a frame in the new rendition, so no frame mixes two.
  if (isPicture(record)) {
    if (record.readUInt16LE(8 + 26) & 2) deltaGeometry = true;
    const id = record.readUInt16LE(8 + 6);
    if (client.next !== null && id === client.next && isKeyStart(record)) {
      client.rendition = client.next;
      client.next = null;
      client.awaitKey = false;
    }
    if (id !== client.rendition) return;
    if (client.awaitKey) {
      if (!isKeyStart(record)) return;
      client.awaitKey = false;
    }
  }
  client.queue.push(record);
  client.queued += record.length;
  while (client.queued > MAX_QUEUED && client.queue.length > 1) {
    const oldest = client.queue.find((r) => r.readUInt16LE(8 + 4) === 0);
    if (!oldest) break;
    const frame = oldest.readUInt32LE(8 + 8);
    const keep = [];
    for (const r of client.queue) {
      if (r.readUInt16LE(8 + 4) === 0 && r.readUInt32LE(8 + 8) === frame)
        client.queued -= r.length;
      else keep.push(r);
    }
    client.queue = keep;
    client.dropped++;
    // Deltas after a lost frame are useless: keep from the next queued key
    // frame on (or wait for one).
    if (deltaGeometry) {
      const k = client.queue.findIndex(isKeyStart);
      const before = k < 0 ? client.queue : client.queue.slice(0, k);
      const kept = before.filter((r) => !isPicture(r));
      for (const r of before) if (isPicture(r)) client.queued -= r.length;
      client.queue = k < 0 ? kept : kept.concat(client.queue.slice(k));
      if (k < 0) client.awaitKey = true;
    }
    // The player's rate controller hears of it at once.
    wsSend(client, 1, Buffer.from(JSON.stringify({ t: "drop", frame })));
  }
  drain(client);
}
function drain(client) {
  while (!client.busy && client.queue.length) {
    const record = client.queue.shift();
    client.queued -= record.length;
    client.sent++;
    if (!wsSend(client, 2, record)) {
      client.busy = true;
      client.socket.once("drain", () => {
        client.busy = false;
        drain(client);
      });
    }
  }
}

function onText(client, text) {
  let msg;
  try {
    msg = JSON.parse(text);
  } catch {
    return;
  }
  if (msg.t === "ping") {
    const reply = {
      t: "pong",
      c: msg.c,
      s: Date.now() + performanceFraction(),
    };
    wsSend(client, 1, Buffer.from(JSON.stringify(reply)));
  } else if (msg.t === "bw") {
    // Download test: msg.mb MiB in 1 MiB binary messages, then "bwdone".
    const chunk = crypto.randomBytes(1 << 20);
    let left = Math.min(256, Number(msg.mb) || 16);
    const pump = () => {
      while (left > 0) {
        left--;
        if (!wsSend(client, 2, chunk)) {
          client.socket.once("drain", pump);
          return;
        }
      }
      wsSend(client, 1, Buffer.from('{"t":"bwdone"}'));
    };
    pump();
  } else if (msg.t === "stats") {
    client.report = msg;
  } else if (msg.t === "rendition") {
    if (client.rendition === null) client.rendition = Number(msg.id);
    else if (Number(msg.id) !== client.rendition) client.next = Number(msg.id);
    console.log(`ws: ${client.peer} rendition ${msg.id}`);
  }
}
// Date.now() is whole ms; the sub-ms part from the monotonic clock's phase.
const t0 = Date.now() - performance.now();
const performanceFraction = () => t0 + performance.now() - Date.now();

function upgrade(req, socket) {
  const key = req.headers["sec-websocket-key"];
  if (!key || !req.url.startsWith("/ws")) {
    socket.destroy();
    return;
  }
  const accept = crypto
    .createHash("sha1")
    .update(`${key}258EAFA5-E914-47DA-95CA-C5AB0DC85B11`)
    .digest("base64");
  socket.write(
    `HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: ${accept}\r\n\r\n`,
  );
  socket.setNoDelay(true);
  const client = {
    socket,
    busy: false,
    queue: [],
    queued: 0,
    rendition: null,
    next: null,
    // A delta-geometry stream starts at a key frame.
    awaitKey: true,
    sent: 0,
    dropped: 0,
    peer: socket.remoteAddress,
  };
  clients.add(client);
  // A late joiner gets the last manifest and auxiliary record at once.
  for (const r of [latest.manifest, latest.anc]) if (r) offer(client, r);
  console.log(`ws: ${client.peer} connected (${clients.size})`);
  let buf = Buffer.alloc(0);
  socket.on("data", (chunk) => {
    buf = Buffer.concat([buf, chunk]);
    for (;;) {
      if (buf.length < 2) return;
      const op = buf[0] & 15;
      let n = buf[1] & 127;
      let at = 2;
      if (n === 126) {
        if (buf.length < 4) return;
        n = buf.readUInt16BE(2);
        at = 4;
      } else if (n === 127) {
        if (buf.length < 10) return;
        n = Number(buf.readBigUInt64BE(2));
        at = 10;
      }
      const masked = buf[1] & 128;
      const end = at + (masked ? 4 : 0) + n;
      if (buf.length < end) return;
      const payload = Buffer.from(buf.subarray(at + (masked ? 4 : 0), end));
      if (masked) for (let i = 0; i < n; i++) payload[i] ^= buf[at + (i & 3)];
      buf = buf.subarray(end);
      if (op === 8) {
        socket.end();
        return;
      }
      if (op === 9) wsSend(client, 10, payload);
      if (op === 1) onText(client, payload.toString());
    }
  });
  const gone = () => {
    if (clients.delete(client))
      console.log(`ws: ${client.peer} gone (${clients.size})`);
  };
  socket.on("close", gone);
  socket.on("error", gone);
}

// --- Records in: a producer's (or srt-live-transmit's) stdout -> u32-LE records ---

const srtStats = { records: 0, bytes: 0, last: null, startedAt: Date.now() };

function startSource() {
  let child;
  if (SRT_PORT) {
    const uri = `srt://:${SRT_PORT}?mode=listener&latency=${LATENCY}&rcvbuf=67108864&fc=32768`;
    child = spawn(
      "srt-live-transmit",
      ["-q", "-a:yes", "-ll:error", uri, "file://con"],
      { stdio: ["ignore", "pipe", "inherit"] },
    );
    console.log(`in: SRT listener on :${SRT_PORT} (latency ${LATENCY} ms)`);
  } else if (SOURCE) {
    child = spawn(SOURCE, {
      shell: true,
      stdio: ["ignore", "pipe", "inherit"],
    });
    console.log(`in: ${SOURCE}`);
  } else {
    console.log("in: no --source or --srt (probe and static files only)");
    return;
  }
  let pending = [];
  let have = 0;
  let need = -1;
  const take = (n) => {
    const out = Buffer.allocUnsafe(n);
    let at = 0;
    while (at < n) {
      const head = pending[0];
      const k = Math.min(head.length, n - at);
      head.copy(out, at, 0, k);
      at += k;
      if (k === head.length) pending.shift();
      else pending[0] = head.subarray(k);
    }
    have -= n;
    return out;
  };
  child.stdout.on("data", (chunk) => {
    pending.push(chunk);
    have += chunk.length;
    for (;;) {
      if (need < 0) {
        if (have < 4) return;
        need = take(4).readUInt32LE(0);
        if (need === 0 || need > MAX_RECORD) {
          // Lost sync (a dropped packet mid-length): drop what is buffered.
          console.warn(`in: bad record length ${need}, resyncing`);
          pending = [];
          have = 0;
          need = -1;
          return;
        }
      }
      if (have < need) return;
      const record = take(need);
      need = -1;
      srtStats.records++;
      srtStats.bytes += record.length;
      srtStats.last = Date.now();
      // Server receive time (CLOCK_REALTIME ms) before the record, 8 bytes,
      // so the player can split SRT and WebSocket delay.
      const stamped = Buffer.allocUnsafe(8 + record.length);
      stamped.writeDoubleLE(Date.now() + performanceFraction(), 0);
      record.copy(stamped, 8);
      // Manifests (1) and auxiliary data (2, ANC) are kept for late joiners.
      const type = record.readUInt16LE(4);
      if (type === 1) latest.manifest = stamped;
      else if (type === 2) latest.anc = stamped;
      for (const c of clients) offer(c, stamped);
    }
  });
  child.on("exit", (code) => {
    console.warn(`in: source exited (${code}); restarting in 1 s`);
    pending = [];
    have = 0;
    need = -1;
    setTimeout(startSource, 1000);
  });
  process.on("exit", () => child.kill());
  for (const sig of ["SIGINT", "SIGTERM"])
    process.on(sig, () => process.exit(0));
}

setInterval(() => {
  if (!srtStats.records && !clients.size) return;
  const secs = (Date.now() - srtStats.startedAt) / 1000;
  const mbit = (srtStats.bytes * 8) / secs / 1e6;
  const per = [...clients]
    .map(
      (c) =>
        `${c.peer} sent ${c.sent} dropped ${c.dropped}${c.report ? ` ${JSON.stringify(c.report)}` : ""}`,
    )
    .join("; ");
  console.log(
    `in: ${srtStats.records} records ${mbit.toFixed(1)} Mbit/s | ${per}`,
  );
  srtStats.records = 0;
  srtStats.bytes = 0;
  srtStats.startedAt = Date.now();
}, 5000);

const server =
  CERT && KEY
    ? https.createServer(
        { cert: fs.readFileSync(CERT), key: fs.readFileSync(KEY) },
        serveFile,
      )
    : http.createServer(serveFile);
server.on("upgrade", upgrade);
server.on("tlsClientError", (err, socket) =>
  console.warn(`tls: ${socket.remoteAddress} ${err.code ?? err.message}`),
);
// The local CA for the iPhone, over plain HTTP on the next port down (it can't
// come over HTTPS before the phone trusts it): http://<mac>:<port-1>/ca.crt
const CA = arg("ca", CERT ? path.join(path.dirname(CERT), "ca.pem") : null);
if (CA && fs.existsSync(CA)) {
  http
    .createServer((req, res) => {
      console.log(`ca: ${req.socket.remoteAddress} ${req.url}`);
      if (req.url !== "/ca.crt") {
        res.writeHead(302, { Location: "/ca.crt" });
        res.end();
        return;
      }
      res.writeHead(200, { "Content-Type": "application/x-x509-ca-cert" });
      res.end(fs.readFileSync(CA));
    })
    .listen(PORT - 1, "0.0.0.0");
}
server.listen(PORT, "0.0.0.0", () => {
  const lan = Object.values(os.networkInterfaces())
    .flat()
    .filter((i) => i.family === "IPv4" && !i.internal)
    .map((i) => i.address);
  const scheme = CERT ? "https" : "http";
  console.log(
    `http: ${scheme}://localhost:${PORT}/ and ${lan.map((a) => `${scheme}://${a}:${PORT}/`).join(" ")}`,
  );
});
startSource();
