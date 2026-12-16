import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { createServer, ServerState } from "../src/server.mjs";
import { PROTOCOL_VERSION, SETUP_DOCUMENT } from "../src/converter.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PLUGIN_DIR = path.resolve(__dirname, "..");

async function startTestServer(token = "test-format-token") {
  const server = createServer({ host: "127.0.0.1", port: 0, token });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();
  return {
    url: `http://127.0.0.1:${port}`,
    close: () => new Promise((resolve) => server.close(resolve)),
  };
}

test("manifest.json matches Dockerfile label and /setup v2 metadata", () => {
  const manifest = JSON.parse(
    fs.readFileSync(path.join(PLUGIN_DIR, "manifest.json"), "utf8"),
  );
  const dockerfile = fs.readFileSync(path.join(PLUGIN_DIR, "Dockerfile"), "utf8");
  const match = dockerfile.match(/LABEL io\.yoao\.plugin\.manifest='([^']+)'/);
  assert.ok(match, "Dockerfile must embed io.yoao.plugin.manifest");
  assert.deepEqual(JSON.parse(match[1]), manifest);
  assert.equal(manifest.extension_point, "format_adapter");
  assert.equal(manifest.version, "2.0.0");
  assert.equal(manifest.protocol_version, "yoao-format-adapter/v2");
  assert.equal(manifest.protocol_version, PROTOCOL_VERSION);
  assert.equal(manifest.extension.format_id, SETUP_DOCUMENT.format_id);
  assert.equal(manifest.extension.adapter_version, SETUP_DOCUMENT.adapter_version);
  assert.equal(manifest.extension.manifest_version, SETUP_DOCUMENT.manifest_version);
  assert.equal(manifest.extension.group, SETUP_DOCUMENT.group);
  assert.equal(manifest.extension.group_label, SETUP_DOCUMENT.group_label);
  assert.equal(manifest.extension.group_description, SETUP_DOCUMENT.group_description);
  assert.deepEqual(manifest.extension.media_types, SETUP_DOCUMENT.media_types);
  assert.deepEqual(manifest.extension.import, SETUP_DOCUMENT.import);
  assert.deepEqual(manifest.extension.export, SETUP_DOCUMENT.export);
  assert.equal("option_schema" in manifest.extension, false);
  assert.equal("option_schema" in SETUP_DOCUMENT, false);
});

test("health, auth, setup v2, import/parse, and export/render round-trip", async () => {
  const token = "secret-labelme-token";
  const srv = await startTestServer(token);
  try {
    const health = await fetch(`${srv.url}/health`);
    assert.equal(health.status, 200);
    assert.deepEqual(await health.json(), { status: "ok" });

    const unauth = await fetch(`${srv.url}/setup`);
    assert.equal(unauth.status, 401);

    const setupRes = await fetch(`${srv.url}/setup`, {
      headers: { Authorization: `Bearer ${token}` },
    });
    assert.equal(setupRes.status, 200);
    const setup = await setupRes.json();
    assert.equal(setup.protocol_version, "yoao-format-adapter/v2");
    assert.equal(setup.format_id, "labelme-json");
    assert.equal(setup.adapter_version, "2.0.0");
    assert.equal(setup.group, "labelme");
    assert.equal(setup.group_label, "LabelMe");
    assert.deepEqual(setup.capabilities, ["import", "export"]);
    assert.deepEqual(setup.import.accept, [".json"]);
    assert.equal(setup.import.options.properties.ignore_unsupported_shapes.type, "boolean");
    assert.equal(setup.export.options.properties.include_images.type, "boolean");
    assert.equal(setup.export.includes_media, false);
    assert.equal("option_schema" in setup, false);

    const labelme = {
      version: "5.0.0",
      imagePath: "street/001.jpg",
      imageWidth: 200,
      imageHeight: 100,
      shapes: [
        {
          label: "vehicle",
          shape_type: "rectangle",
          points: [[20, 10], [120, 60]],
        },
        {
          label: "road",
          shape_type: "polygon",
          points: [[0, 50], [200, 50], [200, 100], [0, 100]],
        },
      ],
    };
    const v1ImportRes = await fetch(`${srv.url}/import/parse`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${token}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        protocol_version: "yoao-format-adapter/v1",
        format_id: "labelme-json",
        media_type: "image",
        staged_sha256: "a".repeat(64),
        content_base64: Buffer.from(JSON.stringify(labelme), "utf8").toString("base64"),
        mapping: {},
        options: {},
      }),
    });
    assert.equal(v1ImportRes.status, 400);

    const parseRes = await fetch(`${srv.url}/import/parse`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${token}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        protocol_version: PROTOCOL_VERSION,
        format_id: "labelme-json",
        media_type: "image",
        staged_sha256: "a".repeat(64),
        content_base64: Buffer.from(JSON.stringify(labelme), "utf8").toString("base64"),
        mapping: { labels: { vehicle: "car" } },
        options: {},
      }),
    });
    assert.equal(parseRes.status, 200);
    const parsed = await parseRes.json();
    assert.equal(parsed.protocol_version, "yoao-format-adapter/v2");
    assert.equal(parsed.items.length, 1);
    assert.equal(parsed.items[0].media_path, "street/001.jpg");
    assert.equal(parsed.items[0].annotations.length, 2);
    assert.equal(parsed.items[0].annotations[0].class_name, "car");
    assert.deepEqual(parsed.items[0].annotations[0].geometry, {
      type: "bbox",
      x: 0.1,
      y: 0.1,
      w: 0.5,
      h: 0.5,
    });
    assert.equal(parsed.items[0].annotations[1].tool_unit_id, "region");

    const v1ExportRes = await fetch(`${srv.url}/export/render`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${token}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        protocol_version: "yoao-format-adapter/v1",
        format_id: "labelme-json",
        media_type: "image",
        options: {},
        classes: ["car"],
        tasks: [],
      }),
    });
    assert.equal(v1ExportRes.status, 400);

    const exportRes = await fetch(`${srv.url}/export/render`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${token}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        protocol_version: PROTOCOL_VERSION,
        format_id: "labelme-json",
        media_type: "image",
        options: {},
        classes: ["car"],
        tasks: [
          {
            task_id: "11111111-1111-4111-8111-111111111111",
            file_path: "street/001.jpg",
            width: 200,
            height: 100,
            annotations: parsed.items[0].annotations,
          },
        ],
      }),
    });
    assert.equal(exportRes.status, 200);
    const exported = await exportRes.json();
    assert.equal(exported.protocol_version, "yoao-format-adapter/v2");
    assert.deepEqual(exported.media_layout, []);
    assert.equal(exported.files.length, 1);
    assert.equal(exported.files[0].path, "001.json");
    const rendered = JSON.parse(
      Buffer.from(exported.files[0].content_base64, "base64").toString("utf8"),
    );
    assert.equal(rendered.imagePath, "street/001.jpg");
    assert.equal(rendered.shapes.length, 2);
    assert.equal(rendered.shapes[0].shape_type, "rectangle");

    // Export with include_images=true produces media_layout, relative imagePath, and deduplicated stems.
    const uid1 = "11111111-1111-4111-8111-111111111111";
    const uid2 = "22222222-2222-4222-8222-222222222222";
    const uid3 = "33333333-3333-4333-8333-333333333333";
    const exportWithImagesRes = await fetch(`${srv.url}/export/render`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${token}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        protocol_version: PROTOCOL_VERSION,
        format_id: "labelme-json",
        media_type: "image",
        options: { include_images: true },
        classes: ["car"],
        tasks: [
          {
            task_id: uid1,
            file_path: "dir1/Photo.jpg",
            width: 200,
            height: 100,
            annotations: parsed.items[0].annotations,
          },
          {
            task_id: uid2,
            file_path: "dir2/photo.PNG",
            width: 200,
            height: 100,
            annotations: [],
          },
          {
            task_id: uid3,
            file_path: "dir.with.dots/frame_noext",
            width: 200,
            height: 100,
            annotations: [],
          },
          {
            file_path: "no-task-id/sample.webp",
            width: 200,
            height: 100,
            annotations: [],
          },
        ],
      }),
    });
    assert.equal(exportWithImagesRes.status, 200);
    const exportedWithImages = await exportWithImagesRes.json();
    assert.equal(exportedWithImages.protocol_version, "yoao-format-adapter/v2");
    assert.deepEqual(
      exportedWithImages.files.map((f) => f.path),
      ["Photo.json", "photo_1.json", "frame_noext.json", "sample.json"],
    );
    assert.deepEqual(exportedWithImages.media_layout, [
      { task_id: uid1, path: "images/Photo.jpg" },
      { task_id: uid2, path: "images/photo_1.png" },
      { task_id: uid3, path: "images/frame_noext.jpg" },
    ]);
    const renderedDocs = exportedWithImages.files.map((f) =>
      JSON.parse(Buffer.from(f.content_base64, "base64").toString("utf8")),
    );
    assert.equal(renderedDocs[0].imagePath, "images/Photo.jpg");
    assert.equal(renderedDocs[1].imagePath, "images/photo_1.png");
    assert.equal(renderedDocs[2].imagePath, "images/frame_noext.jpg");
    assert.equal(renderedDocs[3].imagePath, "no-task-id/sample.webp");

    // Long 300-char legacy filename truncates stem so exported file and media paths stay <= 255 chars.
    const longName = `${"a".repeat(300)}.png`;
    const uidLong1 = "44444444-4444-4444-8444-444444444444";
    const uidLong2 = "55555555-5555-4555-8555-555555555555";
    const longRes = await fetch(`${srv.url}/export/render`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${token}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        protocol_version: PROTOCOL_VERSION,
        format_id: "labelme-json",
        media_type: "image",
        options: { include_images: true },
        classes: ["car"],
        tasks: [
          {
            task_id: uidLong1,
            file_path: `legacy/dir1/${longName}`,
            width: 200,
            height: 100,
            annotations: [],
          },
          {
            task_id: uidLong2,
            file_path: `legacy/dir2/${longName}`,
            width: 200,
            height: 100,
            annotations: [],
          },
        ],
      }),
    });
    assert.equal(longRes.status, 200);
    const longExported = await longRes.json();
    assert.equal(longExported.files.length, 2);
    assert.equal(longExported.media_layout.length, 2);
    for (let i = 0; i < 2; i += 1) {
      assert.ok(longExported.files[i].path.length <= 255);
      assert.ok(longExported.media_layout[i].path.length <= 255);
      const doc = JSON.parse(
        Buffer.from(longExported.files[i].content_base64, "base64").toString("utf8"),
      );
      assert.equal(doc.imagePath, longExported.media_layout[i].path);
    }
    assert.equal(longExported.files[0].path, `${"a".repeat(120)}.json`);
    assert.equal(longExported.files[1].path, `${"a".repeat(120)}_1.json`);
    assert.equal(longExported.media_layout[0].path, `images/${"a".repeat(120)}.png`);
    assert.equal(longExported.media_layout[1].path, `images/${"a".repeat(120)}_1.png`);

    const badDoc = {
      imagePath: "street/001.jpg",
      imageWidth: 200,
      imageHeight: 100,
      shapes: [
        { label: "car", shape_type: "rectangle", points: [["abc", 10], [120, 60]] },
      ],
    };
    const badRes = await fetch(`${srv.url}/import/parse`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${token}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        protocol_version: PROTOCOL_VERSION,
        format_id: "labelme-json",
        media_type: "image",
        staged_sha256: "b".repeat(64),
        content_base64: Buffer.from(JSON.stringify(badDoc), "utf8").toString("base64"),
        mapping: {},
        options: {},
      }),
    });
    assert.equal(badRes.status, 422);
  } finally {
    await srv.close();
  }
});

test("404 unread body sets Connection: close, Content-Length pre-check rejects >16 MiB with 413, timeouts are set, and gracefulShutdown is idempotent", async () => {
  const token = "secret-labelme-token";
  const server = createServer({ host: "127.0.0.1", port: 0, token });
  assert.ok(server.headersTimeout > 0);
  assert.ok(server.requestTimeout > 0);
  assert.ok(server.keepAliveTimeout > 0);
  assert.equal(server.getLifecycleState(), ServerState.RUNNING);

  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();
  const baseUrl = `http://127.0.0.1:${port}`;

  try {
    // 404 with unread request body must include Connection: close
    const notFoundPost = await fetch(`${baseUrl}/does-not-exist`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${token}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ ignored: true }),
    });
    assert.equal(notFoundPost.status, 404);
    assert.equal(notFoundPost.headers.get("connection"), "close");

    // Pre-read Content-Length > 16 MiB rejected immediately with 413 + Connection: close
    const net = await import("node:net");
    const rawResponse = await new Promise((resolve, reject) => {
      const socket = net.createConnection({ host: "127.0.0.1", port }, () => {
        socket.write(
          `POST /import/parse HTTP/1.1\r\nHost: 127.0.0.1:${port}\r\nAuthorization: Bearer ${token}\r\nContent-Type: application/json\r\nContent-Length: ${20 * 1024 * 1024}\r\n\r\n`,
        );
      });
      let data = "";
      socket.on("data", (chunk) => {
        data += chunk.toString("utf8");
      });
      socket.on("end", () => resolve(data));
      socket.on("error", reject);
    });
    assert.match(rawResponse, /^HTTP\/1\.1 413 /);
    assert.match(rawResponse, /Connection: close/i);

    // Double gracefulShutdown transitions RUNNING -> DRAINING -> STOPPED idempotently
    const p1 = server.gracefulShutdown();
    const p2 = server.gracefulShutdown();
    assert.strictEqual(p1, p2);
    assert.equal(server.getLifecycleState(), ServerState.DRAINING);
    await p1;
    assert.equal(server.getLifecycleState(), ServerState.STOPPED);
    await server.gracefulShutdown();
  } finally {
    if (server.getLifecycleState() !== ServerState.STOPPED) {
      await server.gracefulShutdown();
    }
  }
});
